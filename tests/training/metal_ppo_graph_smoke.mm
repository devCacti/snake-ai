#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metal_backend.hpp"
#include "metal_ppo_graph.hpp"
#include "metal_rollout.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

id<MTLBuffer> MakeBuffer(id<MTLDevice> device, std::size_t byteCount) {
  id<MTLBuffer> buffer =
      [device newBufferWithLength:byteCount
                          options:MTLResourceStorageModeShared];
  if (buffer == nil) {
    throw std::runtime_error("Metal buffer allocation failed");
  }
  std::memset(buffer.contents, 0, byteCount);
  return buffer;
}

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      std::cout << "No Metal device; MPSGraph smoke test skipped\n";
      return 0;
    }

    try {
      std::array<snake::game::GameConfig, 1> gameConfigs{};
      gameConfigs[0].seed = 42;
      snake::training::metal::Batch simulation(gameConfigs);
      const auto observations = simulation.deviceObservationBuffers();
      static_cast<void>(simulation.observations());
      device = (__bridge id<MTLDevice>)observations.device;
      id<MTLCommandQueue> queue =
          (__bridge id<MTLCommandQueue>)observations.commandQueue;
      snake::training::metal::PPOConfig config;
      config.batchSize = 1;
      config.convolutionWidth = 2;
      config.hiddenSize = 4;
      snake::training::metal::MetalPPOGraph graph(
          observations.device, observations.commandQueue, config);

      snake::training::metal::PPOBuffers buffers;
      id<MTLBuffer> grid = (__bridge id<MTLBuffer>)observations.grids;
      id<MTLBuffer> features = (__bridge id<MTLBuffer>)observations.features;
      id<MTLBuffer> masks = (__bridge id<MTLBuffer>)observations.actionMasks;
      id<MTLBuffer> advantage = MakeBuffer(device, sizeof(float));
      id<MTLBuffer> returns = MakeBuffer(device, sizeof(float));
      id<MTLBuffer> sampleValid = MakeBuffer(device, sizeof(float));
      id<MTLBuffer> learningRate = MakeBuffer(device, sizeof(float));
      id<MTLBuffer> logits = MakeBuffer(device, 3U * sizeof(float));
      id<MTLBuffer> value = MakeBuffer(device, sizeof(float));
      id<MTLBuffer> loss = MakeBuffer(device, sizeof(float));

      auto* actionMask = static_cast<std::uint8_t*>(masks.contents);
      static_cast<float*>(advantage.contents)[0] = 1.0F;
      static_cast<float*>(returns.contents)[0] = 0.5F;
      static_cast<float*>(sampleValid.contents)[0] = 1.0F;
      static_cast<float*>(learningRate.contents)[0] = config.learningRate;

      buffers.grid = (__bridge void*)grid;
      buffers.features = (__bridge void*)features;
      buffers.actionMasks = (__bridge void*)masks;
      buffers.advantages = (__bridge void*)advantage;
      buffers.returns = (__bridge void*)returns;
      buffers.sampleValid = (__bridge void*)sampleValid;
      buffers.learningRate = (__bridge void*)learningRate;
      buffers.logits = (__bridge void*)logits;
      buffers.values = (__bridge void*)value;
      buffers.loss = (__bridge void*)loss;

      graph.infer(buffers);
      graph.synchronize();
      id<MTLCommandBuffer> sharedRoot = [queue commandBuffer];
      MPSCommandBuffer* sharedCommandBuffer =
          [MPSCommandBuffer commandBufferWithCommandBuffer:sharedRoot];
      const std::uint64_t continuationCountBefore =
          graph.commandBufferContinuationCount();
      graph.infer(buffers, (__bridge void*)sharedCommandBuffer);
      graph.infer(buffers, (__bridge void*)sharedCommandBuffer);
      [sharedCommandBuffer commit];
      [sharedCommandBuffer.rootCommandBuffer waitUntilCompleted];
      graph.synchronize();
      const std::uint64_t sharedContinuations =
          graph.commandBufferContinuationCount() - continuationCountBefore;
      std::cout << "MPSGraph command-buffer continuations in smoke test: "
                << sharedContinuations << '\n';
      float initialValue = static_cast<float*>(value.contents)[0];
      const auto policyActions =
          simulation.samplePolicyActions((__bridge void*)logits);
      id<MTLBuffer> sampledActionsBuffer =
          (__bridge id<MTLBuffer>)policyActions.actions;
      id<MTLBuffer> sampledOneHotBuffer =
          (__bridge id<MTLBuffer>)policyActions.actionOneHot;
      id<MTLBuffer> sampledLogProbabilitiesBuffer =
          (__bridge id<MTLBuffer>)policyActions.oldLogProbabilities;
      id<MTLBuffer> sampledPolicyValidBuffer =
          (__bridge id<MTLBuffer>)policyActions.policyValid;
      auto* sampledAction =
          static_cast<std::uint32_t*>(sampledActionsBuffer.contents);
      const auto stepResults = simulation.stepFromDeviceActions();
      buffers.actionOneHot = policyActions.actionOneHot;
      buffers.oldLogProbabilities = policyActions.oldLogProbabilities;
      buffers.policyValid = policyActions.policyValid;
      Require(sampledAction[0] < 3,
              ("Metal policy sampled invalid action " +
               std::to_string(sampledAction[0]))
                  .c_str());
      Require(static_cast<float*>(sampledPolicyValidBuffer.contents)[0] ==
                  1.0F,
              "Metal policy marked a legal state invalid");
      Require(std::abs(static_cast<float*>(sampledOneHotBuffer.contents)[
                           sampledAction[0]] -
                       1.0F) < 1.0e-6F,
              "Metal policy action one-hot does not match its action");
      Require(std::isfinite(
                  static_cast<float*>(
                      sampledLogProbabilitiesBuffer.contents)[0]),
              "Metal policy log probability is not finite");
      Require(!stepResults[0].done,
              "Masked Metal policy produced a terminal transition");
      static_cast<void>(simulation.observations());
      graph.trainStep(buffers);
      graph.synchronize();
      Require(std::isfinite(static_cast<float*>(loss.contents)[0]),
              "PPO loss is not finite");
      graph.infer(buffers);
      graph.synchronize();
      Require(static_cast<float*>(value.contents)[0] != initialValue,
              "Adam did not update the critic parameters");
      for (std::size_t index = 0; index < 3; ++index) {
        Require(std::isfinite(static_cast<float*>(logits.contents)[index]),
                "Policy logits are not finite");
      }
      Require(std::isfinite(static_cast<float*>(value.contents)[0]),
              "Critic value is not finite");

      actionMask[0] = actionMask[1] = actionMask[2] = 0U;
      static_cast<float*>(sampledPolicyValidBuffer.contents)[0] = 0.0F;
      graph.trainStep(buffers);
      graph.synchronize();
      Require(std::isfinite(static_cast<float*>(loss.contents)[0]),
              "PPO loss is not finite for an invalid policy row");
      static_cast<float*>(sampleValid.contents)[0] = 0.0F;
      graph.trainStep(buffers);
      graph.synchronize();
      Require(std::abs(static_cast<float*>(loss.contents)[0]) < 1.0e-6F,
              "Padded PPO sample contributed to the loss");
      static_cast<float*>(sampleValid.contents)[0] = 1.0F;

      const auto checkpointPath =
          std::filesystem::temp_directory_path() /
          ("snake-metal-ppo-" +
           std::to_string(std::chrono::steady_clock::now()
                              .time_since_epoch()
                              .count()) +
           ".checkpoint");
      graph.infer(buffers);
      graph.synchronize();
      float expectedLogits[3];
      std::memcpy(expectedLogits, logits.contents, sizeof(expectedLogits));
      const float expectedValue = static_cast<float*>(value.contents)[0];
      graph.saveCheckpoint(checkpointPath);

      snake::training::metal::MetalPPOGraph restoredGraph(
          (__bridge void*)device, (__bridge void*)queue, config);
      restoredGraph.loadCheckpoint(checkpointPath);
      restoredGraph.infer(buffers);
      restoredGraph.synchronize();
      for (std::size_t index = 0; index < 3; ++index) {
        Require(std::abs(static_cast<float*>(logits.contents)[index] -
                         expectedLogits[index]) < 1.0e-5F,
                "Checkpoint did not restore policy parameters");
      }
      Require(std::abs(static_cast<float*>(value.contents)[0] - expectedValue) <
                  1.0e-5F,
              "Checkpoint did not restore critic parameters");

      snake::training::metal::MetalPPOGraph copiedGraph(
          (__bridge void*)device, (__bridge void*)queue, config);
      graph.copyStateTo(copiedGraph);
      copiedGraph.infer(buffers);
      copiedGraph.synchronize();
      for (std::size_t index = 0; index < 3; ++index) {
        Require(std::abs(static_cast<float*>(logits.contents)[index] -
                         expectedLogits[index]) < 1.0e-5F,
                "GPU model-state copy changed policy parameters");
      }

      actionMask[0] = actionMask[1] = actionMask[2] = 1U;
      static_cast<float*>(sampledPolicyValidBuffer.contents)[0] = 1.0F;
      graph.trainStep(buffers);
      graph.synchronize();
      restoredGraph.trainStep(buffers);
      restoredGraph.synchronize();
      graph.infer(buffers);
      graph.synchronize();
      std::memcpy(expectedLogits, logits.contents, sizeof(expectedLogits));
      const float expectedUpdatedValue = static_cast<float*>(value.contents)[0];
      restoredGraph.infer(buffers);
      restoredGraph.synchronize();
      for (std::size_t index = 0; index < 3; ++index) {
        Require(std::abs(static_cast<float*>(logits.contents)[index] -
                         expectedLogits[index]) < 1.0e-5F,
                "Checkpoint did not restore Adam policy state");
      }
      Require(std::abs(static_cast<float*>(value.contents)[0] -
                       expectedUpdatedValue) < 1.0e-5F,
              "Checkpoint did not restore Adam critic state");
      std::filesystem::remove(checkpointPath);

      std::array<snake::game::GameConfig, 1> rolloutConfigs{};
      rolloutConfigs[0].seed = 99;
      snake::training::metal::Batch rolloutSimulation(rolloutConfigs);
      auto rolloutObservations =
          rolloutSimulation.deviceObservationBuffers();
      snake::training::metal::MetalPPOGraph rolloutGraph(
          rolloutObservations.device, rolloutObservations.commandQueue, config);
      snake::training::metal::PPOBuffers rolloutInference;
      id<MTLBuffer> rolloutLogits = MakeBuffer(device, 3U * sizeof(float));
      id<MTLBuffer> rolloutValues = MakeBuffer(device, sizeof(float));
      rolloutInference.grid = rolloutObservations.grids;
      rolloutInference.features = rolloutObservations.features;
      rolloutInference.logits = (__bridge void*)rolloutLogits;
      rolloutInference.values = (__bridge void*)rolloutValues;
      snake::training::metal::RolloutBuffer rollout(
          rolloutObservations.device, rolloutObservations.commandQueue, 1, 2,
          1, 1.0F, -1.0F, 5.0F);
      rollout.setLearningRate(config.learningRate);
      for (std::size_t step = 0; step < 2; ++step) {
        rolloutObservations =
            rolloutSimulation.deviceObservationBuffers();
        rolloutInference.grid = rolloutObservations.grids;
        rolloutInference.features = rolloutObservations.features;
        rolloutGraph.infer(rolloutInference);
        const auto actions =
            rolloutSimulation.samplePolicyActions((__bridge void*)rolloutLogits);
        rollout.captureBeforeStep(step, rolloutObservations, actions,
                                  (__bridge void*)rolloutValues);
        rolloutSimulation.enqueueStepFromDeviceActions();
        rollout.captureAfterStep(
            step, rolloutSimulation.deviceStepResultBuffer().results);
      }
      rolloutObservations = rolloutSimulation.deviceObservationBuffers();
      rolloutInference.grid = rolloutObservations.grids;
      rolloutInference.features = rolloutObservations.features;
      rolloutGraph.infer(rolloutInference);
      rollout.computeAdvantages(0.99F, 0.95F,
                                (__bridge void*)rolloutValues);
      rollout.synchronize();
      const std::array<std::uint32_t, 1> trainingIndex{0};
      rollout.gather(trainingIndex, trainingIndex.size());
      const auto rolloutMinibatch = rollout.minibatchBuffers();
      rolloutGraph.trainStep(rolloutMinibatch);
      rolloutGraph.synchronize();
      id<MTLBuffer> rolloutLoss =
          (__bridge id<MTLBuffer>)rolloutMinibatch.loss;
      Require(std::isfinite(static_cast<float*>(rolloutLoss.contents)[0]),
              "GPU rollout gather or PPO training produced a non-finite loss");
    } catch (const std::exception& error) {
      std::cerr << "MPSGraph smoke test failed: " << error.what() << '\n';
      return 1;
    }
  }

  std::cout << "MPSGraph infer/train smoke test passed\n";
  return 0;
}
