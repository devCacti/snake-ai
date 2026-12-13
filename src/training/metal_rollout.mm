#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "metal_rollout.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace snake::training::metal {
namespace {

constexpr std::size_t kGridElements = 6U * 11U * 11U;
constexpr std::size_t kFeatureCount = 11U;
constexpr std::size_t kActionCount = 3U;

constexpr const char* kRolloutKernels = R"metal(
#include <metal_stdlib>
using namespace metal;

constant uint kRunning = 0;
constant uint kWonEvent = 7;

struct GameState {
  uint width;
  uint height;
  uint snakeLength;
  uint direction;
  uint score;
  uint steps;
  uint stepsSinceFood;
  uint status;
  uint starvationLimit;
  uint reachableFreeCount;
  ulong rngState;
  int food;
  int endReason;
};

struct StepResult {
  uint event;
  uint ateFood;
  uint done;
};

kernel void capture_before_step(
    device const GameState* states [[buffer(0)]],
    device const uchar* source_grids [[buffer(1)]],
    device const float* source_features [[buffer(2)]],
    device const uchar* source_masks [[buffer(3)]],
    device const float* source_actions [[buffer(4)]],
    device const float* source_log_probabilities [[buffer(5)]],
    device const float* source_values [[buffer(6)]],
    device const float* source_policy_valid [[buffer(7)]],
    device uchar* grids [[buffer(8)]],
    device float* features [[buffer(9)]],
    device uchar* masks [[buffer(10)]],
    device float* actions [[buffer(11)]],
    device float* old_log_probabilities [[buffer(12)]],
    device float* values [[buffer(13)]],
    device float* policy_valid [[buffer(14)]],
    device float* sample_valid [[buffer(15)]],
    constant uint& environment_count [[buffer(16)]],
    constant uint& rollout_step [[buffer(17)]],
    uint environment [[thread_position_in_grid]]) {
  if (environment >= environment_count) {
    return;
  }
  uint source_offset = environment;
  uint destination = rollout_step * environment_count + environment;
  uint grid_source = environment * 6 * 11 * 11;
  uint grid_destination = destination * 6 * 11 * 11;
  for (uint index = 0; index < 6 * 11 * 11; ++index) {
    grids[grid_destination + index] = source_grids[grid_source + index];
  }
  for (uint index = 0; index < 11; ++index) {
    features[destination * 11 + index] =
        source_features[environment * 11 + index];
  }
  for (uint index = 0; index < 3; ++index) {
    masks[destination * 3 + index] =
        source_masks[environment * 3 + index];
    actions[destination * 3 + index] =
        source_actions[environment * 3 + index];
  }
  old_log_probabilities[destination] =
      source_log_probabilities[source_offset];
  values[destination] = source_values[source_offset];
  policy_valid[destination] = source_policy_valid[source_offset];
  sample_valid[destination] =
      states[environment].status == kRunning ? 1.0f : 0.0f;
}

kernel void capture_step_result(
    device const StepResult* step_results [[buffer(0)]],
    device float* rewards [[buffer(1)]],
    device uint* dones [[buffer(2)]],
    constant uint& environment_count [[buffer(3)]],
    constant uint& rollout_step [[buffer(4)]],
    constant float& food_reward [[buffer(5)]],
    constant float& loss_reward [[buffer(6)]],
    constant float& win_bonus [[buffer(7)]],
    uint environment [[thread_position_in_grid]]) {
  if (environment >= environment_count) {
    return;
  }
  uint index = rollout_step * environment_count + environment;
  StepResult result = step_results[environment];
  float reward = result.ateFood != 0 ? food_reward : 0.0f;
  if (result.done != 0) {
    reward += result.event == kWonEvent ? win_bonus : loss_reward;
  }
  rewards[index] = reward;
  dones[index] = result.done;
}

kernel void compute_gae(
    device const float* values [[buffer(0)]],
    device const float* rewards [[buffer(1)]],
    device const uint* dones [[buffer(2)]],
    device const float* sample_valid [[buffer(3)]],
    device float* advantages [[buffer(4)]],
    device float* returns [[buffer(5)]],
    device const float* bootstrap_values [[buffer(6)]],
    constant uint& environment_count [[buffer(7)]],
    constant uint& rollout_steps [[buffer(8)]],
    constant float& discount [[buffer(9)]],
    constant float& gae_lambda [[buffer(10)]],
    uint environment [[thread_position_in_grid]]) {
  if (environment >= environment_count) {
    return;
  }
  float gae = 0.0f;
  for (uint reverse_step = 0; reverse_step < rollout_steps; ++reverse_step) {
    uint step = rollout_steps - 1 - reverse_step;
    uint index = step * environment_count + environment;
    if (sample_valid[index] == 0.0f) {
      advantages[index] = 0.0f;
      returns[index] = 0.0f;
      gae = 0.0f;
      continue;
    }
    float next_value = 0.0f;
    if (dones[index] == 0) {
      next_value = step + 1 == rollout_steps
                       ? bootstrap_values[environment]
                       : values[index + environment_count];
    }
    float delta = rewards[index] + discount * next_value - values[index];
    gae = delta + discount * gae_lambda *
                      (dones[index] == 0 ? gae : 0.0f);
    advantages[index] = gae;
    returns[index] = gae + values[index];
  }
}

kernel void gather_minibatch(
    device const uchar* source_grids [[buffer(0)]],
    device const float* source_features [[buffer(1)]],
    device const uchar* source_masks [[buffer(2)]],
    device const float* source_actions [[buffer(3)]],
    device const float* source_log_probabilities [[buffer(4)]],
    device const float* source_advantages [[buffer(5)]],
    device const float* source_returns [[buffer(6)]],
    device const float* source_policy_valid [[buffer(7)]],
    device const float* source_sample_valid [[buffer(8)]],
    device const uint* indices [[buffer(9)]],
    device uchar* grids [[buffer(10)]],
    device float* features [[buffer(11)]],
    device uchar* masks [[buffer(12)]],
    device float* actions [[buffer(13)]],
    device float* old_log_probabilities [[buffer(14)]],
    device float* advantages [[buffer(15)]],
    device float* returns [[buffer(16)]],
    device float* policy_valid [[buffer(17)]],
    device float* sample_valid [[buffer(18)]],
    constant uint& minibatch_size [[buffer(19)]],
    constant uint& valid_count [[buffer(20)]],
    constant uint& rollout_size [[buffer(21)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= minibatch_size) {
    return;
  }
  uint source = indices[row];
  uint grid_destination = row * 6 * 11 * 11;
  uint action_destination = row * 3;
  if (row >= valid_count || source >= rollout_size) {
    for (uint index = 0; index < 6 * 11 * 11; ++index) {
      grids[grid_destination + index] = 0;
    }
    for (uint index = 0; index < 11; ++index) {
      features[row * 11 + index] = 0.0f;
    }
    for (uint index = 0; index < 3; ++index) {
      masks[action_destination + index] = 0;
      actions[action_destination + index] = 0.0f;
    }
    old_log_probabilities[row] = 0.0f;
    advantages[row] = 0.0f;
    returns[row] = 0.0f;
    policy_valid[row] = 0.0f;
    sample_valid[row] = 0.0f;
    return;
  }
  uint grid_source = source * 6 * 11 * 11;
  for (uint index = 0; index < 6 * 11 * 11; ++index) {
    grids[grid_destination + index] = source_grids[grid_source + index];
  }
  for (uint index = 0; index < 11; ++index) {
    features[row * 11 + index] = source_features[source * 11 + index];
  }
  for (uint index = 0; index < 3; ++index) {
    masks[action_destination + index] = source_masks[source * 3 + index];
    actions[action_destination + index] = source_actions[source * 3 + index];
  }
  old_log_probabilities[row] = source_log_probabilities[source];
  advantages[row] = source_advantages[source];
  returns[row] = source_returns[source];
  policy_valid[row] = source_policy_valid[source];
  sample_valid[row] = source_sample_valid[source];
}
)metal";

std::string ErrorMessage(NSError* error, const char* context) {
  if (error == nil) {
    return context;
  }
  return std::string(context) + ": " +
         error.localizedDescription.UTF8String;
}

}  // namespace

struct RolloutBuffer::Impl {
  Impl(id<MTLDevice> metalDevice, id<MTLCommandQueue> metalQueue,
       std::size_t environments, std::size_t steps, std::size_t minibatch,
       float food, float loss, float win)
      : device(metalDevice),
        queue(metalQueue),
        environmentCount(static_cast<std::uint32_t>(environments)),
        rolloutSteps(static_cast<std::uint32_t>(steps)),
        minibatchSize(static_cast<std::uint32_t>(minibatch)),
        foodReward(food),
        lossReward(loss),
        winBonus(win) {
    if (device == nil || queue == nil || queue.device != device ||
        environments == 0 || environments > 512 || steps == 0 ||
        steps > 4096 || minibatch == 0 || minibatch > 2048 ||
        environments > std::numeric_limits<std::size_t>::max() / steps ||
        environments * steps > 262144 ||
        !std::isfinite(foodReward) || !std::isfinite(lossReward) ||
        !std::isfinite(winBonus)) {
      throw std::invalid_argument("Invalid Metal rollout configuration");
    }
    const std::size_t total = environments * steps;
    NSError* error = nil;
    NSString* source = [NSString stringWithUTF8String:kRolloutKernels];
    id<MTLLibrary> library =
        [device newLibraryWithSource:source options:nil error:&error];
    if (library == nil) {
      throw std::runtime_error(
          ErrorMessage(error, "Could not compile Metal rollout kernels"));
    }
    capturePipeline = CreatePipeline(library, @"capture_before_step");
    resultPipeline = CreatePipeline(library, @"capture_step_result");
    gaePipeline = CreatePipeline(library, @"compute_gae");
    gatherPipeline = CreatePipeline(library, @"gather_minibatch");

    grids = NewBuffer(total * kGridElements);
    features = NewBuffer(total * kFeatureCount * sizeof(float));
    masks = NewBuffer(total * kActionCount);
    actions = NewBuffer(total * kActionCount * sizeof(float));
    oldLogProbabilities = NewBuffer(total * sizeof(float));
    values = NewBuffer(total * sizeof(float));
    policyValid = NewBuffer(total * sizeof(float));
    sampleValid = NewBuffer(total * sizeof(float));
    rewards = NewBuffer(total * sizeof(float));
    dones = NewBuffer(total * sizeof(std::uint32_t));
    advantages = NewBuffer(total * sizeof(float));
    returns = NewBuffer(total * sizeof(float));
    normalizedAdvantages = NewBuffer(total * sizeof(float));
    bootstrapValues = NewBuffer(environments * sizeof(float));

    batchGrids = NewBuffer(minibatch * kGridElements);
    batchFeatures = NewBuffer(minibatch * kFeatureCount * sizeof(float));
    batchMasks = NewBuffer(minibatch * kActionCount);
    batchActions = NewBuffer(minibatch * kActionCount * sizeof(float));
    batchOldLogProbabilities = NewBuffer(minibatch * sizeof(float));
    batchAdvantages = NewBuffer(minibatch * sizeof(float));
    batchReturns = NewBuffer(minibatch * sizeof(float));
    batchPolicyValid = NewBuffer(minibatch * sizeof(float));
    batchSampleValid = NewBuffer(minibatch * sizeof(float));
    batchLogits = NewBuffer(minibatch * kActionCount * sizeof(float));
    batchValues = NewBuffer(minibatch * sizeof(float));
    batchLoss = NewBuffer(sizeof(float));
    batchLearningRate = NewBuffer(sizeof(float));
    *static_cast<float*>(batchLearningRate.contents) = 3.0e-4F;

    MPSGraphTensor* advantageInput =
        [normalizationGraph placeholderWithShape:@[@(total)]
                                            name:@"RolloutAdvantages"];
    MPSGraphTensor* validInput =
        [normalizationGraph placeholderWithShape:@[@(total)]
                                            name:@"RolloutSampleValid"];
    MPSGraphTensor* count = [normalizationGraph
        reductionSumWithTensor:validInput
                          axes:@[@0]
                          name:@"ValidSampleCount"];
    MPSGraphTensor* safeCount =
        [normalizationGraph maximumWithPrimaryTensor:count
                                    secondaryTensor:[normalizationGraph
                                        constantWithScalar:1.0F
                                                 dataType:MPSDataTypeFloat32]
                                               name:@"SafeSampleCount"];
    MPSGraphTensor* maskedAdvantage =
        [normalizationGraph multiplicationWithPrimaryTensor:advantageInput
                                             secondaryTensor:validInput
                                                        name:@"MaskedAdvantage"];
    MPSGraphTensor* mean = [normalizationGraph
        multiplicationWithPrimaryTensor:
            [normalizationGraph reductionSumWithTensor:maskedAdvantage
                                                  axes:@[@0]
                                                  name:@"AdvantageSum"]
                        secondaryTensor:[normalizationGraph
                            reciprocalWithTensor:safeCount
                                            name:@"SampleCountInverse"]
                                   name:@"AdvantageMean"];
    MPSGraphTensor* centered =
        [normalizationGraph subtractionWithPrimaryTensor:advantageInput
                                       secondaryTensor:mean
                                                  name:@"CenteredAdvantage"];
    MPSGraphTensor* squared =
        [normalizationGraph multiplicationWithPrimaryTensor:centered
                                             secondaryTensor:centered
                                                        name:@"SquaredDeviation"];
    MPSGraphTensor* maskedSquared =
        [normalizationGraph multiplicationWithPrimaryTensor:squared
                                             secondaryTensor:validInput
                                                        name:@"MaskedDeviation"];
    MPSGraphTensor* variance = [normalizationGraph
        multiplicationWithPrimaryTensor:
            [normalizationGraph reductionSumWithTensor:maskedSquared
                                                  axes:@[@0]
                                                  name:@"DeviationSum"]
                        secondaryTensor:[normalizationGraph
                            reciprocalWithTensor:safeCount
                                            name:@"VarianceCountInverse"]
                                   name:@"AdvantageVariance"];
    MPSGraphTensor* stabilizedVariance =
        [normalizationGraph additionWithPrimaryTensor:variance
                                     secondaryTensor:[normalizationGraph
                                         constantWithScalar:1.0e-8F
                                                  dataType:MPSDataTypeFloat32]
                                                name:@"StabilizedVariance"];
    MPSGraphTensor* standardDeviation =
        [normalizationGraph squareRootWithTensor:stabilizedVariance
                                            name:@"AdvantageStdDev"];
    MPSGraphTensor* normalized =
        [normalizationGraph multiplicationWithPrimaryTensor:centered
                                             secondaryTensor:[normalizationGraph
                                                 reciprocalWithTensor:
                                                     standardDeviation
                                                             name:@"StdDevInverse"]
                                                        name:@"NormalizedAdvantage"];
    normalized = [normalizationGraph multiplicationWithPrimaryTensor:normalized
                                                    secondaryTensor:validInput
                                                               name:@"MaskedNormalizedAdvantage"];
    normalizationInput = advantageInput;
    normalizationValidInput = validInput;
    normalizationOutput = normalized;

    minibatchData.grid = (__bridge void*)batchGrids;
    minibatchData.features = (__bridge void*)batchFeatures;
    minibatchData.actionMasks = (__bridge void*)batchMasks;
    minibatchData.actionOneHot = (__bridge void*)batchActions;
    minibatchData.oldLogProbabilities =
        (__bridge void*)batchOldLogProbabilities;
    minibatchData.advantages = (__bridge void*)batchAdvantages;
    minibatchData.returns = (__bridge void*)batchReturns;
    minibatchData.policyValid = (__bridge void*)batchPolicyValid;
    minibatchData.sampleValid = (__bridge void*)batchSampleValid;
    minibatchData.learningRate = (__bridge void*)batchLearningRate;
    minibatchData.logits = (__bridge void*)batchLogits;
    minibatchData.values = (__bridge void*)batchValues;
    minibatchData.loss = (__bridge void*)batchLoss;
  }

  id<MTLComputePipelineState> CreatePipeline(id<MTLLibrary> library,
                                              NSString* name) {
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
      throw std::runtime_error(
          std::string("Metal rollout kernel was not found: ") +
          name.UTF8String);
    }
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
      throw std::runtime_error(
          ErrorMessage(error, "Could not create Metal rollout pipeline"));
    }
    return pipeline;
  }

  id<MTLBuffer> NewBuffer(std::size_t bytes) {
    id<MTLBuffer> buffer =
        [device newBufferWithLength:bytes
                            options:MTLResourceStorageModeShared];
    if (buffer == nil) {
      throw std::runtime_error("Could not allocate Metal rollout buffer");
    }
    return buffer;
  }

  id<MTLBuffer> RequiredBuffer(void* pointer, std::size_t bytes,
                               const char* label) const {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)pointer;
    if (buffer == nil || buffer.device != device || buffer.length < bytes) {
      throw std::invalid_argument(std::string("Invalid Metal rollout buffer: ") +
                                  label);
    }
    return buffer;
  }

  void EncodeBefore(std::uint32_t step,
                    const DeviceObservationBuffers& source,
                    const DevicePolicyActionBuffers& action,
                    void* valuePointer, void* commandBufferPointer) {
    if (step >= rolloutSteps || source.environmentCount != environmentCount ||
        source.device != (__bridge void*)device ||
        source.commandQueue != (__bridge void*)queue) {
      throw std::invalid_argument(
          "Metal rollout source does not match the rollout batch");
    }
    id<MTLBuffer> stateBuffer =
        RequiredBuffer(source.states, environmentCount * 56U, "game states");
    id<MTLBuffer> gridBuffer =
        RequiredBuffer(source.grids, environmentCount * kGridElements,
                       "observation grids");
    id<MTLBuffer> featureBuffer =
        RequiredBuffer(source.features,
                       environmentCount * kFeatureCount * sizeof(float),
                       "observation features");
    id<MTLBuffer> maskBuffer =
        RequiredBuffer(source.actionMasks, environmentCount * kActionCount,
                       "action masks");
    id<MTLBuffer> actionBuffer =
        RequiredBuffer(action.actionOneHot,
                       environmentCount * kActionCount * sizeof(float),
                       "sampled actions");
    id<MTLBuffer> logProbabilityBuffer =
        RequiredBuffer(action.oldLogProbabilities,
                       environmentCount * sizeof(float),
                       "old log probabilities");
    id<MTLBuffer> valueBuffer =
        RequiredBuffer(valuePointer, environmentCount * sizeof(float),
                       "estimated values");
    id<MTLBuffer> policyBuffer =
        RequiredBuffer(action.policyValid,
                       environmentCount * sizeof(float), "policy validity");

    const bool ownsCommandBuffer = commandBufferPointer == nullptr;
    id<MTLCommandBuffer> commandBuffer =
        ownsCommandBuffer ? [queue commandBuffer]
                          : (__bridge id<MTLCommandBuffer>)commandBufferPointer;
    if (commandBuffer == nil || commandBuffer.commandQueue != queue) {
      throw std::invalid_argument(
          "Metal rollout command buffer must use the rollout command queue");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error(
          "Could not encode Metal rollout observation capture");
    }
    [encoder setComputePipelineState:capturePipeline];
    NSArray<id<MTLBuffer>>* sources =
        @[ stateBuffer, gridBuffer, featureBuffer, maskBuffer, actionBuffer,
           logProbabilityBuffer, valueBuffer, policyBuffer, grids, features,
           masks, actions, oldLogProbabilities, values, policyValid,
           sampleValid ];
    for (NSUInteger index = 0; index < sources.count; ++index) {
      [encoder setBuffer:sources[index] offset:0 atIndex:index];
    }
    [encoder setBytes:&environmentCount
               length:sizeof(environmentCount)
              atIndex:16];
    [encoder setBytes:&step length:sizeof(step) atIndex:17];
    const NSUInteger width = std::min<NSUInteger>(
        capturePipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      [commandBuffer commit];
    }
  }

  void EncodeAfter(std::uint32_t step, void* resultPointer,
                   void* commandBufferPointer) {
    if (step >= rolloutSteps) {
      throw std::out_of_range("Metal rollout step is out of range");
    }
    id<MTLBuffer> resultBuffer =
        RequiredBuffer(resultPointer,
                       environmentCount * 3U * sizeof(std::uint32_t),
                       "step results");
    const bool ownsCommandBuffer = commandBufferPointer == nullptr;
    id<MTLCommandBuffer> commandBuffer =
        ownsCommandBuffer ? [queue commandBuffer]
                          : (__bridge id<MTLCommandBuffer>)commandBufferPointer;
    if (commandBuffer == nil || commandBuffer.commandQueue != queue) {
      throw std::invalid_argument(
          "Metal rollout command buffer must use the rollout command queue");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not encode Metal rollout rewards");
    }
    [encoder setComputePipelineState:resultPipeline];
    [encoder setBuffer:resultBuffer offset:0 atIndex:0];
    [encoder setBuffer:rewards offset:0 atIndex:1];
    [encoder setBuffer:dones offset:0 atIndex:2];
    [encoder setBytes:&environmentCount
               length:sizeof(environmentCount)
              atIndex:3];
    [encoder setBytes:&step length:sizeof(step) atIndex:4];
    [encoder setBytes:&foodReward length:sizeof(foodReward) atIndex:5];
    [encoder setBytes:&lossReward length:sizeof(lossReward) atIndex:6];
    [encoder setBytes:&winBonus length:sizeof(winBonus) atIndex:7];
    const NSUInteger width = std::min<NSUInteger>(
        resultPipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      [commandBuffer commit];
    }
  }

  void ComputeAdvantages(float discountValue, float lambdaValue,
                         void* bootstrapPointer,
                         void* commandBufferPointer) {
    if (!std::isfinite(discountValue) || discountValue < 0.0F ||
        discountValue >= 1.0F || !std::isfinite(lambdaValue) ||
        lambdaValue < 0.0F || lambdaValue > 1.0F) {
      throw std::invalid_argument("Invalid Metal GAE configuration");
    }
    id<MTLBuffer> bootstrap =
        RequiredBuffer(bootstrapPointer,
                       environmentCount * sizeof(float), "bootstrap values");
    const std::uint32_t discountEnvCount = environmentCount;
    const std::uint32_t discountSteps = rolloutSteps;
    const bool ownsCommandBuffer = commandBufferPointer == nullptr;
    id<MTLCommandBuffer> commandBuffer =
        ownsCommandBuffer ? [queue commandBuffer]
                          : (__bridge id<MTLCommandBuffer>)commandBufferPointer;
    if (commandBuffer == nil || commandBuffer.commandQueue != queue) {
      throw std::invalid_argument(
          "Metal rollout command buffer must use the rollout command queue");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not encode Metal GAE calculation");
    }
    [encoder setComputePipelineState:gaePipeline];
    [encoder setBuffer:values offset:0 atIndex:0];
    [encoder setBuffer:rewards offset:0 atIndex:1];
    [encoder setBuffer:dones offset:0 atIndex:2];
    [encoder setBuffer:sampleValid offset:0 atIndex:3];
    [encoder setBuffer:advantages offset:0 atIndex:4];
    [encoder setBuffer:returns offset:0 atIndex:5];
    [encoder setBuffer:bootstrap offset:0 atIndex:6];
    [encoder setBytes:&discountEnvCount
               length:sizeof(discountEnvCount)
              atIndex:7];
    [encoder setBytes:&discountSteps
               length:sizeof(discountSteps)
              atIndex:8];
    [encoder setBytes:&discountValue length:sizeof(discountValue) atIndex:9];
    [encoder setBytes:&lambdaValue length:sizeof(lambdaValue) atIndex:10];
    const NSUInteger width = std::min<NSUInteger>(
        gaePipeline.maxTotalThreadsPerThreadgroup, environmentCount);
    [encoder dispatchThreads:MTLSizeMake(environmentCount, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      [commandBuffer commit];
    }

    MPSGraphTensorDataDictionary* results = @{
      normalizationOutput : [[MPSGraphTensorData alloc]
          initWithMTLBuffer:normalizedAdvantages
                      shape:@[@(environmentCount * rolloutSteps)]
                   dataType:MPSDataTypeFloat32]
    };
    NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds = @{
      normalizationInput : [[MPSGraphTensorData alloc]
          initWithMTLBuffer:advantages
                      shape:@[@(environmentCount * rolloutSteps)]
                   dataType:MPSDataTypeFloat32],
      normalizationValidInput : [[MPSGraphTensorData alloc]
          initWithMTLBuffer:sampleValid
                      shape:@[@(environmentCount * rolloutSteps)]
                   dataType:MPSDataTypeFloat32]
    };
    if (ownsCommandBuffer) {
      [normalizationGraph runWithMTLCommandQueue:queue
                                           feeds:feeds
                                targetOperations:nil
                               resultsDictionary:results];
    } else {
      MPSCommandBuffer* sharedCommandBuffer =
          (__bridge MPSCommandBuffer*)commandBufferPointer;
      [normalizationGraph encodeToCommandBuffer:sharedCommandBuffer
                                          feeds:feeds
                               targetOperations:nil
                              resultsDictionary:results
                            executionDescriptor:nil];
    }
  }

  void Gather(std::span<const std::uint32_t> indices,
              std::size_t validCount, void* commandBufferPointer) {
    if (indices.size() > minibatchSize || validCount > indices.size()) {
      throw std::invalid_argument("Invalid Metal PPO minibatch indices");
    }
    std::vector<std::uint32_t> packed(minibatchSize,
                                      std::numeric_limits<std::uint32_t>::max());
    std::copy(indices.begin(), indices.end(), packed.begin());
    id<MTLBuffer> indexBuffer =
        [device newBufferWithBytes:packed.data()
                            length:packed.size() * sizeof(std::uint32_t)
                           options:MTLResourceStorageModeShared];
    if (indexBuffer == nil) {
      throw std::runtime_error("Could not allocate Metal minibatch indices");
    }
    indexBuffers.push_back(indexBuffer);
    const bool ownsCommandBuffer = commandBufferPointer == nullptr;
    id<MTLCommandBuffer> commandBuffer =
        ownsCommandBuffer ? [queue commandBuffer]
                          : (__bridge id<MTLCommandBuffer>)commandBufferPointer;
    if (commandBuffer == nil || commandBuffer.commandQueue != queue) {
      throw std::invalid_argument(
          "Metal rollout command buffer must use the rollout command queue");
    }
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("Could not encode Metal minibatch gather");
    }
    [encoder setComputePipelineState:gatherPipeline];
    NSArray<id<MTLBuffer>>* buffers =
        @[ grids, features, masks, actions, oldLogProbabilities,
           normalizedAdvantages, returns, policyValid, sampleValid,
           indexBuffer, batchGrids, batchFeatures, batchMasks, batchActions,
           batchOldLogProbabilities, batchAdvantages, batchReturns,
           batchPolicyValid, batchSampleValid ];
    for (NSUInteger index = 0; index < buffers.count; ++index) {
      [encoder setBuffer:buffers[index] offset:0 atIndex:index];
    }
    const std::uint32_t count =
        static_cast<std::uint32_t>(minibatchSize);
    const std::uint32_t valid =
        static_cast<std::uint32_t>(validCount);
    const std::uint32_t total =
        environmentCount * rolloutSteps;
    [encoder setBytes:&count length:sizeof(count) atIndex:19];
    [encoder setBytes:&valid length:sizeof(valid) atIndex:20];
    [encoder setBytes:&total length:sizeof(total) atIndex:21];
    const NSUInteger width = std::min<NSUInteger>(
        gatherPipeline.maxTotalThreadsPerThreadgroup, minibatchSize);
    [encoder dispatchThreads:MTLSizeMake(minibatchSize, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    if (ownsCommandBuffer) {
      [commandBuffer commit];
    }
  }

  void Synchronize(void* commandBufferPointer = nullptr) {
    id<MTLCommandBuffer> commandBuffer = nil;
    if (commandBufferPointer == nullptr) {
      commandBuffer = [queue commandBuffer];
    } else {
      MPSCommandBuffer* sharedCommandBuffer =
          (__bridge MPSCommandBuffer*)commandBufferPointer;
      if (sharedCommandBuffer.commandQueue != queue) {
        throw std::invalid_argument(
            "Metal rollout command buffer must use the rollout command queue");
      }
      commandBuffer = sharedCommandBuffer.rootCommandBuffer;
    }
    if (commandBuffer == nil) {
      throw std::runtime_error(
          "Could not create Metal rollout synchronization command buffer");
    }
    if (commandBufferPointer == nullptr) {
      [commandBuffer commit];
    }
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(ErrorMessage(
          commandBuffer.error, "Metal rollout command queue failed"));
    }
    indexBuffers.clear();
  }

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::uint32_t environmentCount;
  std::uint32_t rolloutSteps;
  std::uint32_t minibatchSize;
  float foodReward;
  float lossReward;
  float winBonus;
  id<MTLComputePipelineState> capturePipeline = nil;
  id<MTLComputePipelineState> resultPipeline = nil;
  id<MTLComputePipelineState> gaePipeline = nil;
  id<MTLComputePipelineState> gatherPipeline = nil;
  MPSGraph* normalizationGraph = [MPSGraph new];
  MPSGraphTensor* normalizationInput = nil;
  MPSGraphTensor* normalizationValidInput = nil;
  MPSGraphTensor* normalizationOutput = nil;
  id<MTLBuffer> grids = nil;
  id<MTLBuffer> features = nil;
  id<MTLBuffer> masks = nil;
  id<MTLBuffer> actions = nil;
  id<MTLBuffer> oldLogProbabilities = nil;
  id<MTLBuffer> values = nil;
  id<MTLBuffer> policyValid = nil;
  id<MTLBuffer> sampleValid = nil;
  id<MTLBuffer> rewards = nil;
  id<MTLBuffer> dones = nil;
  id<MTLBuffer> advantages = nil;
  id<MTLBuffer> returns = nil;
  id<MTLBuffer> normalizedAdvantages = nil;
  id<MTLBuffer> bootstrapValues = nil;
  id<MTLBuffer> batchGrids = nil;
  id<MTLBuffer> batchFeatures = nil;
  id<MTLBuffer> batchMasks = nil;
  id<MTLBuffer> batchActions = nil;
  id<MTLBuffer> batchOldLogProbabilities = nil;
  id<MTLBuffer> batchAdvantages = nil;
  id<MTLBuffer> batchReturns = nil;
  id<MTLBuffer> batchPolicyValid = nil;
  id<MTLBuffer> batchSampleValid = nil;
  id<MTLBuffer> batchLogits = nil;
  id<MTLBuffer> batchValues = nil;
  id<MTLBuffer> batchLoss = nil;
  id<MTLBuffer> batchLearningRate = nil;
  PPOBuffers minibatchData;
  std::vector<id<MTLBuffer>> indexBuffers;
};

RolloutBuffer::RolloutBuffer(void* metalDevice, void* commandQueue,
                             std::size_t environmentCount,
                             std::size_t rolloutSteps,
                             std::size_t minibatchSize, float foodReward,
                             float lossReward, float winBonus)
    : impl_(std::make_unique<Impl>(
          (__bridge id<MTLDevice>)metalDevice,
          (__bridge id<MTLCommandQueue>)commandQueue, environmentCount,
          rolloutSteps, minibatchSize, foodReward, lossReward, winBonus)) {}

RolloutBuffer::~RolloutBuffer() = default;
RolloutBuffer::RolloutBuffer(RolloutBuffer&&) noexcept = default;
RolloutBuffer& RolloutBuffer::operator=(RolloutBuffer&&) noexcept = default;

void RolloutBuffer::captureBeforeStep(
    std::size_t step, const DeviceObservationBuffers& observations,
    const DevicePolicyActionBuffers& actions, void* values,
    void* commandBuffer) {
  impl_->EncodeBefore(static_cast<std::uint32_t>(step), observations, actions,
                      values, commandBuffer);
}

void RolloutBuffer::captureAfterStep(std::size_t step, void* stepResults,
                                     void* commandBuffer) {
  impl_->EncodeAfter(static_cast<std::uint32_t>(step), stepResults,
                     commandBuffer);
}

void RolloutBuffer::computeAdvantages(float discount, float gaeLambda,
                                      void* bootstrapValues,
                                      void* commandBuffer) {
  impl_->ComputeAdvantages(discount, gaeLambda, bootstrapValues,
                           commandBuffer);
}

void RolloutBuffer::gather(std::span<const std::uint32_t> indices,
                           std::size_t validCount, void* commandBuffer) {
  impl_->Gather(indices, validCount, commandBuffer);
}

void RolloutBuffer::setLearningRate(float learningRate) {
  if (!std::isfinite(learningRate) || learningRate < 0.0F) {
    throw std::invalid_argument("Metal PPO learning rate must be nonnegative");
  }
  *static_cast<float*>(impl_->batchLearningRate.contents) = learningRate;
}

PPOBuffers RolloutBuffer::minibatchBuffers() const noexcept {
  return impl_->minibatchData;
}

void RolloutBuffer::synchronize(void* commandBuffer) {
  impl_->Synchronize(commandBuffer);
}

}  // namespace snake::training::metal
