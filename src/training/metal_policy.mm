#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_policy.hpp"

#include "metal_ppo_graph.hpp"
#include "snake/env/environment.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace snake::training::metal {
namespace {

struct CheckpointHeader {
  char magic[8]{};
  std::uint32_t version = 0;
  std::uint64_t batchSize = 0;
  std::uint64_t convolutionWidth = 0;
  std::uint64_t hiddenSize = 0;
  float learningRate = 0.0F;
  float clipRange = 0.0F;
  float valueCoefficient = 0.0F;
  float entropyCoefficient = 0.0F;
  std::uint64_t optimizerSteps = 0;
  std::uint64_t parameterCount = 0;
};

CheckpointHeader ReadHeader(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  CheckpointHeader header;
  input.read(header.magic, sizeof(header.magic));
  input.read(reinterpret_cast<char*>(&header.version), sizeof(header.version));
  input.read(reinterpret_cast<char*>(&header.batchSize), sizeof(header.batchSize));
  input.read(reinterpret_cast<char*>(&header.convolutionWidth),
             sizeof(header.convolutionWidth));
  input.read(reinterpret_cast<char*>(&header.hiddenSize),
             sizeof(header.hiddenSize));
  input.read(reinterpret_cast<char*>(&header.learningRate),
             sizeof(header.learningRate));
  input.read(reinterpret_cast<char*>(&header.clipRange),
             sizeof(header.clipRange));
  input.read(reinterpret_cast<char*>(&header.valueCoefficient),
             sizeof(header.valueCoefficient));
  input.read(reinterpret_cast<char*>(&header.entropyCoefficient),
             sizeof(header.entropyCoefficient));
  input.read(reinterpret_cast<char*>(&header.optimizerSteps),
             sizeof(header.optimizerSteps));
  input.read(reinterpret_cast<char*>(&header.parameterCount),
             sizeof(header.parameterCount));
  constexpr char expectedMagic[8] = {'S', 'N', 'K', 'M', 'T', 'L', '0', '1'};
  if (!input || std::memcmp(header.magic, expectedMagic, sizeof(expectedMagic)) !=
                    0 ||
      header.version != 1 || header.batchSize == 0 ||
      header.convolutionWidth < 2 || header.convolutionWidth > 128 ||
      header.convolutionWidth % 2 != 0 || header.hiddenSize == 0 ||
      header.hiddenSize > 1024) {
    throw std::runtime_error("Checkpoint is not a supported Metal model");
  }
  return header;
}

std::uint64_t ReadIteration(const std::filesystem::path& checkpoint) {
  std::ifstream input(checkpoint.string() + ".state");
  std::string magic;
  std::uint64_t iteration = 0;
  if (!(input >> magic >> iteration) ||
      (magic != "SNAKE_METAL_STATE_1" &&
       magic != "SNAKE_METAL_STATE_2")) {
    throw std::runtime_error(
        "Metal checkpoint is missing trainer state metadata");
  }
  return iteration;
}

}  // namespace

struct CheckpointPolicy::Impl {
  explicit Impl(const std::filesystem::path& path)
      : iterationNumber(ReadIteration(path)) {
    const CheckpointHeader header = ReadHeader(path);
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      throw std::runtime_error("No Metal device is available for this checkpoint");
    }
    queue = [device newCommandQueue];
    if (queue == nil) {
      throw std::runtime_error("Could not create Metal policy command queue");
    }
    PPOConfig config;
    config.batchSize = 1;
    config.convolutionWidth =
        static_cast<std::size_t>(header.convolutionWidth);
    config.hiddenSize = static_cast<std::size_t>(header.hiddenSize);
    graph = std::make_unique<MetalPPOGraph>((__bridge void*)device,
                                            (__bridge void*)queue, config);
    graph->loadCheckpoint(path);
    gridBuffer = [device newBufferWithLength:6U * 11U * 11U
                                     options:MTLResourceStorageModeShared];
    featureBuffer = [device newBufferWithLength:11U * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    logitsBuffer = [device newBufferWithLength:3U * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    valuesBuffer = [device newBufferWithLength:sizeof(float)
                                       options:MTLResourceStorageModeShared];
    if (gridBuffer == nil || featureBuffer == nil || logitsBuffer == nil ||
        valuesBuffer == nil) {
      throw std::runtime_error("Could not allocate Metal policy buffers");
    }
    buffers.grid = (__bridge void*)gridBuffer;
    buffers.features = (__bridge void*)featureBuffer;
    buffers.logits = (__bridge void*)logitsBuffer;
    buffers.values = (__bridge void*)valuesBuffer;
  }

  game::Action SelectAction(const game::Game& currentGame) {
    const snake::env::Observation observation =
        snake::env::observe(currentGame);
    std::memcpy(gridBuffer.contents, observation.grid.data(),
                observation.grid.size());
    std::memcpy(featureBuffer.contents, observation.features.data(),
                observation.features.size() * sizeof(float));
    const bool hasSafeAction =
        std::any_of(observation.actionMask.begin(),
                    observation.actionMask.end(),
                    [](bool isSafe) { return isSafe; });
    if (!hasSafeAction) {
      return game::Action::Straight;
    }
    graph->infer(buffers);
    graph->synchronize();
    const auto* logits = static_cast<const float*>(logitsBuffer.contents);
    std::size_t selected = 0;
    bool selectedSafe = false;
    float bestLogit = 0.0F;
    for (std::size_t action = 0; action < observation.actionMask.size();
         ++action) {
      if (!observation.actionMask[action]) {
        continue;
      }
      if (!selectedSafe || logits[action] > bestLogit) {
        selected = action;
        bestLogit = logits[action];
        selectedSafe = true;
      }
    }
    return static_cast<game::Action>(selected);
  }

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLBuffer> gridBuffer = nil;
  id<MTLBuffer> featureBuffer = nil;
  id<MTLBuffer> logitsBuffer = nil;
  id<MTLBuffer> valuesBuffer = nil;
  PPOBuffers buffers;
  std::unique_ptr<MetalPPOGraph> graph;
  std::uint64_t iterationNumber = 0;
};

CheckpointPolicy::CheckpointPolicy(const std::filesystem::path& checkpoint)
    : impl_(std::make_unique<Impl>(checkpoint)) {}

CheckpointPolicy::~CheckpointPolicy() = default;

game::Action CheckpointPolicy::action(const game::Game& game) {
  return impl_->SelectAction(game);
}

std::uint64_t CheckpointPolicy::iteration() const noexcept {
  return impl_->iterationNumber;
}

}  // namespace snake::training::metal
