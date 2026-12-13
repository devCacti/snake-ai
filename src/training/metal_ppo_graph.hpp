#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace snake::training::metal {

// Buffer fields are Objective-C id<MTLBuffer> objects passed as opaque pointers.
// In Objective-C++ callers should convert with (__bridge void*)buffer.
struct PPOBuffers {
  void* grid = nullptr;       // uint8 [batch, 6, 11, 11] (cast on GPU)
  void* features = nullptr;   // float32 [batch, 11]
  void* actionMasks = nullptr;  // uint8 [batch, 3], 1 for valid actions
  void* actionOneHot = nullptr;  // float32 [batch, 3]
  void* oldLogProbabilities = nullptr;  // float32 [batch]
  void* advantages = nullptr;  // float32 [batch]
  void* returns = nullptr;  // float32 [batch]
  void* policyValid = nullptr;  // float32 [batch], zero excludes policy loss
  void* sampleValid = nullptr;  // float32 [batch], zero excludes padded rows
  void* learningRate = nullptr;  // float32 scalar
  void* logits = nullptr;  // float32 [batch, 3]
  void* values = nullptr;  // float32 [batch]
  void* loss = nullptr;  // float32 scalar
};

struct PPOConfig {
  std::size_t batchSize = 1;
  std::size_t convolutionWidth = 32;
  std::size_t hiddenSize = 128;
  float learningRate = 3.0e-4F;
  float clipRange = 0.2F;
  float valueCoefficient = 0.5F;
  float entropyCoefficient = 0.01F;
};

// A standalone MPSGraph actor-critic with the trainer's three padded 3x3
// convolutions, shared fully-connected layer, policy head and value head.
// Model parameters and Adam state are owned by this object and remain graph /
// Metal resident. Caller-owned input and output buffers are bound directly;
// this module never maps them or copies tensor contents through the CPU.
// The model starts from a deterministic random initialization. Versioned
// checkpoints preserve its weights, Adam state, optimizer step, and config.
//
// The device and command queue arguments are opaque id<MTLDevice> and
// id<MTLCommandQueue> values, bridged to void* in Objective-C++.
// Grid and mask buffers use the byte layouts
// emitted by the Metal environment; features, actions, rollout values and
// outputs are contiguous float32.
class MetalPPOGraph {
 public:
  MetalPPOGraph(void* metalDevice, void* commandQueue,
                const PPOConfig& config);
  ~MetalPPOGraph();

  MetalPPOGraph(const MetalPPOGraph&) = delete;
  MetalPPOGraph& operator=(const MetalPPOGraph&) = delete;
  MetalPPOGraph(MetalPPOGraph&&) noexcept;
  MetalPPOGraph& operator=(MetalPPOGraph&&) noexcept;

  std::size_t batchSize() const noexcept;
  std::uint64_t commandBufferContinuationCount() const noexcept;
  void* allocateSharedBuffer(std::size_t byteCount);

  // Enqueues GPU execution on the supplied queue, or encodes into the supplied
  // MPSCommandBuffer. logits and values are written to caller-owned buffers;
  // no CPU tensor readback occurs.
  void infer(const PPOBuffers& buffers, void* commandBuffer = nullptr);

  // Enqueues clipped PPO loss, automatic gradients, and Adam updates on the
  // supplied queue. Queue ordering preserves updates between calls.
  void trainStep(const PPOBuffers& buffers, void* commandBuffer = nullptr);
  void synchronize(void* commandBuffer = nullptr);
  void saveCheckpoint(const std::filesystem::path& path);
  void loadCheckpoint(const std::filesystem::path& path);
  void copyStateTo(MetalPPOGraph& target);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace snake::training::metal
