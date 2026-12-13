#pragma once

#include "metal_backend.hpp"
#include "metal_ppo_graph.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace snake::training::metal {

class RolloutBuffer {
 public:
  RolloutBuffer(void* metalDevice, void* commandQueue,
                std::size_t environmentCount, std::size_t rolloutSteps,
                std::size_t minibatchSize, float foodReward, float lossReward,
                float winBonus);
  ~RolloutBuffer();

  RolloutBuffer(const RolloutBuffer&) = delete;
  RolloutBuffer& operator=(const RolloutBuffer&) = delete;
  RolloutBuffer(RolloutBuffer&&) noexcept;
  RolloutBuffer& operator=(RolloutBuffer&&) noexcept;

  void captureBeforeStep(std::size_t step,
                         const DeviceObservationBuffers& observations,
                         const DevicePolicyActionBuffers& actions,
                         void* values, void* commandBuffer = nullptr);
  void captureAfterStep(std::size_t step, void* stepResults,
                        void* commandBuffer = nullptr);
  void computeAdvantages(float discount, float gaeLambda,
                         void* bootstrapValues,
                         void* commandBuffer = nullptr);
  void gather(std::span<const std::uint32_t> indices,
              std::size_t validCount, void* commandBuffer = nullptr);
  void setLearningRate(float learningRate);
  PPOBuffers minibatchBuffers() const noexcept;
  void synchronize(void* commandBuffer = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace snake::training::metal
