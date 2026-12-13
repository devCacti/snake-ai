#pragma once

#include "snake/game/game.hpp"

#include <array>
#include <memory>
#include <span>
#include <vector>

namespace snake::training::metal {

struct ObservationBatch {
  std::size_t environmentCount = 0;
  std::vector<std::uint8_t> grids;
  std::vector<float> features;
  std::vector<std::uint8_t> actionMasks;
};

struct DeviceObservationBuffers {
  std::size_t environmentCount = 0;
  void* device = nullptr;
  void* commandQueue = nullptr;
  void* states = nullptr;
  void* grids = nullptr;
  void* features = nullptr;
  void* actionMasks = nullptr;
};

struct DevicePolicyActionBuffers {
  void* actions = nullptr;
  void* actionOneHot = nullptr;
  void* oldLogProbabilities = nullptr;
  void* policyValid = nullptr;
};

struct DeviceStepResultBuffer {
  std::size_t environmentCount = 0;
  void* results = nullptr;
};

bool available() noexcept;
std::vector<float> addForValidation(std::span<const float> left,
                                    std::span<const float> right);

class Game {
 public:
  explicit Game(const snake::game::GameConfig& config);
  ~Game();

  Game(const Game&) = delete;
  Game& operator=(const Game&) = delete;
  Game(Game&&) noexcept;
  Game& operator=(Game&&) noexcept;

  snake::game::GameState state() const;
  std::array<bool, 3> safeActions() const;
  snake::game::StepResult step(snake::game::Action action);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class Batch {
 public:
  explicit Batch(std::span<const snake::game::GameConfig> configs);
  ~Batch();

  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;
  Batch(Batch&&) noexcept;
  Batch& operator=(Batch&&) noexcept;

  std::size_t size() const noexcept;
  // Creates an MPS command buffer; all encoders can share it until commit.
  void* beginCommandBuffer();
  void commitCommandBuffer(void* commandBuffer);
  std::vector<snake::game::GameState> states() const;
  // Dispatches observations and masks without waiting or copying them to CPU.
  // When given a command buffer, encodes into it without submitting it.
  DeviceObservationBuffers deviceObservationBuffers(
      void* commandBuffer = nullptr);
  // Samples masked actions on the same queue used by MetalPPOGraph.
  DevicePolicyActionBuffers samplePolicyActions(void* logits,
                                                bool deterministic = false,
                                                void* commandBuffer = nullptr);
  void enqueueStepFromDeviceActions(void* commandBuffer = nullptr);
  DeviceStepResultBuffer deviceStepResultBuffer() const;
  std::vector<snake::game::StepResult> waitForStepResults();
  std::vector<snake::game::StepResult> stepFromDeviceActions();
  std::vector<std::uint8_t> terminalEnvironments();
  std::vector<std::uint64_t> policyRandomStates();
  // Restores the shared prefix; extra batch slots keep their initial streams.
  void restorePolicyRandomStates(std::span<const std::uint64_t> states);
  void synchronize();
  ObservationBatch observations();
  std::vector<std::array<bool, 3>> safeActions();
  void reset(std::size_t environment,
             const snake::game::GameConfig& config);
  std::vector<snake::game::StepResult> step(
      std::span<const snake::game::Action> actions);
  std::vector<snake::game::StepResult> stepSequence(
      std::span<const snake::game::Action> actions,
      std::size_t stepCount);
  void simulateSequence(std::span<const snake::game::Action> actions,
                        std::size_t stepCount);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace snake::training::metal
