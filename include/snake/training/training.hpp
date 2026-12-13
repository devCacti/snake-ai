#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace snake::game {
class Game;
enum class Action : std::uint8_t;
}  // namespace snake::game

namespace snake::training {

enum class Device {
  Auto,
  CPU,
  CUDA,
  MPS,
  Metal,
};

struct TrainingConfig {
  std::string modelName = "snake_ppo_cnn_small";
  Device device = Device::Auto;
  std::uint64_t seed = 1;
  bool resumeLatest = false;

  std::size_t environmentCount = 64;
  int cpuThreads = 4;
  int rolloutSteps = 128;
  int totalIterations = 1000;
  int ppoEpochs = 4;
  int minibatchSize = 256;

  int boardWidth = 10;
  int boardHeight = 10;
  int obstacleDensityPercent = 0;
  int initialSnakeLength = 3;
  int maximumInitialSnakeLength = 5;
  bool curriculumEnabled = true;
  float curriculumAdvanceWinRate = 0.6F;

  int convolutionWidth = 32;
  int hiddenSize = 128;
  double learningRate = 0.0003;
  double discount = 0.99;
  double gaeLambda = 0.95;
  double clipRange = 0.2;
  double entropyCoefficient = 0.01;
  double valueCoefficient = 0.5;
  double maximumGradientNorm = 0.5;

  float foodReward = 1.0F;
  float lossReward = -1.0F;
  float winBonus = 5.0F;
  int evaluationInterval = 10;
  int evaluationEpisodes = 64;
  int checkpointInterval = 10;
};

enum class State {
  Idle,
  Starting,
  Running,
  Paused,
  Stopping,
  Completed,
  Failed,
};

struct Progress {
  State state = State::Idle;
  std::string message;
  std::string error;
  std::string deviceName;
  std::string runId;
  std::uint64_t iteration = 0;
  std::uint64_t environmentSteps = 0;
  std::uint64_t completedEpisodes = 0;
  std::uint64_t elapsedSeconds = 0;
  double environmentStepsPerSecond = 0.0;
  double recentEpisodeReward = 0.0;
  double recentAverageScore = 0.0;
  double recentWinRate = 0.0;
  double recentFillShare = 0.0;
  double bestFillShare = 0.0;
  double evaluationWinRate = 0.0;
  double evaluationFillShare = 0.0;
  double evaluationAverageScore = 0.0;
  int curriculumStage = 0;
};

class TrainingSession {
 public:
  TrainingSession();
  ~TrainingSession();

  TrainingSession(const TrainingSession&) = delete;
  TrainingSession& operator=(const TrainingSession&) = delete;

  // Starts one worker thread; false means this session is already active.
  bool start(TrainingConfig config);
  void setPaused(bool paused);
  void requestStop();
  Progress progress() const;
  bool isActive() const;
  void join();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class CheckpointPolicy {
 public:
  explicit CheckpointPolicy(
      const std::filesystem::path& checkpoint,
      Device device = Device::CPU);
  ~CheckpointPolicy();

  CheckpointPolicy(const CheckpointPolicy&) = delete;
  CheckpointPolicy& operator=(const CheckpointPolicy&) = delete;
  CheckpointPolicy(CheckpointPolicy&&) noexcept;
  CheckpointPolicy& operator=(CheckpointPolicy&&) noexcept;

  game::Action action(const game::Game& game);
  std::uint64_t iteration() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Validate settings before showing any training work as started.
void validate(const TrainingConfig& config);

}  // namespace snake::training
