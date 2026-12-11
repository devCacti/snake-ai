#include "snake/training/training.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestSettingsValidation() {
  snake::training::TrainingConfig config;
  Require(config.obstacleDensityPercent == 0,
          "Training defaults should start with no obstacles");
  snake::training::validate(config);

  config.modelName = "../outside";
  bool rejected = false;
  try {
    snake::training::validate(config);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "Model folder names must not allow path traversal");

  config = snake::training::TrainingConfig{};
  config.learningRate = std::numeric_limits<double>::quiet_NaN();
  rejected = false;
  try {
    snake::training::validate(config);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "Non-finite PPO values must be rejected");
}

void TestTrainingAndResume() {
  namespace fs = std::filesystem;
  const fs::path originalDirectory = fs::current_path();
  const fs::path temporaryDirectory =
      fs::temp_directory_path() /
      ("snake-ai-training-test-" +
       std::to_string(std::chrono::steady_clock::now()
                          .time_since_epoch()
                          .count()));
  fs::create_directories(temporaryDirectory);

  try {
    fs::current_path(temporaryDirectory);
    snake::training::TrainingConfig config;
    config.modelName = "training-smoke";
    config.device = snake::training::Device::CPU;
    config.environmentCount = 2;
    config.rolloutSteps = 8;
    config.totalIterations = 1;
    config.ppoEpochs = 1;
    config.minibatchSize = 4;
    config.boardWidth = 8;
    config.boardHeight = 8;
    config.initialSnakeLength = 3;
    config.maximumInitialSnakeLength = 3;
    config.curriculumEnabled = false;
    config.convolutionWidth = 8;
    config.hiddenSize = 16;
    config.evaluationInterval = 1;
    config.evaluationEpisodes = 2;
    config.checkpointInterval = 1;

    snake::training::TrainingSession firstRun;
    Require(firstRun.start(config), "A fresh training session should start");
    firstRun.join();
    const auto firstProgress = firstRun.progress();
    Require(firstProgress.state == snake::training::State::Completed,
            ("The training smoke run failed: " + firstProgress.error).c_str());
    Require(firstProgress.iteration == 1 && firstProgress.environmentSteps == 16,
            "One rollout should report its iteration and environment steps");
    Require(fs::exists(fs::path("checkpoints") / config.modelName / "latest.txt"),
            "Training should publish a resumable checkpoint pointer");

    config.totalIterations = 2;
    config.resumeLatest = true;
    snake::training::TrainingSession resumedRun;
    Require(resumedRun.start(config), "A resumed training session should start");
    resumedRun.join();
    const auto resumedProgress = resumedRun.progress();
    Require(resumedProgress.state == snake::training::State::Completed,
            ("The resumed training smoke run failed: " +
             resumedProgress.error)
                .c_str());
    Require(resumedProgress.iteration == 2 &&
                resumedProgress.environmentSteps == 32,
            "Resume should continue the iteration and environment-step counters");
    Require(fs::exists(fs::path("runs") / config.modelName),
            "Each training run should have a metrics directory");
  } catch (const std::exception&) {
    fs::current_path(originalDirectory);
    fs::remove_all(temporaryDirectory);
    throw;
  }

  fs::current_path(originalDirectory);
  fs::remove_all(temporaryDirectory);
}

}  // namespace

int main() {
  try {
    TestSettingsValidation();
    TestTrainingAndResume();
  } catch (const std::exception& error) {
    std::cerr << "Training test failed: " << error.what() << '\n';
    return 1;
  }

  std::cout << "All training tests passed\n";
  return 0;
}
