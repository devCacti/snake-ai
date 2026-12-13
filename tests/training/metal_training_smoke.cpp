#include "snake/training/run_catalog.hpp"
#include "snake/training/training.hpp"
#include "snake/game/game.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  const std::string modelName =
      "metal-training-smoke-" +
      std::to_string(std::chrono::steady_clock::now()
                         .time_since_epoch()
                         .count());
  try {
    snake::training::TrainingConfig config;
    config.modelName = modelName;
    config.device = snake::training::Device::Metal;
    config.seed = 1234;
    config.environmentCount = 2;
    config.cpuThreads = 1;
    config.rolloutSteps = 8;
    config.totalIterations = 1;
    config.ppoEpochs = 1;
    config.minibatchSize = 8;
    config.boardWidth = 8;
    config.boardHeight = 8;
    config.initialSnakeLength = 1;
    config.maximumInitialSnakeLength = 1;
    config.curriculumEnabled = false;
    config.convolutionWidth = 8;
    config.hiddenSize = 16;
    config.evaluationEpisodes = 2;
    config.evaluationInterval = 10;
    config.checkpointInterval = 1;

    snake::training::TrainingSession session;
    Require(session.start(config), "Metal training session did not start");
    session.join();
    const snake::training::Progress progress = session.progress();
    if (progress.state != snake::training::State::Completed) {
      throw std::runtime_error("Metal training failed: " + progress.error);
    }
    Require(progress.iteration == 1,
            "Metal training did not complete the requested update");

    const auto runs = snake::training::discoverModelRuns();
    const auto run = std::find_if(
        runs.begin(), runs.end(),
        [&modelName](const auto& value) { return value.modelName == modelName; });
    Require(run != runs.end(), "Metal training run was not catalogued");
    const fs::path latest =
        snake::training::checkpointPath(*run,
                                        snake::training::CheckpointKind::Latest);
    Require(fs::is_regular_file(latest),
            "Metal training did not save a latest checkpoint");
    Require(latest.extension() == ".metal",
            "Metal training saved an unexpected checkpoint format");

    config.resumeLatest = true;
    config.totalIterations = 2;
    snake::training::TrainingSession resumedSession;
    Require(resumedSession.start(config),
            "Metal training session did not resume");
    resumedSession.join();
    const snake::training::Progress resumedProgress =
        resumedSession.progress();
    if (resumedProgress.state != snake::training::State::Completed) {
      throw std::runtime_error("Metal resume failed: " +
                               resumedProgress.error);
    }
    Require(resumedProgress.iteration == 2,
            "Metal checkpoint resume did not continue from its saved update");
    const auto resumedRuns = snake::training::discoverModelRuns();
    const auto resumedRun = std::find_if(
        resumedRuns.begin(), resumedRuns.end(), [&modelName](const auto& value) {
          return value.modelName == modelName &&
                 value.latestIteration == 2;
        });
    Require(resumedRun != resumedRuns.end(),
            "Metal resume did not publish its latest checkpoint");

    const fs::path resumedCheckpoint = snake::training::checkpointPath(
        *resumedRun, snake::training::CheckpointKind::Latest);
    snake::training::CheckpointPolicy policy(resumedCheckpoint);
    Require(policy.iteration() == 2,
            "Metal inference policy reported the wrong checkpoint iteration");
    const snake::game::Game game;
    const snake::game::Action action = policy.action(game);
    const auto safeActions = game.safeActions();
    Require(safeActions[static_cast<std::size_t>(action)],
            "Metal checkpoint inference selected an unsafe action");

    fs::remove_all(fs::path("runs") / modelName);
    fs::remove_all(fs::path("checkpoints") / modelName);
  } catch (const std::exception& error) {
    std::cerr << "Metal training smoke test failed: " << error.what() << '\n';
    fs::remove_all(fs::path("runs") / modelName);
    fs::remove_all(fs::path("checkpoints") / modelName);
    return 1;
  }
  std::cout << "Metal training session smoke test passed\n";
  return 0;
}
