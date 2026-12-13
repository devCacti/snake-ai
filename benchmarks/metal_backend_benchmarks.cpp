#include "metal_backend.hpp"

#include "snake/game/game.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double StepsPerSecond(std::size_t steps, Clock::duration duration) {
  const double seconds = std::chrono::duration<double>(duration).count();
  return seconds > 0.0 ? static_cast<double>(steps) / seconds : 0.0;
}

std::vector<snake::game::Action> MakeActionSequence(
    std::size_t environmentCount, int stepCount) {
  std::vector<snake::game::Action> actions(
      environmentCount * static_cast<std::size_t>(stepCount),
      snake::game::Action::Straight);
  for (int step = 0; step < stepCount; ++step) {
    if ((step + 2) % 10 == 0) {
      std::fill(actions.begin() +
                    static_cast<std::ptrdiff_t>(step) * environmentCount,
                actions.begin() +
                    static_cast<std::ptrdiff_t>(step + 1) * environmentCount,
                snake::game::Action::TurnRight);
    }
  }
  return actions;
}

void BenchmarkCpu(std::size_t environmentCount, int stepCount,
                  const std::vector<snake::game::Action>& actions) {
  std::vector<std::unique_ptr<snake::game::Game>> games;
  games.reserve(environmentCount);
  for (std::size_t index = 0; index < environmentCount; ++index) {
    snake::game::GameConfig config;
    config.width = 40;
    config.height = 40;
    config.seed = index + 1;
    config.initialFood = snake::game::Position{0, 0};
    config.starvationLimit = 10000;
    games.push_back(std::make_unique<snake::game::Game>(config));
  }
  for (int step = 0; step < 2; ++step) {
    for (auto& game : games) {
      game->step(snake::game::Action::Straight);
    }
  }
  const auto startedAt = Clock::now();
  for (int step = 0; step < stepCount; ++step) {
    for (std::size_t environment = 0; environment < games.size();
         ++environment) {
      games[environment]->step(
          actions[static_cast<std::size_t>(step) * environmentCount +
                  environment]);
    }
  }
  const auto elapsed = Clock::now() - startedAt;
  std::cout << "CPU: " << std::fixed << std::setprecision(0)
            << StepsPerSecond(environmentCount *
                                  static_cast<std::size_t>(stepCount),
                              elapsed)
            << " environment steps/s\n";
}

void BenchmarkMetal(std::size_t environmentCount, int stepCount,
                    const std::vector<snake::game::Action>& actions) {
  std::vector<snake::game::GameConfig> configs(environmentCount);
  for (std::size_t index = 0; index < environmentCount; ++index) {
    configs[index].width = 40;
    configs[index].height = 40;
    configs[index].seed = index + 1;
    configs[index].initialFood = snake::game::Position{0, 0};
    configs[index].starvationLimit = 10000;
  }
  snake::training::metal::Batch games(configs);
  const std::vector<snake::game::Action> warmupActions(
      environmentCount * 2, snake::game::Action::Straight);
  games.simulateSequence(warmupActions, 2);
  const auto startedAt = Clock::now();
  games.simulateSequence(actions, static_cast<std::size_t>(stepCount));
  const auto elapsed = Clock::now() - startedAt;
  std::cout << "Metal: " << std::fixed << std::setprecision(0)
            << StepsPerSecond(environmentCount *
                                  static_cast<std::size_t>(stepCount),
                              elapsed)
            << " environment steps/s\n";
}

}  // namespace

int main() {
  constexpr std::size_t kEnvironmentCount = 512;
  constexpr int kMeasuredSteps = 128;
  const auto actions = MakeActionSequence(kEnvironmentCount, kMeasuredSteps);
  BenchmarkCpu(kEnvironmentCount, kMeasuredSteps, actions);
  BenchmarkMetal(kEnvironmentCount, kMeasuredSteps, actions);
}
