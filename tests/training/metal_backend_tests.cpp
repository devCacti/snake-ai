#include "metal_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "snake/env/environment.hpp"

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestMetalVectorAdd() {
  constexpr std::size_t count = 4099;
  std::vector<float> left(count);
  std::vector<float> right(count);
  for (std::size_t index = 0; index < count; ++index) {
    left[index] = static_cast<float>(index) * 0.25F;
    right[index] = static_cast<float>(count - index) * 0.125F;
  }

  const std::vector<float> result =
      snake::training::metal::addForValidation(left, right);
  Require(result.size() == count, "Metal returned an unexpected result size");
  for (std::size_t index = 0; index < count; ++index) {
    Require(std::abs(result[index] - (left[index] + right[index])) < 1.0e-5F,
            "Metal vector addition did not match the CPU result");
  }
}

void TestInputValidation() {
  const std::vector<float> left{1.0F, 2.0F};
  const std::vector<float> right{1.0F};
  bool rejected = false;
  try {
    static_cast<void>(
        snake::training::metal::addForValidation(left, right));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "Mismatched Metal input sizes must be rejected");
}

void RequireSameState(const snake::game::GameState& cpu,
                      const snake::game::GameState& metal) {
  Require(cpu.snake == metal.snake, "Metal snake body diverged from CPU");
  Require(cpu.direction == metal.direction,
          "Metal direction diverged from CPU");
  Require(cpu.food == metal.food, "Metal food position diverged from CPU");
  Require(cpu.status == metal.status, "Metal status diverged from CPU");
  Require(cpu.endReason == metal.endReason,
          "Metal terminal reason diverged from CPU");
  Require(cpu.score == metal.score, "Metal score diverged from CPU");
  Require(cpu.steps == metal.steps, "Metal step count diverged from CPU");
  Require(cpu.stepsSinceFood == metal.stepsSinceFood,
          "Metal starvation counter diverged from CPU");
}

void RequireSameStep(const snake::game::StepResult& cpu,
                     const snake::game::StepResult& metal) {
  Require(cpu.event == metal.event, "Metal step event diverged from CPU");
  Require(cpu.ateFood == metal.ateFood,
          "Metal food result diverged from CPU");
  Require(cpu.done == metal.done, "Metal terminal flag diverged from CPU");
}

void TestMetalGameParity(const snake::game::GameConfig& config,
                         const std::vector<snake::game::Action>& actions) {
  snake::game::Game cpu(config);
  snake::training::metal::Game metal(config);
  RequireSameState(cpu.state(), metal.state());
  for (const snake::game::Action action : actions) {
    Require(cpu.safeActions() == metal.safeActions(),
            "Metal safe-action mask diverged from CPU");
    RequireSameStep(cpu.step(action), metal.step(action));
    RequireSameState(cpu.state(), metal.state());
  }
}

void TestMetalGameParity() {
  snake::game::GameConfig foodConfig;
  foodConfig.width = 8;
  foodConfig.height = 8;
  foodConfig.initialFood = snake::game::Position{5, 4};
  foodConfig.seed = 12345;
  foodConfig.starvationLimit = 200;
  TestMetalGameParity(
      foodConfig,
      {snake::game::Action::Straight, snake::game::Action::TurnRight,
       snake::game::Action::Straight, snake::game::Action::TurnLeft,
       snake::game::Action::Straight, snake::game::Action::TurnLeft,
       snake::game::Action::Straight, snake::game::Action::Straight,
       snake::game::Action::TurnRight, snake::game::Action::Straight});

  snake::game::GameConfig randomFoodConfig;
  randomFoodConfig.width = 8;
  randomFoodConfig.height = 8;
  randomFoodConfig.seed = 7781;
  randomFoodConfig.starvationLimit = 5;
  randomFoodConfig.obstacles = {
      {1, 1}, {6, 6}, {1, 6},
  };
  TestMetalGameParity(
      randomFoodConfig,
      {snake::game::Action::Straight, snake::game::Action::Straight,
       snake::game::Action::Straight, snake::game::Action::Straight,
       snake::game::Action::Straight, snake::game::Action::Straight});

  snake::game::GameConfig obstacleConfig;
  obstacleConfig.width = 8;
  obstacleConfig.height = 8;
  obstacleConfig.initialFood = snake::game::Position{6, 6};
  obstacleConfig.obstacles = {{5, 4}};
  TestMetalGameParity(obstacleConfig, {snake::game::Action::Straight});
}

void TestMetalBatchParity() {
  std::vector<snake::game::GameConfig> configs(3);
  configs[0].width = 8;
  configs[0].height = 8;
  configs[0].initialFood = snake::game::Position{5, 4};
  configs[0].seed = 12345;
  configs[1].width = 10;
  configs[1].height = 8;
  configs[1].seed = 7781;
  configs[1].starvationLimit = 12;
  configs[1].obstacles = {{1, 1}, {8, 6}};
  configs[2].width = 9;
  configs[2].height = 9;
  configs[2].initialDirection = snake::game::Direction::Down;
  configs[2].initialFood = snake::game::Position{4, 5};

  std::vector<std::unique_ptr<snake::game::Game>> cpuGames;
  cpuGames.reserve(configs.size());
  for (const auto& config : configs) {
    cpuGames.push_back(std::make_unique<snake::game::Game>(config));
  }
  snake::training::metal::Batch metalGames(configs);
  Require(metalGames.size() == cpuGames.size(),
          "Metal batch returned an unexpected environment count");

  constexpr std::array<snake::game::Action, 3> actions{
      snake::game::Action::Straight, snake::game::Action::TurnRight,
      snake::game::Action::Straight};
  for (std::size_t time = 0; time < 12; ++time) {
    const auto metalStates = metalGames.states();
    const auto metalMasks = metalGames.safeActions();
    const auto metalObservations = metalGames.observations();
    std::vector<snake::game::Action> selected(cpuGames.size());
    std::vector<snake::game::StepResult> cpuResults(cpuGames.size());
    for (std::size_t index = 0; index < cpuGames.size(); ++index) {
      RequireSameState(cpuGames[index]->state(), metalStates[index]);
      Require(cpuGames[index]->safeActions() == metalMasks[index],
              "Batched Metal safe-action mask diverged from CPU");
      const auto cpuObservation = snake::env::observe(*cpuGames[index]);
      const std::size_t gridOffset =
          index * snake::env::kObservationChannels *
          snake::env::kObservationCellCount;
      const std::size_t featureOffset =
          index * snake::env::kObservationFeatureCount;
      Require(std::equal(cpuObservation.grid.begin(), cpuObservation.grid.end(),
                         metalObservations.grids.begin() +
                             static_cast<std::ptrdiff_t>(gridOffset)),
              "Batched Metal observation grid diverged from CPU");
      for (std::size_t feature = 0;
           feature < snake::env::kObservationFeatureCount; ++feature) {
        Require(std::abs(cpuObservation.features[feature] -
                         metalObservations.features[featureOffset + feature]) <
                    1.0e-6F,
                "Batched Metal observation features diverged from CPU");
      }
      selected[index] = actions[(time + index) % actions.size()];
      cpuResults[index] = cpuGames[index]->step(selected[index]);
    }

    const auto metalResults = metalGames.step(selected);
    const auto updatedStates = metalGames.states();
    for (std::size_t index = 0; index < cpuGames.size(); ++index) {
      RequireSameState(cpuGames[index]->state(), updatedStates[index]);
      RequireSameStep(cpuResults[index], metalResults[index]);
    }
  }

  snake::game::GameConfig resetConfig;
  resetConfig.width = 8;
  resetConfig.height = 9;
  resetConfig.initialDirection = snake::game::Direction::Left;
  resetConfig.seed = 987654;
  resetConfig.obstacles = {{1, 1}, {6, 7}};
  metalGames.reset(1, resetConfig);
  cpuGames[1] = std::make_unique<snake::game::Game>(resetConfig);
  const auto resetStates = metalGames.states();
  RequireSameState(cpuGames[1]->state(), resetStates[1]);
  Require(cpuGames[1]->safeActions() == metalGames.safeActions()[1],
          "Reset Metal safe-action mask diverged from CPU");
  const auto resetObservations = metalGames.observations();
  const auto cpuResetObservation = snake::env::observe(*cpuGames[1]);
  const std::size_t resetGridOffset =
      snake::env::kObservationChannels * snake::env::kObservationCellCount;
  const std::size_t resetFeatureOffset =
      snake::env::kObservationFeatureCount;
  Require(std::equal(
              cpuResetObservation.grid.begin(), cpuResetObservation.grid.end(),
              resetObservations.grids.begin() +
                  static_cast<std::ptrdiff_t>(resetGridOffset)),
          "Reset Metal observation grid diverged from CPU");
  for (std::size_t feature = 0;
       feature < snake::env::kObservationFeatureCount; ++feature) {
    Require(std::abs(cpuResetObservation.features[feature] -
                     resetObservations.features[resetFeatureOffset + feature]) <
                1.0e-6F,
            "Reset Metal observation features diverged from CPU");
  }

  bool rejected = false;
  try {
    static_cast<void>(metalGames.step(
        std::span<const snake::game::Action>(actions.data(), 1)));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "Metal batch must reject an incomplete action vector");
}

void TestMetalSequenceParity() {
  std::vector<snake::game::GameConfig> configs(2);
  configs[0].width = 12;
  configs[0].height = 10;
  configs[0].seed = 7821;
  configs[1].width = 10;
  configs[1].height = 12;
  configs[1].seed = 12973;
  configs[1].starvationLimit = 7;
  snake::training::metal::Batch metalGames(configs);
  std::vector<snake::game::Game> cpuGames;
  cpuGames.reserve(configs.size());
  for (const auto& config : configs) {
    cpuGames.emplace_back(config);
  }

  constexpr std::size_t stepCount = 8;
  constexpr std::array<snake::game::Action, 3> choices{
      snake::game::Action::TurnLeft, snake::game::Action::Straight,
      snake::game::Action::TurnRight};
  std::vector<snake::game::Action> actions(stepCount * configs.size());
  std::vector<snake::game::StepResult> cpuResults(actions.size());
  for (std::size_t time = 0; time < stepCount; ++time) {
    for (std::size_t environment = 0; environment < configs.size();
         ++environment) {
      const std::size_t index = time * configs.size() + environment;
      actions[index] = choices[(time + environment) % choices.size()];
      cpuResults[index] = cpuGames[environment].step(actions[index]);
    }
  }

  const auto metalResults = metalGames.stepSequence(actions, stepCount);
  Require(metalResults.size() == cpuResults.size(),
          "Metal sequence returned an unexpected result count");
  for (std::size_t index = 0; index < cpuResults.size(); ++index) {
    RequireSameStep(cpuResults[index], metalResults[index]);
  }
  const auto metalStates = metalGames.states();
  for (std::size_t environment = 0; environment < configs.size();
       ++environment) {
    RequireSameState(cpuGames[environment].state(), metalStates[environment]);
  }
}

}  // namespace

int main() {
  try {
    Require(snake::training::metal::available(),
            "An Apple Metal device should be available on this test machine");
    TestMetalVectorAdd();
    TestInputValidation();
    TestMetalGameParity();
    TestMetalBatchParity();
    TestMetalSequenceParity();
  } catch (const std::exception& error) {
    std::cerr << "Metal backend test failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "All Metal backend tests passed\n";
  return 0;
}
