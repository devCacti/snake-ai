#include "snake/env/environment.hpp"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

snake::game::Game MakeHeadingGame(snake::game::Direction heading) {
  snake::game::GameConfig config;
  config.width = 11;
  config.height = 11;
  config.initialDirection = heading;
  config.initialSnakeLength = 3;
  config.initialFood = snake::game::Position{5, 2};
  switch (heading) {
    case snake::game::Direction::Up:
      config.initialSnake = {{5, 5}, {5, 6}, {5, 7}};
      break;
    case snake::game::Direction::Right:
      config.initialSnake = {{5, 5}, {4, 5}, {3, 5}};
      config.initialFood = snake::game::Position{8, 5};
      break;
    case snake::game::Direction::Down:
      config.initialSnake = {{5, 5}, {5, 4}, {5, 3}};
      config.initialFood = snake::game::Position{5, 8};
      break;
    case snake::game::Direction::Left:
      config.initialSnake = {{5, 5}, {6, 5}, {7, 5}};
      config.initialFood = snake::game::Position{2, 5};
      break;
  }
  return snake::game::Game(config);
}

void TestHeadingCanonicalization() {
  using snake::env::ObservationPlane;
  const auto up = snake::env::observe(MakeHeadingGame(snake::game::Direction::Up));
  const auto right =
      snake::env::observe(MakeHeadingGame(snake::game::Direction::Right));
  const auto down =
      snake::env::observe(MakeHeadingGame(snake::game::Direction::Down));
  const auto left =
      snake::env::observe(MakeHeadingGame(snake::game::Direction::Left));

  const auto cell = [](ObservationPlane plane, int x, int y) {
    const std::size_t offset =
        static_cast<std::size_t>(plane) * snake::env::kObservationCellCount +
        static_cast<std::size_t>(y) * snake::env::kObservationSide +
        static_cast<std::size_t>(x);
    return offset;
  };
  for (const auto* observation : {&up, &right, &down, &left}) {
    Require(observation->grid[cell(ObservationPlane::Head, 5, 5)] == 1,
            "The head should always occupy the observation center");
    Require(observation->grid[cell(ObservationPlane::Food, 5, 2)] == 1,
            "Food directly ahead should map to the same egocentric cell");
    Require(observation->grid[cell(ObservationPlane::Tail, 5, 7)] == 1,
            "The tail should rotate consistently with the heading");
  }
}

void TestBoundaryAndGlobalFeatures() {
  snake::game::GameConfig config;
  config.width = 20;
  config.height = 8;
  config.initialSnake = {{10, 4}, {9, 4}, {8, 4}};
  config.initialDirection = snake::game::Direction::Right;
  config.initialFood = snake::game::Position{19, 4};
  config.starvationLimit = 100;
  const snake::game::Game game(config);
  const auto observation = snake::env::observe(game);

  const auto edgeIndex =
      static_cast<std::size_t>(snake::env::ObservationPlane::BoardEdge) *
          snake::env::kObservationCellCount +
      0U;
  Require(observation.grid[edgeIndex] == 1,
          "Cells outside a smaller board should be represented as edges");
  Require(observation.features[3] == 0.0F,
          "Food outside the local crop should be identified as distant");
  Require(observation.features[8] == 0.0F,
          "A fresh episode should have no starvation progress");
  Require(observation.actionMask[1],
          "The straight action should be safe in the corridor");
}

void TestVectorEnvironmentAndTerminalRewards() {
  snake::env::EnvironmentConfig config;
  config.environmentCount = 2;
  config.width = 8;
  config.height = 8;
  config.initialSnakeLength = 3;
  config.maximumInitialSnakeLength = 3;
  config.obstacleDensityPercent = 0;
  config.seed = 123;
  snake::env::VectorEnvironment environments(config);
  Require(environments.size() == 2, "Vector environment count should be honored");

  const std::array<snake::game::Action, 2> actions{
      snake::game::Action::Straight, snake::game::Action::Straight};
  const auto first = environments.step(actions);
  Require(!first[0].done && !first[1].done,
          "Safe moves should advance both parallel games");
  std::vector<snake::env::EnvironmentStep> reusedResults(2);
  reusedResults.front().episode = snake::env::EpisodeSummary{};
  environments.step(actions, reusedResults);
  Require(!reusedResults[0].done && !reusedResults[0].episode.has_value(),
          "Reused result slots should be overwritten for each environment step");
  Require(environments.observations().size() == 2,
          "The next observation batch should retain its configured size");

  snake::env::EnvironmentConfig terminalConfig;
  terminalConfig.environmentCount = 1;
  terminalConfig.width = 8;
  terminalConfig.height = 8;
  terminalConfig.initialSnakeLength = 3;
  terminalConfig.maximumInitialSnakeLength = 3;
  terminalConfig.seed = 1;
  terminalConfig.foodReward = 0.0F;
  snake::env::VectorEnvironment terminalEnvironment(terminalConfig);
  constexpr std::array<snake::game::Action, 3> orderedActions{
      snake::game::Action::TurnLeft,
      snake::game::Action::Straight,
      snake::game::Action::TurnRight,
  };
  std::array<snake::game::Action, 1> action{snake::game::Action::Straight};
  bool finished = false;
  for (int step = 0; step < 1000 && !finished; ++step) {
    const auto& mask = terminalEnvironment.observations().front().actionMask;
    for (std::size_t index = 0; index < mask.size(); ++index) {
      if (mask[index]) {
        action.front() = orderedActions[index];
        break;
      }
    }
    const auto result = terminalEnvironment.step(action);
    finished = result.front().done;
    if (finished) {
      Require(result.front().episode.has_value(),
              "Terminal steps should return an episode summary");
      Require(result.front().reward <= terminalConfig.lossReward,
              "A collision should receive the configured terminal penalty");
      Require(result.front().episode->fillShare > 0.0F,
              "Episode fill share should be computed from the initial free region");
      Require(result.front().episode->terminalReward ==
                  terminalConfig.lossReward,
              "Episode summaries should retain the terminal reward component");
      Require(result.front().episode->totalReward ==
                  result.front().episode->foodReward +
                      result.front().episode->terminalReward,
              "Episode reward components should sum to the total reward");
    }
  }
  Require(finished, "The deterministic test policy should eventually terminate");
}

}  // namespace

int main() {
  try {
    TestHeadingCanonicalization();
    TestBoundaryAndGlobalFeatures();
    TestVectorEnvironmentAndTerminalRewards();
  } catch (const std::exception& error) {
    std::cerr << "Environment test failed: " << error.what() << '\n';
    return 1;
  }

  std::cout << "All environment tests passed\n";
  return 0;
}
