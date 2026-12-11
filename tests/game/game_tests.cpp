#include "snake/game/game.hpp"
#include "snake/game/map_generator.hpp"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

using snake::game::Action;
using snake::game::Direction;
using snake::game::Event;
using snake::game::Game;
using snake::game::GameConfig;
using snake::game::Position;
using snake::game::Status;

// Keep failures explicit and stop at the first violated game contract.
void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestAbsoluteDirectionMapping() {
  using snake::game::actionForDirection;

  constexpr std::array<Direction, 4> directions{
      Direction::Up,
      Direction::Right,
      Direction::Down,
      Direction::Left,
  };
  for (std::size_t index = 0; index < directions.size(); ++index) {
    const Direction heading = directions[index];
    Require(actionForDirection(heading, heading) == Action::Straight,
            "Requesting the current heading should go straight");
    Require(actionForDirection(heading, directions[(index + 3) % 4]) ==
                Action::TurnLeft,
            "Requesting the left-hand direction should turn left");
    Require(actionForDirection(heading, directions[(index + 1) % 4]) ==
                Action::TurnRight,
            "Requesting the right-hand direction should turn right");
    Require(!actionForDirection(heading, directions[(index + 2) % 4]).has_value(),
            "A direct reversal should be rejected");
  }
}

// A compact, unobstructed board makes movement and growth expectations easy to
// calculate without coupling these tests to random map generation.
GameConfig StraightCorridor() {
  GameConfig config;
  config.width = 8;
  config.height = 6;
  config.initialSnake = {{3, 2}, {2, 2}, {1, 2}};
  config.initialDirection = Direction::Right;
  config.initialFood = Position{7, 5};
  return config;
}

void TestStraightMove() {
  // A non-food move advances both ends of the body and leaves score unchanged.
  Game game(StraightCorridor());
  const auto result = game.step(Action::Straight);

  Require(result.event == Event::Moved && !result.done, "Straight move should continue");
  Require(game.state().snake.front() == Position{4, 2}, "Head should move one cell");
  Require(game.state().snake.back() == Position{2, 2}, "Tail should move one cell");
  Require(game.state().score == 0, "A normal move should not change score");
  Require(game.cellAt({4, 2}) == snake::game::CellType::Snake,
          "Grid query should expose the snake cell");
}

void TestFoodGrowthAndEvent() {
  // Eating must be observable, grow the body, reset starvation, and respawn food.
  GameConfig config = StraightCorridor();
  config.initialFood = Position{4, 2};
  Game game(config);
  const auto result = game.step(Action::Straight);

  Require(result.event == Event::AteFood && result.ateFood,
          "Eating should be reported to the caller");
  Require(game.state().snake.size() == 4, "Eating should grow the snake");
  Require(game.state().score == 1, "Eating should increment the score");
  Require(game.state().stepsSinceFood == 0, "Eating should reset starvation steps");
  Require(game.state().food.has_value(), "Food should respawn after being eaten");
  Require(game.cellAt(*game.state().food) == snake::game::CellType::Food,
          "Grid query should expose the food cell");
}

void TestWallAndObstacleCollisions() {
  // Board edges and configured obstacles are distinct terminal events.
  GameConfig wallConfig;
  wallConfig.width = 7;
  wallConfig.height = 6;
  wallConfig.initialSnake = {{6, 3}, {5, 3}, {4, 3}};
  wallConfig.initialDirection = Direction::Right;
  wallConfig.initialFood = Position{0, 0};
  Game wallGame(wallConfig);
  const auto wallResult = wallGame.step(Action::Straight);
  Require(wallResult.event == Event::HitWall && wallGame.state().status == Status::Lost,
          "Crossing the board edge should lose the game");

  GameConfig obstacleConfig = StraightCorridor();
  obstacleConfig.obstacles = {{4, 2}};
  obstacleConfig.initialFood = Position{7, 5};
  Game obstacleGame(obstacleConfig);
  const auto obstacleResult = obstacleGame.step(Action::Straight);
  Require(obstacleResult.event == Event::HitObstacle,
          "Hitting an obstacle should be reported");
}

void TestSelfCollisionAndVacatingTail() {
  // Entering an occupied body cell is fatal, except when that cell is the tail
  // which vacates on the same non-growing move.
  GameConfig collisionConfig;
  collisionConfig.width = 8;
  collisionConfig.height = 7;
  collisionConfig.initialSnake = {{3, 3}, {2, 3}, {2, 2}, {3, 2}, {4, 2}};
  collisionConfig.initialDirection = Direction::Right;
  collisionConfig.initialFood = Position{7, 6};
  Game collisionGame(collisionConfig);
  Require(!collisionGame.safeActions()[0], "Unsafe turn should be masked");
  const auto collisionResult = collisionGame.step(Action::TurnLeft);
  Require(collisionResult.event == Event::HitSnake,
          "Turning into the body should lose the game");

  GameConfig tailConfig;
  tailConfig.width = 8;
  tailConfig.height = 7;
  tailConfig.initialSnake = {{3, 3}, {2, 3}, {2, 2}, {3, 2}};
  tailConfig.initialDirection = Direction::Right;
  tailConfig.initialFood = Position{7, 6};
  Game tailGame(tailConfig);
  Require(tailGame.safeActions()[0], "Moving into a vacating tail should be safe");
  const auto tailResult = tailGame.step(Action::TurnLeft);
  Require(tailResult.event == Event::Moved && tailGame.state().status == Status::Running,
          "Moving into the vacating tail should not cause self-collision");
}

void TestStarvationAndDeterministicFood() {
  // Seeded games must stay reproducible, while an enabled starvation limit
  // should terminate a run once the counter reaches its configured bound.
  GameConfig randomConfig = StraightCorridor();
  randomConfig.initialFood.reset();
  randomConfig.seed = 1234;
  Game first(randomConfig);
  Game second(randomConfig);

  Require(first.state().food == second.state().food,
          "The same seed should produce the same initial food");
  const auto firstResult = first.step(Action::Straight);
  const auto secondResult = second.step(Action::Straight);
  Require(firstResult.event == secondResult.event &&
              first.state().food == second.state().food,
          "The same seed and actions should produce the same game state");

  GameConfig starvationConfig = StraightCorridor();
  starvationConfig.starvationLimit = 1;
  Game starvingGame(starvationConfig);
  const auto starvationResult = starvingGame.step(Action::Straight);
  Require(starvationResult.event == Event::Starved && starvationResult.done,
          "The configured starvation limit should end the game");
}

void TestLastFoodWinsAndTrapsLose() {
  GameConfig config;
  config.width = 4;
  config.height = 1;
  config.initialSnake = {{2, 0}, {1, 0}, {0, 0}};
  config.initialDirection = Direction::Right;
  config.initialFood = Position{3, 0};
  Game game(config);

  const auto finalFood = game.step(Action::Straight);
  Require(finalFood.event == Event::Won && finalFood.ateFood &&
              finalFood.done && game.state().status == Status::Won,
          "Eating the last empty cell should win");

  GameConfig trappedConfig;
  trappedConfig.width = 5;
  trappedConfig.height = 5;
  trappedConfig.initialSnake = {{2, 1}, {1, 1}, {1, 2}};
  trappedConfig.initialDirection = Direction::Right;
  trappedConfig.initialFood = Position{2, 2};
  trappedConfig.obstacles = {{3, 0}, {4, 1}, {3, 2}};
  Game trappedGame(trappedConfig);

  const auto trapped = trappedGame.step(Action::Straight);
  Require(trapped.event == Event::Trapped && !trapped.ateFood && trapped.done &&
              trappedGame.state().status == Status::Lost,
          "Getting trapped without eating the final food must lose");

  GameConfig noFoodConfig;
  noFoodConfig.width = 4;
  noFoodConfig.height = 1;
  noFoodConfig.initialSnake = {{3, 0}, {2, 0}, {1, 0}, {0, 0}};
  noFoodConfig.initialDirection = Direction::Right;
  bool rejected = false;
  try {
    Game noFoodGame(noFoodConfig);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected,
          "A game with no initial food space must not start as a win");
}

void TestRandomMapGeneration() {
  // Generated maps must be seed-stable, respect their requested upper density,
  // preserve the spawn clearance, avoid dead ends, and remain playable.
  const auto obstacles =
      snake::game::generateRandomObstacles(10, 10, 15, 9876);
  const auto repeated =
      snake::game::generateRandomObstacles(10, 10, 15, 9876);
  Require(obstacles == repeated, "Map generation should be reproducible by seed");
  Require(!obstacles.empty() && obstacles.size() <= 15,
          "Map should respect the requested obstacle density");

  std::array<bool, 100> blocked{};
  for (const Position obstacle : obstacles) {
    blocked[static_cast<std::size_t>(obstacle.y * 10 + obstacle.x)] = true;
    Require(std::abs(obstacle.x - 5) + std::abs(obstacle.y - 5) > 3,
            "Map should keep the snake spawn area clear");
  }

  for (int y = 0; y < 10; ++y) {
    for (int x = 0; x < 10; ++x) {
      if (blocked[static_cast<std::size_t>(y * 10 + x)]) {
        continue;
      }
      int openNeighbors = 0;
      constexpr int dx[4]{0, 1, 0, -1};
      constexpr int dy[4]{-1, 0, 1, 0};
      for (int i = 0; i < 4; ++i) {
        const int nx = x + dx[i];
        const int ny = y + dy[i];
        if (nx >= 0 && ny >= 0 && nx < 10 && ny < 10 &&
            !blocked[static_cast<std::size_t>(ny * 10 + nx)]) {
          ++openNeighbors;
        }
      }
      Require(openNeighbors >= 2, "Map should not create dead-end cells");
    }
  }

  GameConfig config;
  config.obstacles = obstacles;
  Game game(config);
  Require(game.state().status == Status::Running,
          "Generated map should be playable from the default spawn");
}

}  // namespace

int main() {
  try {
    // Run focused contract checks in a stable order for easy failure diagnosis.
    TestAbsoluteDirectionMapping();
    TestStraightMove();
    TestFoodGrowthAndEvent();
    TestWallAndObstacleCollisions();
    TestSelfCollisionAndVacatingTail();
    TestStarvationAndDeterministicFood();
    TestLastFoodWinsAndTrapsLose();
    TestRandomMapGeneration();
  } catch (const std::exception& error) {
    std::cerr << "Game test failed: " << error.what() << '\n';
    return 1;
  }

  std::cout << "All game tests passed\n";
  return 0;
}
