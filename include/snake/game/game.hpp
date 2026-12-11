#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace snake::game {

struct Position {
  int x = 0;
  int y = 0;

  friend bool operator==(const Position&, const Position&) = default;
};

enum class Direction : std::uint8_t {
  // Keep clockwise order; relative turns use this ordering.
  Up,
  Right,
  Down,
  Left,
};

// These relative actions are shared by human input and AI policies.
enum class Action : std::uint8_t {
  TurnLeft,
  Straight,
  TurnRight,
};

// Convert a requested compass direction to a relative action. Reversals have no
// corresponding action and return nullopt.
std::optional<Action> actionForDirection(Direction heading, Direction requested) noexcept;

enum class Status : std::uint8_t {
  Running,
  Won,
  Lost,
};

enum class Event : std::uint8_t {
  None,
  Moved,
  AteFood,
  HitWall,
  HitObstacle,
  HitSnake,
  Starved,
  Won,
  AlreadyFinished,
};

enum class CellType : std::uint8_t {
  Empty,
  Wall,
  Obstacle,
  Snake,
  Food,
};

struct GameConfig {
  int width = 10;
  int height = 10;
  int initialSnakeLength = 3;
  Direction initialDirection = Direction::Right;
  std::vector<Position> obstacles;
  // Optional head-first layout; empty selects the centered default snake.
  std::vector<Position> initialSnake;
  std::optional<Position> initialFood;
  std::uint64_t seed = 1;
  // Zero disables starvation termination.
  int starvationLimit = 0;
};

struct GameState {
  // Ordered from head to tail, suitable for observations and rendering.
  std::deque<Position> snake;
  Direction direction = Direction::Right;
  std::optional<Position> food;
  Status status = Status::Running;
  Event endReason = Event::None;
  int score = 0;
  int steps = 0;
  int stepsSinceFood = 0;
};

struct StepResult {
  Event event = Event::None;
  bool ateFood = false;
  bool done = false;
};

class Game {
 public:
  explicit Game(GameConfig config = {});

  // Apply one relative action and report the resulting event.
  StepResult step(Action action);

  // Action order is left, straight, right; all false means none avoids
  // immediate collision.
  std::array<bool, 3> safeActions() const;

  const GameConfig& config() const noexcept;
  const GameState& state() const noexcept;
  CellType cellAt(Position position) const noexcept;
  std::size_t reachableFreeCellCount() const noexcept;

 private:
  bool isInside(Position position) const noexcept;
  std::size_t indexOf(Position position) const noexcept;
  Position nextHead(Direction direction) const noexcept;
  bool wouldCollide(Position position, bool growing) const noexcept;
  void collectReachableFreeCells();
  void addFreeCell(Position position);
  void removeFreeCell(Position position);
  bool spawnFood();
  std::uint64_t nextRandom();
  std::size_t randomIndex(std::size_t upperBound);

  GameConfig config_;
  GameState state_;
  std::vector<std::uint8_t> obstacleCells_;
  std::vector<std::uint8_t> snakeCells_;
  std::vector<std::size_t> freeCells_;
  std::vector<std::size_t> freeCellIndices_;
  std::vector<std::uint32_t> visitedCells_;
  std::vector<std::size_t> floodFillQueue_;
  std::vector<std::size_t> reachableFreeCells_;
  std::uint32_t visitGeneration_ = 0;
  std::uint64_t randomState_ = 0;
};

}  // namespace snake::game
