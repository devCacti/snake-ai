#include "snake/game/game.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace snake::game {
namespace {

// A cell not present in the free-cell lookup uses this sentinel value.
constexpr std::size_t kNotFree = std::numeric_limits<std::size_t>::max();

// SplitMix64 advances by this fixed increment before mixing each random value.
constexpr std::uint64_t kRandomIncrement = 0x9e3779b97f4a7c15ULL;

// Convert a cardinal heading to the one-cell offset used to move the head.
Position DirectionVector(Direction direction) {
  switch (direction) {
    case Direction::Up:
      return {0, -1};
    case Direction::Right:
      return {1, 0};
    case Direction::Down:
      return {0, 1};
    case Direction::Left:
      return {-1, 0};
  }
  throw std::invalid_argument("Invalid snake direction");
}

// The enum values are clockwise, so adding one turns right and adding three
// (modulo four) turns left.
Direction Turn(Direction direction, Action action) {
  switch (action) {
    case Action::TurnLeft:
      return static_cast<Direction>((static_cast<unsigned int>(direction) + 3U) % 4U);
    case Action::Straight:
      return direction;
    case Action::TurnRight:
      return static_cast<Direction>((static_cast<unsigned int>(direction) + 1U) % 4U);
  }
  throw std::invalid_argument("Invalid snake action");
}

// Used to validate custom snake layouts, which must be connected cell by cell.
int ManhattanDistance(Position a, Position b) {
  const int dx = a.x - b.x;
  const int dy = a.y - b.y;
  return (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
}

}  // namespace

std::optional<Action> actionForDirection(Direction heading,
                                         Direction requested) noexcept {
  const unsigned int current = static_cast<unsigned int>(heading);
  const unsigned int target = static_cast<unsigned int>(requested);
  if (current > static_cast<unsigned int>(Direction::Left) ||
      target > static_cast<unsigned int>(Direction::Left)) {
    return std::nullopt;
  }
  if (heading == requested) {
    return Action::Straight;
  }
  // Direction order is clockwise: the next ordinal is right; the previous is left.
  if (target == (current + 1U) % 4U) {
    return Action::TurnRight;
  }
  if (target == (current + 3U) % 4U) {
    return Action::TurnLeft;
  }
  return std::nullopt;
}

Game::Game(GameConfig config)
    : config_(std::move(config)), randomState_(config_.seed) {
  // Validate scalar settings before allocating board-sized storage.
  if (config_.width <= 0 || config_.height <= 0) {
    throw std::invalid_argument("Board dimensions must be positive");
  }
  if (config_.initialSnakeLength <= 0) {
    throw std::invalid_argument("Initial snake length must be positive");
  }
  if (config_.starvationLimit < 0) {
    throw std::invalid_argument("Starvation limit cannot be negative");
  }

  const auto width = static_cast<std::size_t>(config_.width);
  const auto height = static_cast<std::size_t>(config_.height);
  if (width > std::numeric_limits<std::size_t>::max() / height) {
    throw std::invalid_argument("Board dimensions are too large");
  }
  const std::size_t cellCount = width * height;

  // Pre-size every board mask and flood-fill workspace once. step() can then
  // update occupancy without repeatedly allocating these buffers.
  obstacleCells_.assign(cellCount, 0);
  snakeCells_.assign(cellCount, 0);
  freeCellIndices_.assign(cellCount, kNotFree);
  visitedCells_.assign(cellCount, 0);
  floodFillQueue_.reserve(cellCount);
  reachableFreeCells_.reserve(cellCount);

  // Store obstacles in a flat mask so later collision checks are O(1).
  for (const Position obstacle : config_.obstacles) {
    if (!isInside(obstacle)) {
      throw std::invalid_argument("Obstacle is outside the board");
    }
    const std::size_t index = indexOf(obstacle);
    if (obstacleCells_[index] != 0) {
      throw std::invalid_argument("Obstacle positions must be unique");
    }
    obstacleCells_[index] = 1;
  }

  DirectionVector(config_.initialDirection);
  state_.direction = config_.initialDirection;

  // If no custom body is supplied, place it in the center, extending opposite
  // its heading so the initial direction agrees with the head-to-neck vector.
  std::vector<Position> initialSnake = config_.initialSnake;
  if (initialSnake.empty()) {
    const Position direction = DirectionVector(config_.initialDirection);
    const Position head{config_.width / 2, config_.height / 2};
    initialSnake.reserve(static_cast<std::size_t>(config_.initialSnakeLength));
    for (int segment = 0; segment < config_.initialSnakeLength; ++segment) {
      initialSnake.push_back(
          {head.x - direction.x * segment, head.y - direction.y * segment});
    }
  }

  if (initialSnake.empty()) {
    throw std::invalid_argument("The initial snake cannot be empty");
  }
  // Reject malformed bodies up front rather than allowing invalid simulation
  // state to leak into observations or training data.
  for (std::size_t index = 0; index < initialSnake.size(); ++index) {
    const Position segment = initialSnake[index];
    if (!isInside(segment)) {
      throw std::invalid_argument("Snake segment is outside the board");
    }

    const std::size_t cellIndex = indexOf(segment);
    if (obstacleCells_[cellIndex] != 0 || snakeCells_[cellIndex] != 0) {
      throw std::invalid_argument("Initial snake overlaps an obstacle or itself");
    }
    snakeCells_[cellIndex] = 1;

    if (index > 0 && ManhattanDistance(initialSnake[index - 1], segment) != 1) {
      throw std::invalid_argument("Initial snake segments must be adjacent");
    }
  }

  if (initialSnake.size() > 1) {
    const Position head = initialSnake.front();
    const Position neck = initialSnake[1];
    const Position direction = DirectionVector(config_.initialDirection);
    if (head.x - neck.x != direction.x || head.y - neck.y != direction.y) {
      throw std::invalid_argument("Initial snake direction does not match its head and neck");
    }
  }
  state_.snake.assign(initialSnake.begin(), initialSnake.end());

  // The free-cell vector includes the food cell. Its reverse index allows
  // swap-and-pop removal when the snake enters a cell.
  freeCells_.reserve(cellCount);
  for (int y = 0; y < config_.height; ++y) {
    for (int x = 0; x < config_.width; ++x) {
      const Position position{x, y};
      const std::size_t index = indexOf(position);
      if (obstacleCells_[index] == 0 && snakeCells_[index] == 0) {
        addFreeCell(position);
      }
    }
  }

  if (config_.initialFood.has_value()) {
    if (!isInside(*config_.initialFood) ||
        freeCellIndices_[indexOf(*config_.initialFood)] == kNotFree) {
      throw std::invalid_argument("Initial food must be on an unoccupied cell");
    }
    state_.food = config_.initialFood;
    collectReachableFreeCells();
    if (visitedCells_[indexOf(*state_.food)] != visitGeneration_) {
      throw std::invalid_argument("Initial food must be reachable from the snake");
    }
  } else {
    // Generate initial food only in the currently reachable area. A board
    // without an initial food location is invalid, not a completed game.
    collectReachableFreeCells();
    if (!spawnFood()) {
      throw std::invalid_argument(
          "The initial snake must have a reachable empty cell for food");
    }
  }
}

StepResult Game::step(Action action) {
  if (state_.status != Status::Running) {
    return {Event::AlreadyFinished, false, true};
  }

  // Apply the chosen turn before testing the next cell, and count even a fatal
  // action as a step so episode data reflects the attempted transition.
  const Direction nextDirection = Turn(state_.direction, action);
  const Position destination = nextHead(nextDirection);
  const bool ateFood = state_.food.has_value() && destination == *state_.food;
  state_.direction = nextDirection;
  ++state_.steps;

  // Collision branches share the same terminal-state bookkeeping.
  const auto endAsLoss = [this, ateFood](Event event) {
    if (!ateFood) {
      ++state_.stepsSinceFood;
    }
    state_.status = Status::Lost;
    state_.endReason = event;
    return StepResult{event, false, true};
  };

  if (!isInside(destination)) {
    return endAsLoss(Event::HitWall);
  }
  if (obstacleCells_[indexOf(destination)] != 0) {
    return endAsLoss(Event::HitObstacle);
  }

  const Position tail = state_.snake.back();
  // Entering the tail is safe only when it moves away on this same step.
  const bool movingIntoVacatingTail = !ateFood && destination == tail;
  if (snakeCells_[indexOf(destination)] != 0 && !movingIntoVacatingTail) {
    return endAsLoss(Event::HitSnake);
  }

  if (ateFood) {
    // Growing keeps the old tail in place, removes the eaten cell from the
    // free pool, and then chooses the next food from reachable empty cells.
    removeFreeCell(destination);
    state_.snake.push_front(destination);
    snakeCells_[indexOf(destination)] = 1;
    ++state_.score;
    state_.stepsSinceFood = 0;
    state_.food.reset();

    collectReachableFreeCells();
    if (freeCells_.empty()) {
      state_.status = Status::Won;
      state_.endReason = Event::Won;
      return {Event::Won, true, true};
    }
    if (reachableFreeCells_.empty()) {
      state_.status = Status::Lost;
      state_.endReason = Event::Trapped;
      return {Event::Trapped, true, true};
    }
    if (!spawnFood()) {
      throw std::logic_error(
          "Reachable free cells disappeared before food placement");
    }
    return {Event::AteFood, true, false};
  }

  ++state_.stepsSinceFood;
  // A normal move vacates the tail; the special tail-entry case keeps cell
  // occupancy unchanged while the deque rotates.
  if (!movingIntoVacatingTail) {
    removeFreeCell(destination);
    addFreeCell(tail);
    snakeCells_[indexOf(tail)] = 0;
  }
  state_.snake.pop_back();
  state_.snake.push_front(destination);
  snakeCells_[indexOf(destination)] = 1;

  // Recompute reachability after movement to detect traps and update the
  // AI observation without allocating a new flood-fill workspace.
  collectReachableFreeCells();
  if (reachableFreeCells_.empty()) {
    state_.status = Status::Lost;
    state_.endReason = Event::Trapped;
    return {Event::Trapped, false, true};
  }

  if (config_.starvationLimit > 0 &&
      state_.stepsSinceFood >= config_.starvationLimit) {
    state_.status = Status::Lost;
    state_.endReason = Event::Starved;
    return {Event::Starved, false, true};
  }
  return {Event::Moved, false, false};
}

std::array<bool, 3> Game::safeActions() const {
  // Keep this ordering aligned with Action's public values and the AI mask.
  constexpr std::array<Action, 3> actions{
      Action::TurnLeft,
      Action::Straight,
      Action::TurnRight,
  };
  std::array<bool, 3> safe{};
  if (state_.status != Status::Running) {
    return safe;
  }

  for (std::size_t index = 0; index < actions.size(); ++index) {
    const Direction direction = Turn(state_.direction, actions[index]);
    const Position destination = nextHead(direction);
    const bool growing = state_.food.has_value() && destination == *state_.food;
    safe[index] = !wouldCollide(destination, growing);
  }
  return safe;
}

const GameConfig& Game::config() const noexcept {
  return config_;
}

const GameState& Game::state() const noexcept {
  return state_;
}

CellType Game::cellAt(Position position) const noexcept {
  // Check static blockers before dynamic contents; out-of-board coordinates
  // are represented as walls for straightforward grid observations.
  if (!isInside(position)) {
    return CellType::Wall;
  }
  const std::size_t index = indexOf(position);
  if (obstacleCells_[index] != 0) {
    return CellType::Obstacle;
  }
  if (snakeCells_[index] != 0) {
    return CellType::Snake;
  }
  if (state_.food.has_value() && position == *state_.food) {
    return CellType::Food;
  }
  return CellType::Empty;
}

std::size_t Game::reachableFreeCellCount() const noexcept {
  return reachableFreeCells_.size();
}

bool Game::isInside(Position position) const noexcept {
  return position.x >= 0 && position.y >= 0 && position.x < config_.width &&
         position.y < config_.height;
}

std::size_t Game::indexOf(Position position) const noexcept {
  return static_cast<std::size_t>(position.y) *
             static_cast<std::size_t>(config_.width) +
         static_cast<std::size_t>(position.x);
}

Position Game::nextHead(Direction direction) const noexcept {
  const Position movement = DirectionVector(direction);
  const Position head = state_.snake.front();
  return {head.x + movement.x, head.y + movement.y};
}

bool Game::wouldCollide(Position position, bool growing) const noexcept {
  if (!isInside(position)) {
    return true;
  }
  const std::size_t index = indexOf(position);
  if (obstacleCells_[index] != 0) {
    return true;
  }
  if (snakeCells_[index] == 0) {
    return false;
  }
  return growing || position != state_.snake.back();
}

void Game::collectReachableFreeCells() {
  // Advance a visit stamp instead of clearing the full visited mask. On the
  // extremely rare wraparound, clear it once and restart at stamp one.
  if (visitGeneration_ == std::numeric_limits<std::uint32_t>::max()) {
    std::fill(visitedCells_.begin(), visitedCells_.end(), 0);
    visitGeneration_ = 1;
  } else {
    ++visitGeneration_;
  }

  // Breadth-first search treats the head as the start and all other snake
  // segments plus obstacles as blocked. Reused vectors avoid per-step churn.
  floodFillQueue_.clear();
  reachableFreeCells_.clear();
  const std::size_t headIndex = indexOf(state_.snake.front());
  visitedCells_[headIndex] = visitGeneration_;
  floodFillQueue_.push_back(headIndex);

  constexpr std::array<int, 4> kDeltaX{0, 1, 0, -1};
  constexpr std::array<int, 4> kDeltaY{-1, 0, 1, 0};
  for (std::size_t cursor = 0; cursor < floodFillQueue_.size(); ++cursor) {
    const std::size_t currentIndex = floodFillQueue_[cursor];
    if (freeCellIndices_[currentIndex] != kNotFree) {
      reachableFreeCells_.push_back(currentIndex);
    }

    const int x = static_cast<int>(currentIndex %
                                   static_cast<std::size_t>(config_.width));
    const int y = static_cast<int>(currentIndex /
                                   static_cast<std::size_t>(config_.width));
    for (std::size_t direction = 0; direction < kDeltaX.size(); ++direction) {
      const Position neighbor{x + kDeltaX[direction], y + kDeltaY[direction]};
      if (!isInside(neighbor)) {
        continue;
      }

      const std::size_t neighborIndex = indexOf(neighbor);
      if (visitedCells_[neighborIndex] == visitGeneration_ ||
          obstacleCells_[neighborIndex] != 0 || snakeCells_[neighborIndex] != 0) {
        continue;
      }
      visitedCells_[neighborIndex] = visitGeneration_;
      floodFillQueue_.push_back(neighborIndex);
    }
  }
}

void Game::addFreeCell(Position position) {
  const std::size_t cellIndex = indexOf(position);
  if (freeCellIndices_[cellIndex] != kNotFree) {
    throw std::logic_error("Cell is already marked free");
  }
  // Record the vector slot so removal can swap with the last element in O(1).
  freeCellIndices_[cellIndex] = freeCells_.size();
  freeCells_.push_back(cellIndex);
}

void Game::removeFreeCell(Position position) {
  const std::size_t cellIndex = indexOf(position);
  const std::size_t freeIndex = freeCellIndices_[cellIndex];
  if (freeIndex == kNotFree) {
    throw std::logic_error("Cell is not marked free");
  }

  // Swap-and-pop keeps removal constant-time; the moved cell's reverse index
  // must be updated before the removed cell is marked unavailable.
  const std::size_t lastCellIndex = freeCells_.back();
  freeCells_[freeIndex] = lastCellIndex;
  freeCellIndices_[lastCellIndex] = freeIndex;
  freeCells_.pop_back();
  freeCellIndices_[cellIndex] = kNotFree;
}

bool Game::spawnFood() {
  if (reachableFreeCells_.empty()) {
    return false;
  }
  // reachableFreeCells_ contains board indices from the latest flood fill.
  const std::size_t reachableIndex = randomIndex(reachableFreeCells_.size());
  const std::size_t cellIndex = reachableFreeCells_[reachableIndex];
  const int x = static_cast<int>(cellIndex % static_cast<std::size_t>(config_.width));
  const int y = static_cast<int>(cellIndex / static_cast<std::size_t>(config_.width));
  state_.food = Position{x, y};
  return true;
}

std::uint64_t Game::nextRandom() {
  // SplitMix64 is specified with fixed-width integer operations, making seeded
  // food placement reproducible without platform-specific distributions.
  std::uint64_t value = (randomState_ += kRandomIncrement);
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

std::size_t Game::randomIndex(std::size_t upperBound) {
  if (upperBound == 0) {
    throw std::invalid_argument("Cannot select from an empty range");
  }

  // Rejection sampling avoids modulo bias while retaining deterministic output.
  const auto bound = static_cast<std::uint64_t>(upperBound);
  const std::uint64_t threshold = (0U - bound) % bound;
  std::uint64_t value = 0;
  do {
    value = nextRandom();
  } while (value < threshold);
  return static_cast<std::size_t>(value % bound);
}

}  // namespace snake::game
