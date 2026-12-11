#include "snake/game/game.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace snake::game {
namespace {

constexpr std::size_t kNotFree = std::numeric_limits<std::size_t>::max();
constexpr std::uint64_t kRandomIncrement = 0x9e3779b97f4a7c15ULL;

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

  obstacleCells_.assign(cellCount, 0);
  snakeCells_.assign(cellCount, 0);
  freeCellIndices_.assign(cellCount, kNotFree);
  visitedCells_.assign(cellCount, 0);
  floodFillQueue_.reserve(cellCount);
  reachableFreeCells_.reserve(cellCount);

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
    collectReachableFreeCells();
    if (!spawnFood()) {
      state_.status = Status::Won;
      state_.endReason = Event::Won;
    }
  }
}

StepResult Game::step(Action action) {
  if (state_.status != Status::Running) {
    return {Event::AlreadyFinished, false, true};
  }

  const Direction nextDirection = Turn(state_.direction, action);
  const Position destination = nextHead(nextDirection);
  const bool ateFood = state_.food.has_value() && destination == *state_.food;
  state_.direction = nextDirection;
  ++state_.steps;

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
  const bool movingIntoVacatingTail = !ateFood && destination == tail;
  if (snakeCells_[indexOf(destination)] != 0 && !movingIntoVacatingTail) {
    return endAsLoss(Event::HitSnake);
  }

  if (ateFood) {
    removeFreeCell(destination);
    state_.snake.push_front(destination);
    snakeCells_[indexOf(destination)] = 1;
    ++state_.score;
    state_.stepsSinceFood = 0;
    state_.food.reset();

    collectReachableFreeCells();
    if (reachableFreeCells_.empty()) {
      state_.status = Status::Won;
      state_.endReason = Event::Won;
      return {Event::Won, true, true};
    }
    if (!spawnFood()) {
      state_.status = Status::Won;
      state_.endReason = Event::Won;
      return {Event::Won, true, true};
    }
    return {Event::AteFood, true, false};
  }

  ++state_.stepsSinceFood;
  if (!movingIntoVacatingTail) {
    removeFreeCell(destination);
    addFreeCell(tail);
    snakeCells_[indexOf(tail)] = 0;
  }
  state_.snake.pop_back();
  state_.snake.push_front(destination);
  snakeCells_[indexOf(destination)] = 1;

  collectReachableFreeCells();
  if (reachableFreeCells_.empty()) {
    state_.status = Status::Won;
    state_.endReason = Event::Won;
    return {Event::Won, false, true};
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
  if (visitGeneration_ == std::numeric_limits<std::uint32_t>::max()) {
    std::fill(visitedCells_.begin(), visitedCells_.end(), 0);
    visitGeneration_ = 1;
  } else {
    ++visitGeneration_;
  }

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
  freeCellIndices_[cellIndex] = freeCells_.size();
  freeCells_.push_back(cellIndex);
}

void Game::removeFreeCell(Position position) {
  const std::size_t cellIndex = indexOf(position);
  const std::size_t freeIndex = freeCellIndices_[cellIndex];
  if (freeIndex == kNotFree) {
    throw std::logic_error("Cell is not marked free");
  }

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
  const std::size_t reachableIndex = randomIndex(reachableFreeCells_.size());
  const std::size_t cellIndex = reachableFreeCells_[reachableIndex];
  const int x = static_cast<int>(cellIndex % static_cast<std::size_t>(config_.width));
  const int y = static_cast<int>(cellIndex / static_cast<std::size_t>(config_.width));
  state_.food = Position{x, y};
  return true;
}

std::uint64_t Game::nextRandom() {
  std::uint64_t value = (randomState_ += kRandomIncrement);
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

std::size_t Game::randomIndex(std::size_t upperBound) {
  if (upperBound == 0) {
    throw std::invalid_argument("Cannot select from an empty range");
  }

  const auto bound = static_cast<std::uint64_t>(upperBound);
  const std::uint64_t threshold = (0U - bound) % bound;
  std::uint64_t value = 0;
  do {
    value = nextRandom();
  } while (value < threshold);
  return static_cast<std::size_t>(value % bound);
}

}  // namespace snake::game
