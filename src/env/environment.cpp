#include "snake/env/environment.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "snake/game/map_generator.hpp"

namespace snake::env {
namespace {

constexpr int kGridCenter = static_cast<int>(kObservationSide / 2);

struct Delta {
  int x;
  int y;
};

Delta ToEgocentric(Delta world, game::Direction heading) {
  switch (heading) {
    case game::Direction::Up:
      return world;
    case game::Direction::Right:
      return {world.y, -world.x};
    case game::Direction::Down:
      return {-world.x, -world.y};
    case game::Direction::Left:
      return {-world.y, world.x};
  }
  throw std::invalid_argument("Invalid heading in game observation");
}

Delta DirectionVector(game::Direction direction) {
  switch (direction) {
    case game::Direction::Up:
      return {0, -1};
    case game::Direction::Right:
      return {1, 0};
    case game::Direction::Down:
      return {0, 1};
    case game::Direction::Left:
      return {-1, 0};
  }
  throw std::invalid_argument("Invalid heading in game configuration");
}

Delta ToWorld(Delta local, game::Direction heading) {
  switch (heading) {
    case game::Direction::Up:
      return local;
    case game::Direction::Right:
      return {-local.y, local.x};
    case game::Direction::Down:
      return {-local.x, -local.y};
    case game::Direction::Left:
      return {local.y, -local.x};
  }
  throw std::invalid_argument("Invalid heading in game observation");
}

std::size_t PlaneOffset(ObservationPlane plane, int x, int y) {
  return static_cast<std::size_t>(plane) * kObservationCellCount +
         static_cast<std::size_t>(y) * kObservationSide +
         static_cast<std::size_t>(x);
}

std::uint64_t SeedForEnvironment(std::uint64_t seed, std::size_t index) {
  // Distinct per-environment seeds avoid synchronized copies of the same game.
  std::uint64_t value =
      seed + 0x9e3779b97f4a7c15ULL *
                 (static_cast<std::uint64_t>(index) + 1U);
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

}  // namespace

Observation observe(const game::Game& game) {
  Observation observation;
  const game::GameState& state = game.state();
  const game::GameConfig& config = game.config();
  const game::Position head = state.snake.front();

  // Mark the crop outside the board as walls, then clear those locations that
  // map onto real cells. Every other plane is filled from the game core.
  for (int localY = 0; localY < static_cast<int>(kObservationSide); ++localY) {
    for (int localX = 0; localX < static_cast<int>(kObservationSide); ++localX) {
      observation.grid[PlaneOffset(ObservationPlane::BoardEdge, localX, localY)] =
          1;
      const Delta local{localX - kGridCenter, localY - kGridCenter};
      const Delta world = ToWorld(local, state.direction);
      const game::Position position{head.x + world.x, head.y + world.y};
      const game::CellType cell = game.cellAt(position);
      if (cell == game::CellType::Wall) {
        continue;
      }

      observation.grid[PlaneOffset(ObservationPlane::BoardEdge, localX, localY)] =
          0;
      switch (cell) {
        case game::CellType::Empty:
        case game::CellType::Wall:
          break;
        case game::CellType::Obstacle:
          observation.grid[PlaneOffset(ObservationPlane::Obstacle, localX,
                                       localY)] = 1;
          break;
        case game::CellType::Snake:
          if (position == state.snake.front()) {
            observation.grid[PlaneOffset(ObservationPlane::Head, localX,
                                         localY)] = 1;
          } else if (position == state.snake.back()) {
            observation.grid[PlaneOffset(ObservationPlane::Tail, localX,
                                         localY)] = 1;
          } else {
            observation.grid[PlaneOffset(ObservationPlane::Body, localX,
                                         localY)] = 1;
          }
          break;
        case game::CellType::Food:
          observation.grid[PlaneOffset(ObservationPlane::Food, localX,
                                       localY)] = 1;
          break;
      }
    }
  }

  const float largestDimension =
      static_cast<float>(std::max(config.width, config.height));
  const float totalCells = static_cast<float>(config.width * config.height);
  if (state.food.has_value()) {
    const Delta food = ToEgocentric(
        {state.food->x - head.x, state.food->y - head.y}, state.direction);
    observation.features[0] = static_cast<float>(food.x) / largestDimension;
    observation.features[1] = static_cast<float>(food.y) / largestDimension;
    observation.features[2] =
        static_cast<float>(std::abs(food.x) + std::abs(food.y)) /
        static_cast<float>(config.width + config.height);
    observation.features[3] =
        std::abs(food.x) <= kGridCenter && std::abs(food.y) <= kGridCenter
            ? 1.0F
            : 0.0F;
  }

  if (state.snake.size() > 1) {
    const game::Position tail = state.snake.back();
    const game::Position segmentBeforeTail = state.snake[state.snake.size() - 2];
    const Delta tailDirection = ToEgocentric(
        {segmentBeforeTail.x - tail.x, segmentBeforeTail.y - tail.y},
        state.direction);
    observation.features[4] = static_cast<float>(tailDirection.x);
    observation.features[5] = static_cast<float>(tailDirection.y);
  }

  observation.features[6] =
      static_cast<float>(state.snake.size()) / totalCells;
  observation.features[7] =
      static_cast<float>(game.reachableFreeCellCount()) / totalCells;
  if (config.starvationLimit > 0) {
    observation.features[8] =
        std::clamp(static_cast<float>(state.stepsSinceFood) /
                       static_cast<float>(config.starvationLimit),
                   0.0F, 1.0F);
  }
  observation.features[9] = static_cast<float>(config.width) / largestDimension;
  observation.features[10] =
      static_cast<float>(config.height) / largestDimension;
  observation.actionMask = game.safeActions();
  return observation;
}

VectorEnvironment::VectorEnvironment(EnvironmentConfig config)
    : config_(std::move(config)), nextSeed_(config_.seed) {
  if (config_.environmentCount == 0) {
    throw std::invalid_argument("At least one training environment is required");
  }
  if (config_.width < 3 || config_.height < 3) {
    throw std::invalid_argument("Training boards must be at least 3 by 3");
  }
  if (config_.initialSnakeLength <= 0 ||
      config_.maximumInitialSnakeLength < config_.initialSnakeLength) {
    throw std::invalid_argument("Invalid initial snake length range");
  }
  if (config_.maximumInitialSnakeLength >
      std::min(config_.width - config_.width / 2,
               config_.height - config_.height / 2)) {
    throw std::invalid_argument(
        "Initial snake length does not fit every starting heading");
  }
  if (config_.obstacleDensityPercent < 0 ||
      config_.obstacleDensityPercent > 30) {
    throw std::invalid_argument("Obstacle density must be between 0 and 30 percent");
  }
  if (!config_.variants.empty() &&
      config_.variants.size() != config_.environmentCount) {
    throw std::invalid_argument(
        "Environment variants must match the configured batch size");
  }
  for (const EnvironmentConfig::Variant& variant : config_.variants) {
    if (variant.width < 3 || variant.height < 3 ||
        variant.initialSnakeLength <= 0 ||
        variant.maximumInitialSnakeLength < variant.initialSnakeLength ||
        variant.maximumInitialSnakeLength >
            std::min(variant.width - variant.width / 2,
                     variant.height - variant.height / 2) ||
        variant.obstacleDensityPercent < 0 ||
        variant.obstacleDensityPercent > 30) {
      throw std::invalid_argument("Invalid per-environment difficulty variant");
    }
  }

  games_.reserve(config_.environmentCount);
  observations_.resize(config_.environmentCount);
  initialReachableCellCounts_.resize(config_.environmentCount);
  episodeSeeds_.resize(config_.environmentCount);
  episodeSteps_.resize(config_.environmentCount);
  episodeRewards_.resize(config_.environmentCount);
  episodeFoodRewards_.resize(config_.environmentCount);
  episodeTerminalRewards_.resize(config_.environmentCount);
  for (std::size_t index = 0; index < config_.environmentCount; ++index) {
    games_.emplace_back(makeGameConfig(index));
    const game::GameState& state = games_.back().state();
    initialReachableCellCounts_[index] =
        state.snake.size() + games_.back().reachableFreeCellCount();
    observations_[index] = observe(games_.back());
  }
}

std::size_t VectorEnvironment::size() const noexcept {
  return games_.size();
}

const std::vector<Observation>& VectorEnvironment::observations() const noexcept {
  return observations_;
}

const game::GameConfig& VectorEnvironment::gameConfig(
    std::size_t environment) const {
  if (environment >= games_.size()) {
    throw std::out_of_range("Environment index is out of range");
  }
  return games_[environment].config();
}

void VectorEnvironment::resetEnvironment(std::size_t environment) {
  if (environment >= games_.size()) {
    throw std::out_of_range("Environment index is out of range");
  }
  reset(environment);
}

std::vector<EnvironmentStep> VectorEnvironment::step(
    std::span<const game::Action> actions) {
  std::vector<EnvironmentStep> results(games_.size());
  step(actions, results);
  return results;
}

void VectorEnvironment::step(std::span<const game::Action> actions,
                             std::span<EnvironmentStep> results) {
  if (actions.size() != games_.size()) {
    throw std::invalid_argument("One action is required for every environment");
  }
  if (results.size() != games_.size()) {
    throw std::invalid_argument(
        "One result slot is required for every environment");
  }
  for (std::size_t index = 0; index < games_.size(); ++index) {
    const Observation& current = observations_[index];
    const bool anySafe = std::any_of(current.actionMask.begin(),
                                     current.actionMask.end(),
                                     [](bool safe) { return safe; });

    game::Action appliedAction = actions[index];
    bool forcedTerminalAction = false;
    if (!anySafe) {
      // All actions collide, so take a deterministic one-step loss instead of
      // attempting to normalize an all-masked policy distribution.
      appliedAction = game::Action::Straight;
      forcedTerminalAction = true;
    } else {
      const std::size_t actionIndex = static_cast<std::size_t>(appliedAction);
      if (actionIndex >= current.actionMask.size() ||
          !current.actionMask[actionIndex]) {
        throw std::invalid_argument("Selected action is not safe for this state");
      }
    }

    const game::StepResult stepResult = games_[index].step(appliedAction);
    const float foodReward =
        stepResult.ateFood ? config_.foodReward : 0.0F;
    float terminalReward = 0.0F;
    episodeSteps_[index] += 1;
    if (stepResult.done) {
      const bool won = games_[index].state().status == game::Status::Won;
      terminalReward = won ? config_.winBonus : config_.lossReward;
    }
    const float reward = foodReward + terminalReward;
    episodeFoodRewards_[index] += foodReward;
    episodeTerminalRewards_[index] += terminalReward;
    episodeRewards_[index] += reward;
    results[index] = {reward, stepResult.done, forcedTerminalAction,
                      appliedAction, std::nullopt};

    if (stepResult.done) {
      const game::GameState& finalState = games_[index].state();
      const float fillShare =
          static_cast<float>(finalState.snake.size()) /
          static_cast<float>(initialReachableCellCounts_[index]);
      results[index].episode = EpisodeSummary{
          finalState.score,
          episodeSteps_[index],
          finalState.status == game::Status::Won,
          fillShare,
          episodeRewards_[index],
          episodeFoodRewards_[index],
          episodeTerminalRewards_[index],
          finalState.endReason,
          episodeSeeds_[index],
          games_[index].config().width,
          games_[index].config().height,
          games_[index].config().obstacles.size(),
      };
      reset(index);
    } else {
      observations_[index] = observe(games_[index]);
    }
  }
}

game::GameConfig VectorEnvironment::makeGameConfig(
    std::size_t environmentIndex) {
  const std::uint64_t seed = SeedForEnvironment(nextSeed_++, environmentIndex);
  episodeSeeds_[environmentIndex] = seed;
  const EnvironmentConfig::Variant variant =
      config_.variants.empty()
          ? EnvironmentConfig::Variant{
                config_.width,
                config_.height,
                config_.initialSnakeLength,
                config_.maximumInitialSnakeLength,
                config_.obstacleDensityPercent,
            }
          : config_.variants[environmentIndex];
  const int lengthRange =
      variant.maximumInitialSnakeLength - variant.initialSnakeLength + 1;
  const int snakeLength =
      variant.initialSnakeLength +
      static_cast<int>(seed % static_cast<std::uint64_t>(lengthRange));

  game::GameConfig gameConfig;
  gameConfig.width = variant.width;
  gameConfig.height = variant.height;
  gameConfig.initialSnakeLength = snakeLength;
  gameConfig.initialDirection =
      static_cast<game::Direction>(seed % 4U);
  gameConfig.seed = seed ^ 0xd1b54a32d192ed03ULL;
  gameConfig.starvationLimit =
      std::max(100, 2 * variant.width * variant.height + 5 * snakeLength);
  if (variant.obstacleDensityPercent > 0) {
    gameConfig.obstacles = game::generateRandomObstacles(
        variant.width, variant.height, variant.obstacleDensityPercent, seed);
    const Delta direction = DirectionVector(gameConfig.initialDirection);
    const game::Position head{variant.width / 2, variant.height / 2};
    std::erase_if(gameConfig.obstacles, [&](game::Position obstacle) {
      for (int segment = 0; segment < snakeLength; ++segment) {
        const game::Position snakeCell{
            head.x - direction.x * segment, head.y - direction.y * segment};
        if (obstacle == snakeCell) {
          return true;
        }
      }
      return false;
    });
  }
  return gameConfig;
}

void VectorEnvironment::reset(std::size_t environmentIndex) {
  games_[environmentIndex] = game::Game(makeGameConfig(environmentIndex));
  const game::GameState& state = games_[environmentIndex].state();
  initialReachableCellCounts_[environmentIndex] =
      state.snake.size() + games_[environmentIndex].reachableFreeCellCount();
  episodeSteps_[environmentIndex] = 0;
  episodeRewards_[environmentIndex] = 0.0F;
  episodeFoodRewards_[environmentIndex] = 0.0F;
  episodeTerminalRewards_[environmentIndex] = 0.0F;
  observations_[environmentIndex] = observe(games_[environmentIndex]);
}

}  // namespace snake::env
