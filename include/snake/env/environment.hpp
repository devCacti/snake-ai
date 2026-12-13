#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "snake/game/game.hpp"

namespace snake::env {

inline constexpr std::size_t kObservationSide = 11;
inline constexpr std::size_t kObservationChannels = 6;
inline constexpr std::size_t kObservationFeatureCount = 11;
inline constexpr std::size_t kActionCount = 3;
inline constexpr std::size_t kObservationCellCount =
    kObservationSide * kObservationSide;

enum class ObservationPlane : std::size_t {
  BoardEdge,
  Obstacle,
  Body,
  Tail,
  Food,
  Head,
};

struct Observation {
  // Binary channel-first image: [channel][y][x].
  std::array<std::uint8_t,
             kObservationChannels * kObservationCellCount>
      grid{};
  // Normalized global information supplements the local spatial crop.
  std::array<float, kObservationFeatureCount> features{};
  // Must use the same left, straight, right ordering as Game::safeActions().
  std::array<bool, kActionCount> actionMask{};
};

// Encode the current game from the snake's egocentric perspective. Every
// heading is rotated so forward is always toward the top of the observation.
Observation observe(const game::Game& game);

struct EnvironmentConfig {
  std::size_t environmentCount = 64;
  int width = 10;
  int height = 10;
  int initialSnakeLength = 3;
  int maximumInitialSnakeLength = 3;
  int obstacleDensityPercent = 0;
  std::uint64_t seed = 1;
  float foodReward = 1.0F;
  float lossReward = -1.0F;
  float winBonus = 5.0F;
  // Optional per-slot configurations support a stable mixture of curriculum
  // difficulties within one rollout.
  struct Variant {
    int width = 10;
    int height = 10;
    int initialSnakeLength = 3;
    int maximumInitialSnakeLength = 3;
    int obstacleDensityPercent = 0;
  };
  std::vector<Variant> variants;
};

struct EpisodeSummary {
  int score = 0;
  int steps = 0;
  bool won = false;
  float fillShare = 0.0F;
  float totalReward = 0.0F;
  float foodReward = 0.0F;
  float terminalReward = 0.0F;
  game::Event endReason = game::Event::None;
  std::uint64_t seed = 0;
  int width = 0;
  int height = 0;
  std::size_t obstacleCount = 0;
};

struct EnvironmentStep {
  float reward = 0.0F;
  bool done = false;
  // A forced terminal move resolves states where every legal action is unsafe.
  bool forcedTerminalAction = false;
  game::Action appliedAction = game::Action::Straight;
  std::optional<EpisodeSummary> episode;
};

class VectorEnvironment {
 public:
  explicit VectorEnvironment(EnvironmentConfig config);

  std::size_t size() const noexcept;
  const std::vector<Observation>& observations() const noexcept;
  const game::GameConfig& gameConfig(std::size_t environment) const;

  // Regenerate one slot with the same seeded curriculum rules used by step().
  void resetEnvironment(std::size_t environment);

  // Advance one action per environment. Completed games are reset before this
  // returns, so observations() is ready for the next batched policy call.
  std::vector<EnvironmentStep> step(std::span<const game::Action> actions);
  void step(std::span<const game::Action> actions,
            std::span<EnvironmentStep> results);

 private:
  game::GameConfig makeGameConfig(std::size_t environmentIndex);
  void reset(std::size_t environmentIndex);

  EnvironmentConfig config_;
  std::uint64_t nextSeed_ = 1;
  std::vector<game::Game> games_;
  std::vector<Observation> observations_;
  std::vector<std::size_t> initialReachableCellCounts_;
  std::vector<std::uint64_t> episodeSeeds_;
  std::vector<int> episodeSteps_;
  std::vector<float> episodeRewards_;
  std::vector<float> episodeFoodRewards_;
  std::vector<float> episodeTerminalRewards_;
};

}  // namespace snake::env
