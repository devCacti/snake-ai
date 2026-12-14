#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "snake/training/run_catalog.hpp"

namespace snake::ui {

// Watch-mode overrides edited after choosing a model and before watching it.
struct WatchSettings {
  int width = 10;
  int height = 10;
  bool obstaclesEnabled = false;
  int obstacleDensityPercent = 0;
  // When set, AiGameScreen starts on this seed and R/Enter replays it.
  // When unset (AUTO), AiGameScreen hashes the run ID and advances each game.
  std::optional<std::uint64_t> fixedSeed;
  int stepsPerSecond = 6;
};

enum class WatchSettingsAction {
  None,
  Start,
  Back,
};

class WatchSettingsScreen {
 public:
  void configure(const snake::training::ModelRunInfo& run,
                 snake::training::CheckpointKind checkpoint,
                 int stepsPerSecond);
  void applyRunDefaults(WatchSettings& settings) const;

  WatchSettingsAction Update(WatchSettings& settings);
  void Draw(const WatchSettings& settings, const std::string& error) const;

 private:
  void updateSeedEditor(WatchSettings& settings);
  void adjust(WatchSettings& settings, int row, int direction);

  snake::training::ModelRunInfo run_;
  snake::training::CheckpointKind checkpoint_ =
      snake::training::CheckpointKind::Best;
  int initialStepsPerSecond_ = 6;
  int selected_ = 0;
  bool editingSeed_ = false;
  std::string seedBuffer_;
};

}  // namespace snake::ui
