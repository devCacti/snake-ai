#pragma once

#include <optional>
#include <string>

#include "snake/game/game.hpp"
#include "snake/training/run_catalog.hpp"
#include "snake/training/training.hpp"
#include "watch_settings_screen.hpp"

namespace snake::ui {

enum class AiGameAction {
  None,
  Back,
};

class AiGameScreen {
 public:
  bool start(const snake::training::ModelRunInfo& run,
             snake::training::CheckpointKind checkpoint,
             int stepsPerSecond,
             std::string& error,
             const std::optional<WatchSettings>& customSettings = std::nullopt);
  AiGameAction Update();
  void Draw() const;

 private:
  void resetGame(bool advanceSeed = true);

  std::optional<snake::training::CheckpointPolicy> policy_;
  std::optional<snake::game::Game> game_;
  snake::training::ModelRunInfo run_;
  snake::training::CheckpointKind checkpoint_ =
      snake::training::CheckpointKind::Best;
  std::optional<WatchSettings> customSettings_;
  std::uint64_t gameSeed_ = 1;
  std::uint64_t currentSeed_ = 1;
  bool pinSeed_ = false;
  double timeUntilNextStep_ = 0.0;
  int stepsPerSecond_ = 6;
  bool paused_ = false;
};

}  // namespace snake::ui
