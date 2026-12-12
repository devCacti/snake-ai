#pragma once

#include <optional>
#include <string>

#include "snake/game/game.hpp"
#include "snake/training/run_catalog.hpp"
#include "snake/training/training.hpp"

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
             std::string& error);
  AiGameAction Update();
  void Draw() const;

 private:
  void resetGame();

  std::optional<snake::training::CheckpointPolicy> policy_;
  std::optional<snake::game::Game> game_;
  snake::training::ModelRunInfo run_;
  snake::training::CheckpointKind checkpoint_ =
      snake::training::CheckpointKind::Best;
  std::uint64_t gameSeed_ = 1;
  double timeUntilNextStep_ = 0.0;
  int stepsPerSecond_ = 6;
  bool paused_ = false;
};

}  // namespace snake::ui
