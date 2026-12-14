#include "ai_game_screen.hpp"

#include <algorithm>
#include <exception>

#include "game_screen.hpp"
#include "raylib.h"
#include "snake/game/map_generator.hpp"

namespace snake::ui {

bool AiGameScreen::start(const snake::training::ModelRunInfo& run,
                         snake::training::CheckpointKind checkpoint,
                         int stepsPerSecond,
                         std::string& error,
                         const std::optional<WatchSettings>& customSettings) {
  try {
    policy_.emplace(snake::training::checkpointPath(run, checkpoint),
                    snake::training::Device::CPU);
    run_ = run;
    checkpoint_ = checkpoint;
    customSettings_ = customSettings;
    if (customSettings_.has_value() && customSettings_->fixedSeed.has_value()) {
      gameSeed_ = *customSettings_->fixedSeed;
      pinSeed_ = true;
    } else {
      gameSeed_ = 1469598103934665603ULL;
      for (const unsigned char character : run_.runId) {
        gameSeed_ ^= character;
        gameSeed_ *= 1099511628211ULL;
      }
      pinSeed_ = false;
    }
    stepsPerSecond_ = std::clamp(
        customSettings_.has_value() ? customSettings_->stepsPerSecond
                                    : stepsPerSecond,
        1, 30);
    paused_ = false;
    resetGame(!pinSeed_);
    error.clear();
    return true;
  } catch (const std::exception& exception) {
    policy_.reset();
    game_.reset();
    error = exception.what();
    return false;
  }
}

void AiGameScreen::resetGame(bool advanceSeed) {
  snake::game::GameConfig config;
  const int boardWidth =
      customSettings_.has_value() ? customSettings_->width : run_.boardWidth;
  const int boardHeight =
      customSettings_.has_value() ? customSettings_->height : run_.boardHeight;
  const int obstacleDensityPercent =
      customSettings_.has_value()
          ? (customSettings_->obstaclesEnabled
                 ? customSettings_->obstacleDensityPercent
                 : 0)
          : run_.obstacleDensityPercent;

  config.width = std::clamp(boardWidth, 8, 40);
  config.height = std::clamp(boardHeight, 8, 40);
  const int maximumSupportedLength =
      std::min(config.width - config.width / 2,
               config.height - config.height / 2);
  const int minimumLength =
      std::clamp(run_.initialSnakeLength, 1, maximumSupportedLength);
  const int maximumLength = std::clamp(
      run_.maximumInitialSnakeLength, minimumLength, maximumSupportedLength);
  const int lengthRange = maximumLength - minimumLength + 1;
  currentSeed_ = gameSeed_;
  config.initialSnakeLength =
      minimumLength + static_cast<int>(currentSeed_ %
                                       static_cast<std::uint64_t>(lengthRange));
  config.initialDirection = snake::game::Direction::Right;
  config.seed = currentSeed_;
  config.starvationLimit =
      std::max(100, 2 * config.width * config.height +
                        5 * config.initialSnakeLength);
  config.obstacles.clear();
  if (obstacleDensityPercent > 0) {
    config.obstacles = snake::game::generateRandomObstacles(
        config.width, config.height,
        std::clamp(obstacleDensityPercent, 0, 30), currentSeed_);
  }
  game_.emplace(config);
  timeUntilNextStep_ = 0.0;
  if (advanceSeed) {
    ++gameSeed_;
  }
}

AiGameAction AiGameScreen::Update() {
  if (!game_.has_value() || !policy_.has_value()) {
    return AiGameAction::Back;
  }
  if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
    return AiGameAction::Back;
  }
  if (IsKeyPressed(KEY_N)) {
    if (pinSeed_) {
      ++gameSeed_;
    }
    resetGame(!pinSeed_);
  }
  if (IsKeyPressed(KEY_R) ||
      (game_->state().status != snake::game::Status::Running &&
       IsKeyPressed(KEY_ENTER))) {
    resetGame(!pinSeed_);
  }
  if (IsKeyPressed(KEY_P)) {
    paused_ = !paused_;
  }
  if (IsKeyPressed(KEY_UP)) {
    stepsPerSecond_ = std::min(30, stepsPerSecond_ + 1);
  } else if (IsKeyPressed(KEY_DOWN)) {
    stepsPerSecond_ = std::max(1, stepsPerSecond_ - 1);
  }

  if (game_->state().status == snake::game::Status::Running && !paused_) {
    timeUntilNextStep_ += GetFrameTime();
    const double interval = 1.0 / static_cast<double>(stepsPerSecond_);
    int stepsThisFrame = 0;
    while (timeUntilNextStep_ >= interval && stepsThisFrame < 4 &&
           game_->state().status == snake::game::Status::Running) {
      game_->step(policy_->action(*game_));
      timeUntilNextStep_ -= interval;
      ++stepsThisFrame;
    }
  } else {
    timeUntilNextStep_ = 0.0;
  }
  return AiGameAction::None;
}

void AiGameScreen::Draw() const {
  if (!game_.has_value() || !policy_.has_value()) {
    DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(),
                  Color{13, 17, 14, 255});
    DrawText("NO CHECKPOINT LOADED", 32, 32, 18,
             Color{224, 120, 98, 255});
    DrawText("ESC / BACKSPACE  RETURN", 32, GetScreenHeight() - 34, 14,
             Color{139, 151, 129, 255});
    return;
  }
  const bool best = checkpoint_ == snake::training::CheckpointKind::Best;
  DrawGameScreen(
      *game_, false, "AI WATCH",
      paused_ ? (pinSeed_
                     ? "PAUSED   P RESUME   UP/DOWN SPEED   R REPLAY   N NEXT SEED   ESC BACK"
                     : "PAUSED   P RESUME   UP/DOWN SPEED   R RESTART   ESC BACK")
              : (pinSeed_
                     ? "AI PLAYING   P PAUSE   UP/DOWN SPEED   R REPLAY   N NEXT SEED   ESC BACK"
                     : "AI PLAYING   P PAUSE   UP/DOWN SPEED   R RESTART   ESC BACK"),
      pinSeed_ ? "R/ENTER REPLAY SEED   N NEXT SEED   ESC BACK"
               : "R OR ENTER RESTART   ESC / BACKSPACE RETURN",
      "AI FILLED THE BOARD");
  DrawText(TextFormat("%s  //  %s  //  UPD %llu  //  %dx%d  //  OBS %zu  //  SEED %llu  //  %d TPS",
                      run_.displayName.c_str(), best ? "BEST" : "LATEST",
                      static_cast<unsigned long long>(policy_->iteration()),
                      game_->config().width, game_->config().height,
                      game_->config().obstacles.size(),
                      static_cast<unsigned long long>(currentSeed_),
                      stepsPerSecond_),
           32, 82, 12, Color{139, 151, 129, 255});
}

}  // namespace snake::ui
