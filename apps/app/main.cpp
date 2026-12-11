#include <cstdint>
#include <exception>
#include <string>

#include "game_screen.hpp"
#include "menu.hpp"
#include "settings_screen.hpp"
#include "training_screen.hpp"

#include "snake/game/game.hpp"
#include "snake/game/map_generator.hpp"
#include "snake/training/training.hpp"
#include "raylib.h"

int main() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE);
  InitWindow(960, 680, "Snake AI");
  // raylib otherwise makes Escape close the window inside WindowShouldClose().
  SetExitKey(KEY_NULL);
  // Rendering is capped independently of the configurable game simulation rate.
  SetTargetFPS(60);

  snake::ui::MainMenu menu;
  snake::ui::SettingsScreen settingsScreen;
  snake::ui::TrainingSettingsScreen trainingSettingsScreen;
  snake::ui::TrainingProgressScreen trainingProgressScreen;
  snake::training::TrainingConfig trainingConfig;
  snake::training::TrainingSession trainingSession;
  std::string trainingSetupError;
  snake::ui::PlaySettings playSettings;
  snake::game::GameConfig gameConfig;
  snake::game::Game game(gameConfig);
  // Keep the selected future-mode item while its informational placeholder is shown.
  snake::ui::MenuAction activeScreen = snake::ui::MenuAction::Exit;
  enum class Screen {
    Menu,
    Settings,
    Preview,
    HumanGame,
    ModeInfo,
    TrainingSettings,
    TrainingProgress,
  };
  // One app loop owns navigation and switches which screen is drawn/updated.
  Screen screen = Screen::Menu;
  // Inputs are queued until the next simulation tick; the initial start action
  // is set by the arrow pressed on the preview screen.
  snake::game::Action queuedAction = snake::game::Action::Straight;
  snake::game::Action startAction = snake::game::Action::Straight;
  // Accumulate frame time to run game steps at the selected rate, independent
  // of the 60 FPS drawing cadence.
  float timeUntilNextStep = 0.0F;
  // Incrementing the seed gives each newly generated preview a repeatable map.
  std::uint64_t nextMapSeed = 1;
  // A single transition key must be released before its destination accepts input.
  bool waitForInputRelease = false;

  const auto prepareReplayPreview = [&]() {
    // Reuse the current settings and obstacles, but create a fresh seeded run.
    ++gameConfig.seed;
    gameConfig.initialDirection = snake::game::Direction::Right;
    gameConfig.initialSnake.clear();
    gameConfig.initialFood.reset();
    game = snake::game::Game(gameConfig);
    startAction = snake::game::Action::Straight;
    queuedAction = startAction;
    timeUntilNextStep = 0.0F;
    screen = Screen::Preview;
  };
  const auto showPreview = [&]() {
    // Copy UI choices into the engine config before constructing the playable
    // game; map generation and gameplay therefore use the same obstacle list.
    gameConfig.width = playSettings.width;
    gameConfig.height = playSettings.height;
    gameConfig.seed = nextMapSeed++;
    gameConfig.initialDirection = snake::game::Direction::Right;
    gameConfig.initialSnake.clear();
    gameConfig.initialFood.reset();
    startAction = snake::game::Action::Straight;
    queuedAction = startAction;
    timeUntilNextStep = 0.0F;
    gameConfig.obstacles.clear();
    if (playSettings.obstaclesEnabled) {
      gameConfig.obstacles = snake::game::generateRandomObstacles(
          playSettings.width, playSettings.height,
          playSettings.obstacleDensityPercent, gameConfig.seed);
    }
    game = snake::game::Game(gameConfig);
    screen = Screen::Preview;
  };

  // Human controls and a future AI policy both drive the same game action API.
  while (!WindowShouldClose()) {
    if (waitForInputRelease) {
      // Check every navigation key used by any screen, not just the key that
      // caused the transition, before returning control to the state machine.
      const bool navigationKeyDown =
          IsKeyDown(KEY_UP) || IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_DOWN) ||
          IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_W) || IsKeyDown(KEY_A) ||
          IsKeyDown(KEY_S) || IsKeyDown(KEY_D) || IsKeyDown(KEY_ENTER) ||
          IsKeyDown(KEY_SPACE) || IsKeyDown(KEY_ESCAPE) ||
          IsKeyDown(KEY_BACKSPACE);
      const bool trainingKeyDown =
          IsKeyDown(KEY_TAB) || IsKeyDown(KEY_F5) || IsKeyDown(KEY_P) ||
          IsKeyDown(KEY_S);
      if (!navigationKeyDown && !trainingKeyDown) {
        waitForInputRelease = false;
      }
    } else {
      // Capture the active state so any transition below can arm the release
      // guard once, without each individual screen duplicating that logic.
      const Screen screenBeforeInput = screen;
      if (screen == Screen::Menu) {
        if (const auto action = menu.Update()) {
          if (*action == snake::ui::MenuAction::Exit) {
            break;
          }
          if (*action == snake::ui::MenuAction::Play) {
            screen = Screen::Settings;
          } else if (*action == snake::ui::MenuAction::Train) {
            trainingSetupError.clear();
            screen = Screen::TrainingSettings;
          } else {
            activeScreen = *action;
            screen = Screen::ModeInfo;
          }
        }
      } else if (screen == Screen::Settings) {
        const snake::ui::SettingsAction action =
            settingsScreen.Update(playSettings);
        if (action == snake::ui::SettingsAction::Preview) {
          showPreview();
        } else if (action == snake::ui::SettingsAction::Back) {
          screen = Screen::Menu;
        }
      } else if (screen == Screen::TrainingSettings) {
        const snake::ui::TrainingSettingsAction action =
            trainingSettingsScreen.Update(trainingConfig, trainingSetupError);
        if (action == snake::ui::TrainingSettingsAction::Start) {
          try {
            snake::training::validate(trainingConfig);
            if (trainingSession.start(trainingConfig)) {
              screen = Screen::TrainingProgress;
            } else {
              trainingSetupError = "A training session is already active.";
            }
          } catch (const std::exception& error) {
            trainingSetupError = error.what();
          }
        } else if (action == snake::ui::TrainingSettingsAction::Back) {
          screen = Screen::Menu;
        }
      } else if (screen == Screen::TrainingProgress) {
        if (trainingProgressScreen.Update(trainingSession) ==
            snake::ui::TrainingProgressAction::Back) {
          trainingSession.join();
          screen = Screen::Menu;
        }
      } else if (screen == Screen::Preview) {
        if (IsKeyPressed(KEY_ESCAPE)) {
          screen = Screen::Settings;
        } else if (const auto direction = snake::ui::ReadStartDirection()) {
          // Convert the chosen absolute heading to the engine's relative action
          // space, then allow movement only on subsequent timed game steps.
          startAction = snake::game::actionForDirection(
                            game.state().direction, *direction)
                            .value_or(snake::game::Action::Straight);
          queuedAction = startAction;
          screen = Screen::HumanGame;
        }
      } else if (screen == Screen::HumanGame) {
        if (IsKeyPressed(KEY_ESCAPE)) {
          screen = Screen::Settings;
        } else if (game.state().status != snake::game::Status::Running) {
          if (IsKeyPressed(KEY_ENTER)) {
            prepareReplayPreview();
          }
        } else {
          if (const auto action =
                  snake::ui::ReadHumanAction(game.state().direction)) {
            queuedAction = *action;
          }

          // A time accumulator prevents gameplay speed from depending on frame
          // rate. The loop can process multiple steps after a delayed frame.
          timeUntilNextStep += GetFrameTime();
          const float stepInterval = 1.0F / playSettings.stepsPerSecond;
          while (timeUntilNextStep >= stepInterval &&
                 game.state().status == snake::game::Status::Running) {
            game.step(queuedAction);
            queuedAction = snake::game::Action::Straight;
            timeUntilNextStep -= stepInterval;
          }
          if (game.state().status != snake::game::Status::Running) {
            timeUntilNextStep = 0.0F;
          }
        }
      } else if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
        screen = Screen::Menu;
      }

      if (screen != screenBeforeInput) {
        // Consume the transition key until release so the destination screen
        // cannot interpret the same press as a second command.
        waitForInputRelease = true;
      }
    }

    // Updating happens above; this section only renders the current screen.
    BeginDrawing();
    if (screen == Screen::Menu) {
      menu.Draw();
    } else if (screen == Screen::Settings) {
      settingsScreen.Draw(playSettings);
    } else if (screen == Screen::TrainingSettings) {
      trainingSettingsScreen.Draw(trainingConfig, trainingSetupError);
    } else if (screen == Screen::TrainingProgress) {
      trainingProgressScreen.Draw(trainingConfig, trainingSession.progress());
    } else if (screen == Screen::Preview) {
      snake::ui::DrawGameScreen(game, true);
    } else if (screen == Screen::HumanGame) {
      snake::ui::DrawGameScreen(game);
    } else {
      snake::ui::DrawModeScreen(activeScreen);
    }
    EndDrawing();
  }

  trainingSession.requestStop();
  trainingSession.join();
  CloseWindow();
  return 0;
}
