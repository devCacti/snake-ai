#include <cstdint>

#include "game_screen.hpp"
#include "menu.hpp"
#include "settings_screen.hpp"

#include "snake/game/game.hpp"
#include "snake/game/map_generator.hpp"
#include "raylib.h"

int main() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE);
  InitWindow(960, 680, "Snake AI");
  // raylib otherwise makes Escape close the window inside WindowShouldClose().
  SetExitKey(KEY_NULL);
  SetTargetFPS(60);

  snake::ui::MainMenu menu;
  snake::ui::SettingsScreen settingsScreen;
  snake::ui::PlaySettings playSettings;
  snake::game::GameConfig gameConfig;
  snake::game::Game game(gameConfig);
  snake::ui::MenuAction activeScreen = snake::ui::MenuAction::Exit;
  enum class Screen {
    Menu,
    Settings,
    Preview,
    HumanGame,
    ModeInfo,
  };
  Screen screen = Screen::Menu;
  snake::game::Action queuedAction = snake::game::Action::Straight;
  snake::game::Action startAction = snake::game::Action::Straight;
  float timeUntilNextStep = 0.0F;
  std::uint64_t nextMapSeed = 1;
  bool waitForInputRelease = false;

  const auto prepareReplayPreview = [&]() {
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
      const bool navigationKeyDown =
          IsKeyDown(KEY_UP) || IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_DOWN) ||
          IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_W) || IsKeyDown(KEY_A) ||
          IsKeyDown(KEY_S) || IsKeyDown(KEY_D) || IsKeyDown(KEY_ENTER) ||
          IsKeyDown(KEY_SPACE) || IsKeyDown(KEY_ESCAPE) ||
          IsKeyDown(KEY_BACKSPACE);
      if (!navigationKeyDown) {
        waitForInputRelease = false;
      }
    } else {
      const Screen screenBeforeInput = screen;
      if (screen == Screen::Menu) {
        if (const auto action = menu.Update()) {
          if (*action == snake::ui::MenuAction::Exit) {
            break;
          }
          if (*action == snake::ui::MenuAction::Play) {
            screen = Screen::Settings;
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
      } else if (screen == Screen::Preview) {
        if (IsKeyPressed(KEY_ESCAPE)) {
          screen = Screen::Settings;
        } else if (const auto direction = snake::ui::ReadStartDirection()) {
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

    BeginDrawing();
    if (screen == Screen::Menu) {
      menu.Draw();
    } else if (screen == Screen::Settings) {
      settingsScreen.Draw(playSettings);
    } else if (screen == Screen::Preview) {
      snake::ui::DrawGameScreen(game, true);
    } else if (screen == Screen::HumanGame) {
      snake::ui::DrawGameScreen(game);
    } else {
      snake::ui::DrawModeScreen(activeScreen);
    }
    EndDrawing();
  }

  CloseWindow();
  return 0;
}
