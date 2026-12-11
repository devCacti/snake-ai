#include <cstdint>

#include "game_screen.hpp"
#include "menu.hpp"

#include "snake/game/game.hpp"
#include "raylib.h"

int main() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE);
  InitWindow(960, 680, "Snake AI");
  SetTargetFPS(60);

  snake::ui::MainMenu menu;
  snake::game::GameConfig gameConfig;
  snake::game::Game game(gameConfig);
  snake::ui::MenuAction activeScreen = snake::ui::MenuAction::Exit;
  enum class Screen {
    Menu,
    HumanGame,
    ModeInfo,
  };
  Screen screen = Screen::Menu;
  snake::game::Action queuedAction = snake::game::Action::Straight;
  float timeUntilNextStep = 0.0F;
  constexpr float kStepInterval = 0.13F;

  const auto restartGame = [&]() {
    ++gameConfig.seed;
    game = snake::game::Game(gameConfig);
    queuedAction = snake::game::Action::Straight;
    timeUntilNextStep = 0.0F;
  };

  // The app alternates between the menu and a placeholder page for the chosen
  // mode. Human play uses the same Game::step action API an AI will use.
  while (!WindowShouldClose()) {
    if (screen == Screen::Menu) {
      if (const auto action = menu.Update()) {
        if (*action == snake::ui::MenuAction::Exit) {
          break;
        }
        if (*action == snake::ui::MenuAction::Play) {
          restartGame();
          screen = Screen::HumanGame;
        } else {
          activeScreen = *action;
          screen = Screen::ModeInfo;
        }
      }
    } else if (screen == Screen::HumanGame) {
      if (IsKeyPressed(KEY_ESCAPE)) {
        screen = Screen::Menu;
      } else if (game.state().status != snake::game::Status::Running) {
        if (IsKeyPressed(KEY_ENTER)) {
          restartGame();
        }
      } else {
        if (const auto action =
                snake::ui::ReadHumanAction(game.state().direction)) {
          queuedAction = *action;
        }

        timeUntilNextStep += GetFrameTime();
        while (timeUntilNextStep >= kStepInterval &&
               game.state().status == snake::game::Status::Running) {
          game.step(queuedAction);
          queuedAction = snake::game::Action::Straight;
          timeUntilNextStep -= kStepInterval;
        }
        if (game.state().status != snake::game::Status::Running) {
          timeUntilNextStep = 0.0F;
        }
      }
    } else if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
      screen = Screen::Menu;
    }

    BeginDrawing();
    if (screen == Screen::Menu) {
      menu.Draw();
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
