#include "menu.hpp"

#include "raylib.h"

int main() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE);
  InitWindow(960, 680, "Snake AI");
  SetTargetFPS(60);

  snake::ui::MainMenu menu;
  snake::ui::MenuAction activeScreen = snake::ui::MenuAction::Exit;
  bool showingModeScreen = false;

  // The app alternates between the menu and a placeholder page for the chosen
  // mode. ESC/BACKSPACE returns from a mode page; Exit closes the window.
  while (!WindowShouldClose()) {
    if (showingModeScreen) {
      if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
        showingModeScreen = false;
      }
    } else if (const auto action = menu.Update()) {
      if (*action == snake::ui::MenuAction::Exit) {
        break;
      }
      activeScreen = *action;
      showingModeScreen = true;
    }

    BeginDrawing();
    ClearBackground(BLACK);
    if (showingModeScreen) {
      snake::ui::DrawModeScreen(activeScreen);
    } else {
      menu.Draw();
    }
    EndDrawing();
  }

  CloseWindow();
  return 0;
}
