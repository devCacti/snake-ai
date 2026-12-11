#pragma once

#include <optional>

namespace snake::ui {

// Destinations available from the main menu.
enum class MenuAction {
  Play,
  WatchAI,
  Train,
  Exit,
};

class MainMenu {
 public:
  // Read this frame's input. An empty optional means no option was activated.
  std::optional<MenuAction> Update();

  // Draw the menu using the current selection.
  void Draw() const;

 private:
  // Current keyboard selection, also updated by mouse hover.
  int selected_ = 0;
};

// Draw a placeholder information page for an unimplemented menu mode.
void DrawModeScreen(MenuAction action);

}  // namespace snake::ui
