#pragma once

#include <optional>

namespace snake::ui {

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
  int selected_ = 0;
};

void DrawModeScreen(MenuAction action);

}  // namespace snake::ui
