#include "menu.hpp"

#include <algorithm>
#include <array>

#include "raylib.h"

namespace snake::ui {
namespace {

// These arrays are parallel: each visible label and hint must stay at the same
// index as the action it activates.
constexpr std::array<const char*, 4> kMenuLabels{
    "Play Snake",
    "Watch AI",
    "Train AI",
    "Exit",
};

constexpr std::array<MenuAction, 4> kMenuActions{
    MenuAction::Play,
    MenuAction::WatchAI,
    MenuAction::Train,
    MenuAction::Exit,
};

constexpr std::array<const char*, 4> kMenuHints{
    "MANUAL GAMEPLAY",
    "LOAD A CHECKPOINT",
    "START PPO TRAINING",
    "CLOSE APPLICATION",
};

// Muted greens and amber maintain the terminal-inspired palette across screens.
constexpr Color kBackground{13, 17, 14, 255};
constexpr Color kFrame{20, 26, 21, 255};
constexpr Color kRow{25, 33, 26, 255};
constexpr Color kRowSelected{34, 47, 35, 255};
constexpr Color kBorder{64, 83, 63, 255};
constexpr Color kPhosphor{173, 205, 143, 255};
constexpr Color kText{216, 225, 203, 255};
constexpr Color kMuted{139, 151, 129, 255};
constexpr Color kAmber{208, 166, 99, 255};

void DrawTextAt(const char* text, int x, int y, int fontSize, Color color) {
  DrawText(text, x, y, fontSize, color);
}

void DrawRightAlignedText(const char* text, int right, int y, int fontSize,
                          Color color) {
  DrawText(text, right - MeasureText(text, fontSize), y, fontSize, color);
}

Rectangle MainPanel() {
  // Cap the panel size on large windows while preserving a margin on smaller
  // ones; centering keeps the layout balanced when the window is resized.
  const float width = std::min(760.0F, static_cast<float>(GetScreenWidth()) - 64.0F);
  const float height = std::min(560.0F, static_cast<float>(GetScreenHeight()) - 48.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width, height};
}

Rectangle MenuButton(int index) {
  const Rectangle panel = MainPanel();
  const float x = panel.x + 30.0F;
  // A fixed row pitch keeps the four choices evenly spaced inside the frame.
  const float y = panel.y + 142.0F + static_cast<float>(index) * 60.0F;
  return {x, y, panel.width - 60.0F, 50.0F};
}

void DrawFrame(const char* section, const char* status) {
  const Rectangle panel = MainPanel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);

  DrawTextAt(section, static_cast<int>(panel.x) + 26,
             static_cast<int>(panel.y) + 20, 20, kPhosphor);
  DrawRightAlignedText(status, static_cast<int>(panel.x + panel.width) - 26,
                       static_cast<int>(panel.y) + 22, 16, kMuted);
  DrawLine(static_cast<int>(panel.x) + 20, static_cast<int>(panel.y) + 56,
           static_cast<int>(panel.x + panel.width) - 20,
           static_cast<int>(panel.y) + 56, kBorder);
}

void DrawFooter(const char* prompt) {
  const Rectangle panel = MainPanel();
  const int separatorY = static_cast<int>(panel.y + panel.height) - 48;
  DrawLine(static_cast<int>(panel.x) + 20, separatorY,
           static_cast<int>(panel.x + panel.width) - 20, separatorY, kBorder);
  DrawTextAt(prompt, static_cast<int>(panel.x) + 26, separatorY + 16, 14,
             kMuted);
}

}  // namespace

std::optional<MenuAction> MainMenu::Update() {
  // Wrap selection at either end so keyboard navigation never gets stuck.
  if (IsKeyPressed(KEY_UP)) {
    selected_ = (selected_ + static_cast<int>(kMenuActions.size()) - 1) %
                static_cast<int>(kMenuActions.size());
  }
  if (IsKeyPressed(KEY_DOWN)) {
    selected_ = (selected_ + 1) % static_cast<int>(kMenuActions.size());
  }

  // Hovering moves keyboard selection too; a click activates the hovered row.
  const Vector2 mouse = GetMousePosition();
  for (std::size_t index = 0; index < kMenuActions.size(); ++index) {
    if (!CheckCollisionPointRec(mouse, MenuButton(static_cast<int>(index)))) {
      continue;
    }

    selected_ = static_cast<int>(index);
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      return kMenuActions[index];
    }
  }

  if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_SPACE)) {
    return kMenuActions[static_cast<std::size_t>(selected_)];
  }

  return std::nullopt;
}

// The square frame, subdued green palette, and prompt-style selection give the
// window a terminal feel without turning it into a text-only interface.
void MainMenu::Draw() const {
  DrawFrame("SNAKE-AI / CONTROL DESK", "SYSTEM READY");
  const Rectangle panel = MainPanel();
  DrawTextAt("SELECT A MODE", static_cast<int>(panel.x) + 30,
             static_cast<int>(panel.y) + 82, 16, kAmber);

  // Use the same selection state for keyboard focus and the mouse hover effect.
  const Vector2 mouse = GetMousePosition();
  for (std::size_t index = 0; index < kMenuLabels.size(); ++index) {
    const Rectangle button = MenuButton(static_cast<int>(index));
    const bool hovered = CheckCollisionPointRec(mouse, button);
    const bool selected = static_cast<int>(index) == selected_ || hovered;

    DrawRectangleRec(button, selected ? kRowSelected : kRow);
    DrawRectangleLinesEx(button, 1.0F, selected ? kPhosphor : kBorder);

    DrawTextAt(selected ? ">" : " ", static_cast<int>(button.x) + 14,
               static_cast<int>(button.y) + 15, 20, kPhosphor);
    DrawTextAt(kMenuLabels[index], static_cast<int>(button.x) + 42,
               static_cast<int>(button.y) + 15, 20, selected ? kText : kMuted);
    DrawRightAlignedText(kMenuHints[index],
                         static_cast<int>(button.x + button.width) - 14,
                         static_cast<int>(button.y) + 17, 14, kMuted);
  }

  DrawFooter("UP/DOWN  NAVIGATE     ENTER  SELECT     CHOOSE EXIT TO CLOSE");
}

// These screens confirm the menu selection. The actual game, AI viewer, and
// training flow are not connected yet.
void DrawModeScreen(MenuAction action) {
  const char* title = "";
  const char* message = "";
  switch (action) {
    case MenuAction::Play:
      title = "Play Snake";
      message = "Choose Play Snake from the main menu to configure a game.";
      break;
    case MenuAction::WatchAI:
      title = "Watch AI";
      message = "AI inference and checkpoint loading are not implemented yet.";
      break;
    case MenuAction::Train:
      title = "Train AI";
      message = "Training will start here once the trainer is implemented.";
      break;
    case MenuAction::Exit:
      return;
  }

  DrawFrame("SNAKE-AI / MODE STATUS", "MODULE PENDING");
  const Rectangle panel = MainPanel();
  DrawTextAt(title, static_cast<int>(panel.x) + 32,
             static_cast<int>(panel.y) + 92, 26, kPhosphor);
  DrawTextAt("STATUS: NOT IMPLEMENTED", static_cast<int>(panel.x) + 32,
             static_cast<int>(panel.y) + 148, 16, kAmber);
  DrawTextAt(message, static_cast<int>(panel.x) + 32,
             static_cast<int>(panel.y) + 190, 18, kText);
  DrawFooter("ESC / BACKSPACE  RETURN TO MENU");
}

}  // namespace snake::ui
