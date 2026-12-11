#include "menu.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

#include "raylib.h"

namespace snake::ui {
namespace {

// Labels and actions use the same index: clicking or activating a label returns
// the action at that index.
constexpr std::array<std::string_view, 4> kMenuLabels{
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

constexpr std::array<std::string_view, 4> kMenuHints{
    "MANUAL GAMEPLAY",
    "LOAD A CHECKPOINT",
    "START PPO TRAINING",
    "CLOSE APPLICATION",
};

constexpr Color kBackground{13, 17, 14, 255};
constexpr Color kFrame{20, 26, 21, 255};
constexpr Color kRow{25, 33, 26, 255};
constexpr Color kRowSelected{34, 47, 35, 255};
constexpr Color kBorder{64, 83, 63, 255};
constexpr Color kPhosphor{173, 205, 143, 255};
constexpr Color kText{216, 225, 203, 255};
constexpr Color kMuted{139, 151, 129, 255};
constexpr Color kAmber{208, 166, 99, 255};

void DrawTextView(std::string_view text, int x, int y, int fontSize, Color color) {
  const std::string textString(text);
  DrawText(textString.c_str(), x, y, fontSize, color);
}

void DrawRightAlignedText(std::string_view text, int right, int y, int fontSize,
                          Color color) {
  const std::string textString(text);
  DrawText(textString.c_str(), right - MeasureText(textString.c_str(), fontSize),
           y, fontSize, color);
}

Rectangle MainPanel() {
  const float width = std::min(760.0F, static_cast<float>(GetScreenWidth()) - 64.0F);
  const float height = std::min(560.0F, static_cast<float>(GetScreenHeight()) - 48.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width, height};
}

Rectangle MenuButton(int index) {
  const Rectangle panel = MainPanel();
  const float x = panel.x + 30.0F;
  const float y = panel.y + 142.0F + static_cast<float>(index) * 60.0F;
  return {x, y, panel.width - 60.0F, 50.0F};
}

void DrawFrame(std::string_view section, std::string_view status) {
  const Rectangle panel = MainPanel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);

  DrawTextView(section, static_cast<int>(panel.x) + 26,
               static_cast<int>(panel.y) + 20, 20, kPhosphor);
  DrawRightAlignedText(status, static_cast<int>(panel.x + panel.width) - 26,
                       static_cast<int>(panel.y) + 22, 16, kMuted);
  DrawLine(static_cast<int>(panel.x) + 20, static_cast<int>(panel.y) + 56,
           static_cast<int>(panel.x + panel.width) - 20,
           static_cast<int>(panel.y) + 56, kBorder);
}

void DrawFooter(std::string_view prompt) {
  const Rectangle panel = MainPanel();
  const int separatorY = static_cast<int>(panel.y + panel.height) - 48;
  DrawLine(static_cast<int>(panel.x) + 20, separatorY,
           static_cast<int>(panel.x + panel.width) - 20, separatorY, kBorder);
  DrawTextView(prompt, static_cast<int>(panel.x) + 26, separatorY + 16,
               14, kMuted);
}

}  // namespace

std::optional<MenuAction> MainMenu::Update() {
  // Return an action only when the user activates an option; otherwise the
  // caller keeps displaying the menu.
  if (IsKeyPressed(KEY_ESCAPE)) {
    return MenuAction::Exit;
  }

  // Wrap around at either end so keyboard navigation never gets stuck.
  if (IsKeyPressed(KEY_UP)) {
    selected_ = (selected_ + static_cast<int>(kMenuActions.size()) - 1) %
                static_cast<int>(kMenuActions.size());
  }
  if (IsKeyPressed(KEY_DOWN)) {
    selected_ = (selected_ + 1) % static_cast<int>(kMenuActions.size());
  }

  // Hovering selects a button, and clicking it activates that selection.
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
  DrawTextView("SELECT A MODE", static_cast<int>(panel.x) + 30,
               static_cast<int>(panel.y) + 82, 16, kAmber);

  const Vector2 mouse = GetMousePosition();
  for (std::size_t index = 0; index < kMenuLabels.size(); ++index) {
    const Rectangle button = MenuButton(static_cast<int>(index));
    const bool hovered = CheckCollisionPointRec(mouse, button);
    const bool selected = static_cast<int>(index) == selected_ || hovered;

    DrawRectangleRec(button, selected ? kRowSelected : kRow);
    DrawRectangleLinesEx(button, 1.0F, selected ? kPhosphor : kBorder);

    DrawTextView(selected ? ">" : " ", static_cast<int>(button.x) + 14,
                 static_cast<int>(button.y) + 15, 20, kPhosphor);
    DrawTextView(kMenuLabels[index], static_cast<int>(button.x) + 42,
                 static_cast<int>(button.y) + 15, 20, selected ? kText : kMuted);
    DrawRightAlignedText(kMenuHints[index],
                         static_cast<int>(button.x + button.width) - 14,
                         static_cast<int>(button.y) + 17, 14, kMuted);
  }

  DrawFooter("UP/DOWN  NAVIGATE     ENTER  SELECT     ESC  EXIT");
}

// These screens confirm the menu selection. The actual game, AI viewer, and
// training flow are not connected yet.
void DrawModeScreen(MenuAction action) {
  std::string_view title;
  std::string_view message;
  switch (action) {
    case MenuAction::Play:
      title = "Play Snake";
      message = "Human gameplay will be connected after the game engine is implemented.";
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
  DrawTextView(title, static_cast<int>(panel.x) + 32,
               static_cast<int>(panel.y) + 92, 26, kPhosphor);
  DrawTextView("STATUS: NOT IMPLEMENTED", static_cast<int>(panel.x) + 32,
               static_cast<int>(panel.y) + 148, 16, kAmber);
  DrawTextView(message, static_cast<int>(panel.x) + 32,
               static_cast<int>(panel.y) + 190, 18, kText);
  DrawFooter("ESC / BACKSPACE  RETURN TO MENU");
}

}  // namespace snake::ui
