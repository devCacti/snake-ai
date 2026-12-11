#include "settings_screen.hpp"

#include <algorithm>
#include <array>

#include "raylib.h"

namespace snake::ui {
namespace {

// Row indices are shared by drawing, keyboard navigation, and mouse hit tests.
constexpr int kSettingCount = 5;
constexpr int kPreviewRow = 5;
constexpr int kBackRow = 6;
constexpr int kRowCount = 7;

// Match the menu and game screen's subdued terminal palette.
constexpr Color kBackground{13, 17, 14, 255};
constexpr Color kFrame{20, 26, 21, 255};
constexpr Color kRow{25, 33, 26, 255};
constexpr Color kRowSelected{34, 47, 35, 255};
constexpr Color kBorder{64, 83, 63, 255};
constexpr Color kPhosphor{173, 205, 143, 255};
constexpr Color kText{216, 225, 203, 255};
constexpr Color kMuted{139, 151, 129, 255};
constexpr Color kAmber{208, 166, 99, 255};

constexpr std::array<const char*, kSettingCount> kLabels{
    "BOARD WIDTH",
    "BOARD HEIGHT",
    "OBSTACLES",
    "OBSTACLE DENSITY TARGET",
    "GAME SPEED",
};

Rectangle Panel() {
  // Keep the frame centered and capped to the window so it scales without
  // stretching controls across very large displays.
  const float width = std::min(760.0F, static_cast<float>(GetScreenWidth()) - 64.0F);
  const float height = std::min(560.0F, static_cast<float>(GetScreenHeight()) - 48.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width, height};
}

Rectangle Row(int index) {
  const Rectangle panel = Panel();
  // All settings rows use the same height and vertical spacing.
  return {panel.x + 28.0F, panel.y + 104.0F + static_cast<float>(index) * 54.0F,
          panel.width - 56.0F, 44.0F};
}

Rectangle ValueButton(int index, bool increase) {
  const Rectangle row = Row(index);
  // Place decrement/increment controls at the right edge of a value row.
  const float x = increase ? row.x + row.width - 54.0F : row.x + row.width - 98.0F;
  return {x, row.y + 7.0F, 34.0F, 30.0F};
}

void DrawRightText(const char* text, int right, int y, int fontSize, Color color) {
  DrawText(text, right - MeasureText(text, fontSize), y, fontSize, color);
}

void Adjust(PlaySettings& settings, int row, int direction) {
  // direction is -1 or +1 from keyboard arrows or the matching mouse button.
  // Clamp values here so every input path obeys the same settings limits.
  switch (row) {
    case 0:
      settings.width = std::clamp(settings.width + direction, 8, 40);
      break;
    case 1:
      settings.height = std::clamp(settings.height + direction, 8, 40);
      break;
    case 3:
      settings.obstacleDensityPercent =
          std::clamp(settings.obstacleDensityPercent + direction * 5, 0, 30);
      break;
    case 4:
      settings.stepsPerSecond =
          std::clamp(settings.stepsPerSecond + direction, 3, 20);
      break;
    default:
      break;
  }
}

void DrawSettingsValue(const PlaySettings& settings, int row) {
  const Rectangle bounds = Row(row);
  const int valueRight = static_cast<int>(bounds.x + bounds.width) - 112;
  if (row == 2) {
    const char* value = settings.obstaclesEnabled ? "ON" : "OFF";
    DrawRightText(value, valueRight, static_cast<int>(bounds.y) + 13, 18,
                  settings.obstaclesEnabled ? kPhosphor : kMuted);
    return;
  }

  const char* value = "";
  // TextFormat uses raylib's temporary formatting buffer; DrawText consumes it
  // immediately, so this avoids allocating a new std::string every frame.
  switch (row) {
    case 0:
      value = TextFormat("%d CELLS", settings.width);
      break;
    case 1:
      value = TextFormat("%d CELLS", settings.height);
      break;
    case 3:
      value = TextFormat("%d%%", settings.obstacleDensityPercent);
      break;
    case 4:
      value = TextFormat("%d STEPS/SEC", settings.stepsPerSecond);
      break;
    default:
      return;
  }

  DrawRightText(value, valueRight, static_cast<int>(bounds.y) + 13, 18, kText);
  const Rectangle decrement = ValueButton(row, false);
  const Rectangle increment = ValueButton(row, true);
  DrawRectangleRec(decrement, kRow);
  DrawRectangleLinesEx(decrement, 1.0F, kBorder);
  DrawText("-", static_cast<int>(decrement.x) + 13,
           static_cast<int>(decrement.y) + 5, 18, kPhosphor);
  DrawRectangleRec(increment, kRow);
  DrawRectangleLinesEx(increment, 1.0F, kBorder);
  DrawText("+", static_cast<int>(increment.x) + 11,
           static_cast<int>(increment.y) + 5, 18, kPhosphor);
}

}  // namespace

SettingsAction SettingsScreen::Update(PlaySettings& settings) {
  // Escape is a navigation command here; the app shell consumes the key until
  // release before forwarding input to the newly selected screen.
  if (IsKeyPressed(KEY_ESCAPE)) {
    return SettingsAction::Back;
  }

  if (IsKeyPressed(KEY_UP)) {
    selected_ = (selected_ + kRowCount - 1) % kRowCount;
  }
  if (IsKeyPressed(KEY_DOWN)) {
    selected_ = (selected_ + 1) % kRowCount;
  }
  // Left/right adjust the selected value; on the obstacle row they set its
  // toggle explicitly so repeated presses remain predictable.
  if (IsKeyPressed(KEY_LEFT)) {
    if (selected_ == 2) {
      settings.obstaclesEnabled = false;
    } else {
      Adjust(settings, selected_, -1);
    }
  }
  if (IsKeyPressed(KEY_RIGHT)) {
    if (selected_ == 2) {
      settings.obstaclesEnabled = true;
    } else {
      Adjust(settings, selected_, 1);
    }
  }
  if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_SPACE)) {
    if (selected_ == 2) {
      settings.obstaclesEnabled = !settings.obstaclesEnabled;
    } else if (selected_ == kPreviewRow) {
      return SettingsAction::Preview;
    } else if (selected_ == kBackRow) {
      return SettingsAction::Back;
    }
  }

  // Mouse hover selects a row; clicking a value's +/- control adjusts it,
  // while clicking Preview or Back requests navigation.
  const Vector2 mouse = GetMousePosition();
  for (int row = 0; row < kRowCount; ++row) {
    const Rectangle bounds = Row(row);
    if (!CheckCollisionPointRec(mouse, bounds)) {
      continue;
    }
    selected_ = row;
    if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      continue;
    }
    if (row == kPreviewRow) {
      return SettingsAction::Preview;
    }
    if (row == kBackRow) {
      return SettingsAction::Back;
    }
    if (row == 2 && CheckCollisionPointRec(mouse, bounds)) {
      settings.obstaclesEnabled = !settings.obstaclesEnabled;
    } else if (row < kSettingCount &&
               CheckCollisionPointRec(mouse, ValueButton(row, false))) {
      Adjust(settings, row, -1);
    } else if (row < kSettingCount &&
               CheckCollisionPointRec(mouse, ValueButton(row, true))) {
      Adjust(settings, row, 1);
    }
  }

  return SettingsAction::None;
}

void SettingsScreen::Draw(const PlaySettings& settings) const {
  const Rectangle panel = Panel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);
  DrawText("SNAKE-AI / GAME SETUP", static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y) + 20, 20, kPhosphor);
  DrawRightText("PLAYER SETTINGS",
                static_cast<int>(panel.x + panel.width) - 26,
                static_cast<int>(panel.y) + 22, 16, kMuted);
  DrawLine(static_cast<int>(panel.x) + 20, static_cast<int>(panel.y) + 56,
           static_cast<int>(panel.x + panel.width) - 20,
           static_cast<int>(panel.y) + 56, kBorder);

  // Hover and keyboard selection share one highlight, keeping focus visible
  // whichever input method the user chooses.
  const Vector2 mouse = GetMousePosition();
  for (int row = 0; row < kRowCount; ++row) {
    const Rectangle bounds = Row(row);
    const bool hovered = CheckCollisionPointRec(mouse, bounds);
    const bool selected = row == selected_ || hovered;
    DrawRectangleRec(bounds, selected ? kRowSelected : kFrame);
    DrawRectangleLinesEx(bounds, 1.0F, selected ? kPhosphor : kBorder);
    DrawText(selected ? ">" : " ", static_cast<int>(bounds.x) + 12,
             static_cast<int>(bounds.y) + 12, 18, kPhosphor);

    if (row < kSettingCount) {
      DrawText(kLabels[static_cast<std::size_t>(row)],
               static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 13, 17, selected ? kText : kMuted);
      DrawSettingsValue(settings, row);
    } else if (row == kPreviewRow) {
      DrawText("PREVIEW BOARD", static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 13, 17, kText);
    } else {
      DrawText("BACK TO MENU", static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 13, 17, kMuted);
    }
  }

  const int separatorY = static_cast<int>(panel.y + panel.height) - 48;
  DrawLine(static_cast<int>(panel.x) + 20, separatorY,
           static_cast<int>(panel.x + panel.width) - 20, separatorY, kBorder);
  DrawText("UP/DOWN SELECT   LEFT/RIGHT CHANGE   ENTER OPEN   ESC BACK",
           static_cast<int>(panel.x) + 26, separatorY + 16, 13, kAmber);
}

}  // namespace snake::ui
