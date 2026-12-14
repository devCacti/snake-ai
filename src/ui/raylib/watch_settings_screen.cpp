#include "watch_settings_screen.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <exception>
#include <string>

#include "raylib.h"

namespace snake::ui {
namespace {

constexpr int kSettingCount = 6;
constexpr int kWidthRow = 0;
constexpr int kHeightRow = 1;
constexpr int kObstaclesRow = 2;
constexpr int kDensityRow = 3;
constexpr int kSeedRow = 4;
constexpr int kSpeedRow = 5;
constexpr int kStartRow = 6;
constexpr int kDefaultsRow = 7;
constexpr int kBackRow = 8;
constexpr int kRowCount = 9;

// Match the terminal palette used by SettingsScreen and WatchScreen.
constexpr Color kBackground{13, 17, 14, 255};
constexpr Color kFrame{20, 26, 21, 255};
constexpr Color kRow{25, 33, 26, 255};
constexpr Color kRowSelected{34, 47, 35, 255};
constexpr Color kBorder{64, 83, 63, 255};
constexpr Color kPhosphor{173, 205, 143, 255};
constexpr Color kText{216, 225, 203, 255};
constexpr Color kMuted{139, 151, 129, 255};
constexpr Color kAmber{208, 166, 99, 255};
constexpr Color kError{224, 120, 98, 255};

constexpr std::array<const char*, kSettingCount> kLabels{
    "BOARD WIDTH",
    "BOARD HEIGHT",
    "OBSTACLES",
    "OBSTACLE DENSITY TARGET",
    "MAP SEED",
    "START SPEED",
};

Rectangle Panel() {
  const float width =
      std::min(820.0F, static_cast<float>(GetScreenWidth()) - 48.0F);
  const float height =
      std::min(650.0F, static_cast<float>(GetScreenHeight()) - 32.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width,
          height};
}

Rectangle Row(int index) {
  const Rectangle panel = Panel();
  return {panel.x + 28.0F,
          panel.y + 114.0F + static_cast<float>(index) * 48.0F,
          panel.width - 56.0F, 40.0F};
}

Rectangle ValueButton(int index, bool increase) {
  const Rectangle row = Row(index);
  const float x =
      increase ? row.x + row.width - 54.0F : row.x + row.width - 98.0F;
  return {x, row.y + 5.0F, 34.0F, 30.0F};
}

void DrawRightText(const char* text, int right, int y, int fontSize,
                   Color color) {
  DrawText(text, right - MeasureText(text, fontSize), y, fontSize, color);
}

void DrawStepperButtons(int row) {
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

void WatchSettingsScreen::configure(
    const snake::training::ModelRunInfo& run,
    snake::training::CheckpointKind checkpoint,
    int stepsPerSecond) {
  run_ = run;
  checkpoint_ = checkpoint;
  initialStepsPerSecond_ = std::clamp(stepsPerSecond, 1, 30);
  selected_ = 0;
  editingSeed_ = false;
  seedBuffer_.clear();
}

void WatchSettingsScreen::applyRunDefaults(WatchSettings& settings) const {
  settings.width = std::clamp(run_.boardWidth, 8, 40);
  settings.height = std::clamp(run_.boardHeight, 8, 40);
  settings.obstacleDensityPercent =
      std::clamp(run_.obstacleDensityPercent, 0, 30);
  settings.obstaclesEnabled = settings.obstacleDensityPercent > 0;
  settings.fixedSeed.reset();
  settings.stepsPerSecond = initialStepsPerSecond_;
}

void WatchSettingsScreen::adjust(WatchSettings& settings,
                                 int row,
                                 int direction) {
  switch (row) {
    case kWidthRow:
      settings.width = std::clamp(settings.width + direction, 8, 40);
      break;
    case kHeightRow:
      settings.height = std::clamp(settings.height + direction, 8, 40);
      break;
    case kDensityRow:
      settings.obstacleDensityPercent =
          std::clamp(settings.obstacleDensityPercent + direction * 5, 0, 30);
      break;
    case kSeedRow:
      if (!settings.fixedSeed.has_value()) {
        if (direction > 0) {
          settings.fixedSeed = 1;
        }
      } else if (direction < 0 && *settings.fixedSeed <= 1) {
        settings.fixedSeed.reset();
      } else if (direction < 0) {
        --(*settings.fixedSeed);
      } else if (*settings.fixedSeed < UINT64_MAX) {
        ++(*settings.fixedSeed);
      }
      break;
    case kSpeedRow:
      settings.stepsPerSecond =
          std::clamp(settings.stepsPerSecond + direction, 1, 30);
      break;
    default:
      break;
  }
}

void WatchSettingsScreen::updateSeedEditor(WatchSettings& settings) {
  if (IsKeyPressed(KEY_ESCAPE)) {
    editingSeed_ = false;
    seedBuffer_.clear();
    return;
  }
  if (IsKeyPressed(KEY_BACKSPACE) && !seedBuffer_.empty()) {
    seedBuffer_.pop_back();
  }
  for (int character = GetCharPressed(); character > 0;
       character = GetCharPressed()) {
    if (std::isdigit(static_cast<unsigned char>(character)) &&
        seedBuffer_.size() < 19) {
      seedBuffer_.push_back(static_cast<char>(character));
    }
  }
  if (IsKeyPressed(KEY_ENTER)) {
    if (seedBuffer_.empty()) {
      settings.fixedSeed.reset();
    } else {
      try {
        settings.fixedSeed = std::stoull(seedBuffer_);
      } catch (const std::exception&) {
        // Ignore overflow and keep the previous seed value.
      }
    }
    editingSeed_ = false;
    seedBuffer_.clear();
  }
}

WatchSettingsAction WatchSettingsScreen::Update(WatchSettings& settings) {
  if (editingSeed_) {
    updateSeedEditor(settings);
    return WatchSettingsAction::None;
  }

  if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
    return WatchSettingsAction::Back;
  }
  if (IsKeyPressed(KEY_UP)) {
    selected_ = (selected_ + kRowCount - 1) % kRowCount;
  }
  if (IsKeyPressed(KEY_DOWN)) {
    selected_ = (selected_ + 1) % kRowCount;
  }
  if (IsKeyPressed(KEY_LEFT)) {
    if (selected_ == kObstaclesRow) {
      settings.obstaclesEnabled = false;
    } else {
      adjust(settings, selected_, -1);
    }
  }
  if (IsKeyPressed(KEY_RIGHT)) {
    if (selected_ == kObstaclesRow) {
      settings.obstaclesEnabled = true;
    } else {
      adjust(settings, selected_, 1);
    }
  }
  if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_SPACE)) {
    if (selected_ == kObstaclesRow) {
      settings.obstaclesEnabled = !settings.obstaclesEnabled;
    } else if (selected_ == kSeedRow) {
      seedBuffer_ = settings.fixedSeed.has_value()
                        ? std::to_string(*settings.fixedSeed)
                        : std::string{};
      editingSeed_ = true;
    } else if (selected_ == kStartRow) {
      return WatchSettingsAction::Start;
    } else if (selected_ == kDefaultsRow) {
      applyRunDefaults(settings);
    } else if (selected_ == kBackRow) {
      return WatchSettingsAction::Back;
    }
  }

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
    if (row == kStartRow) {
      return WatchSettingsAction::Start;
    }
    if (row == kDefaultsRow) {
      applyRunDefaults(settings);
      return WatchSettingsAction::None;
    }
    if (row == kBackRow) {
      return WatchSettingsAction::Back;
    }
    if (row == kObstaclesRow) {
      settings.obstaclesEnabled = !settings.obstaclesEnabled;
    } else if (row < kSettingCount &&
               CheckCollisionPointRec(mouse, ValueButton(row, false))) {
      adjust(settings, row, -1);
    } else if (row < kSettingCount &&
               CheckCollisionPointRec(mouse, ValueButton(row, true))) {
      adjust(settings, row, 1);
    } else if (row == kSeedRow) {
      seedBuffer_ = settings.fixedSeed.has_value()
                        ? std::to_string(*settings.fixedSeed)
                        : std::string{};
      editingSeed_ = true;
    }
  }

  return WatchSettingsAction::None;
}

void WatchSettingsScreen::Draw(const WatchSettings& settings,
                               const std::string& error) const {
  const Rectangle panel = Panel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);

  DrawText("SNAKE-AI / WATCH SETUP", static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y) + 18, 20, kPhosphor);
  const bool best = checkpoint_ == snake::training::CheckpointKind::Best;
  DrawRightText(best ? "BEST CHECKPOINT" : "LATEST CHECKPOINT",
                static_cast<int>(panel.x + panel.width) - 26,
                static_cast<int>(panel.y) + 20, 15, kAmber);

  DrawText(TextFormat("%s   //   TRAINED %dx%d   OBSTACLES %d%%",
                      run_.displayName.c_str(), run_.boardWidth,
                      run_.boardHeight, run_.obstacleDensityPercent),
           static_cast<int>(panel.x) + 26, static_cast<int>(panel.y) + 52, 13,
           kMuted);

  DrawLine(static_cast<int>(panel.x) + 20, static_cast<int>(panel.y) + 80,
           static_cast<int>(panel.x + panel.width) - 20,
           static_cast<int>(panel.y) + 80, kBorder);

  const Vector2 mouse = GetMousePosition();
  for (int row = 0; row < kRowCount; ++row) {
    const Rectangle bounds = Row(row);
    const bool hovered = !editingSeed_ && CheckCollisionPointRec(mouse, bounds);
    const bool selected = row == selected_ || hovered;
    DrawRectangleRec(bounds, selected ? kRowSelected : kFrame);
    DrawRectangleLinesEx(bounds, 1.0F, selected ? kPhosphor : kBorder);
    DrawText(selected ? ">" : " ", static_cast<int>(bounds.x) + 12,
             static_cast<int>(bounds.y) + 11, 18, kPhosphor);

    if (row < kSettingCount) {
      DrawText(kLabels[static_cast<std::size_t>(row)],
               static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 12, 16, selected ? kText : kMuted);

      const int valueRight = static_cast<int>(bounds.x + bounds.width) - 112;
      if (row == kObstaclesRow) {
        const char* value = settings.obstaclesEnabled ? "ON" : "OFF";
        DrawRightText(value, valueRight, static_cast<int>(bounds.y) + 12, 17,
                      settings.obstaclesEnabled ? kPhosphor : kMuted);
      } else if (row == kSeedRow) {
        const std::string display =
            editingSeed_
                ? (seedBuffer_.empty() ? "AUTO_" : seedBuffer_ + "_")
                : (settings.fixedSeed.has_value()
                       ? std::to_string(*settings.fixedSeed)
                       : "AUTO");
        DrawRightText(display.c_str(), valueRight,
                      static_cast<int>(bounds.y) + 12, 17,
                      editingSeed_ || settings.fixedSeed.has_value()
                          ? kPhosphor
                          : kMuted);
        DrawStepperButtons(row);
      } else {
        const char* value = "";
        switch (row) {
          case kWidthRow:
            value = TextFormat("%d CELLS", settings.width);
            break;
          case kHeightRow:
            value = TextFormat("%d CELLS", settings.height);
            break;
          case kDensityRow:
            value = TextFormat("%d%%", settings.obstacleDensityPercent);
            break;
          case kSpeedRow:
            value = TextFormat("%d STEPS/SEC", settings.stepsPerSecond);
            break;
          default:
            break;
        }
        const Color valueColor =
            (row == kDensityRow && !settings.obstaclesEnabled) ? kMuted : kText;
        DrawRightText(value, valueRight, static_cast<int>(bounds.y) + 12, 17,
                      valueColor);
        DrawStepperButtons(row);
      }
    } else if (row == kStartRow) {
      DrawText("WATCH AI", static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 12, 16, kPhosphor);
    } else if (row == kDefaultsRow) {
      DrawText("RESET TO RUN DEFAULTS", static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 12, 16, kText);
    } else {
      DrawText("BACK TO MODELS", static_cast<int>(bounds.x) + 38,
               static_cast<int>(bounds.y) + 12, 16, kMuted);
    }
  }

  const int separatorY = static_cast<int>(panel.y + panel.height) - 52;
  if (!error.empty()) {
    DrawText(error.c_str(), static_cast<int>(panel.x) + 26, separatorY - 22, 12,
             kError);
  }
  DrawLine(static_cast<int>(panel.x) + 20, separatorY,
           static_cast<int>(panel.x + panel.width) - 20, separatorY, kBorder);
  DrawText(editingSeed_
               ? "TYPE DIGITS   EMPTY = AUTO   ENTER SAVE   ESC CANCEL"
               : "UP/DOWN SELECT   LEFT/RIGHT CHANGE   ENTER EDIT SEED / OPEN   ESC BACK",
           static_cast<int>(panel.x) + 26, separatorY + 18, 12, kAmber);
}

}  // namespace snake::ui
