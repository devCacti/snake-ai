#pragma once

namespace snake::ui {

// Human-play options edited before a game is created.
struct PlaySettings {
  // Settings UI constrains each board dimension to [8, 40].
  int width = 10;
  int height = 10;
  bool obstaclesEnabled = false;
  // Requested density; map validation can produce fewer obstacles.
  int obstacleDensityPercent = 10;
  // Controls the interval between game steps.
  int stepsPerSecond = 8;
};

// Result of interacting with the settings page; Preview and Back change screens.
enum class SettingsAction {
  None,
  Preview,
  Back,
};

class SettingsScreen {
 public:
  // Update settings from keyboard/mouse input and report requested navigation.
  SettingsAction Update(PlaySettings& settings);

  // Draw current settings and selection without changing them.
  void Draw(const PlaySettings& settings) const;

 private:
  // Row index for keyboard navigation; row order is defined in settings_screen.cpp.
  int selected_ = 0;
};

}  // namespace snake::ui
