#pragma once

namespace snake::ui {

struct PlaySettings {
  int width = 10;
  int height = 10;
  bool obstaclesEnabled = false;
  int obstacleDensityPercent = 10;
  int stepsPerSecond = 8;
};

enum class SettingsAction {
  None,
  Preview,
  Back,
};

class SettingsScreen {
 public:
  SettingsAction Update(PlaySettings& settings);
  void Draw(const PlaySettings& settings) const;

 private:
  int selected_ = 0;
};

}  // namespace snake::ui
