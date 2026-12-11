#pragma once

#include <string>
#include <vector>

#include "snake/training/run_catalog.hpp"

namespace snake::ui {

enum class WatchScreenActionKind {
  None,
  Back,
  WatchCheckpoint,
};

struct WatchScreenAction {
  WatchScreenActionKind kind = WatchScreenActionKind::None;
  snake::training::ModelRunInfo run;
  snake::training::CheckpointKind checkpoint =
      snake::training::CheckpointKind::Best;
};

class WatchScreen {
 public:
  WatchScreenAction Update();
  void Draw() const;
  void setError(std::string error);

 private:
  void refresh();
  void selectRun(int index);
  void loadAnalytics();
  WatchScreenAction watch(snake::training::CheckpointKind checkpoint);

  std::vector<snake::training::ModelRunInfo> runs_;
  snake::training::RunAnalytics analytics_;
  int selectedRun_ = 0;
  int firstVisibleRun_ = 0;
  int selectedTab_ = 0;
  int selectedChart_ = 0;
  bool initialized_ = false;
  bool analyticsLoaded_ = false;
  std::string error_;
};

}  // namespace snake::ui
