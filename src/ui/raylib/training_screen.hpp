#pragma once

#include <string>

#include "snake/training/training.hpp"

namespace snake::ui {

enum class TrainingSettingsAction {
  None,
  Start,
  Back,
};

class TrainingSettingsScreen {
 public:
  TrainingSettingsAction Update(snake::training::TrainingConfig& config,
                                std::string& error);
  void Draw(const snake::training::TrainingConfig& config,
            const std::string& error) const;

 private:
  int page_ = 0;
  int selected_ = 0;
  int firstVisibleRow_ = 0;
  bool editingModelName_ = false;
};

enum class TrainingProgressAction {
  None,
  Back,
  WatchBest,
  WatchLatest,
};

class TrainingProgressScreen {
 public:
  TrainingProgressAction Update(snake::training::TrainingSession& session);
  void Draw(const snake::training::TrainingConfig& config,
            const snake::training::Progress& progress) const;
};

}  // namespace snake::ui
