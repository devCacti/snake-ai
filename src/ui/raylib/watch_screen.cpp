#include "watch_screen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <string>
#include <utility>

#include "raylib.h"

namespace snake::ui {
namespace {

constexpr int kVisibleRuns = 7;
constexpr float kRunRowHeight = 50.0F;
constexpr float kRunRowPitch = 56.0F;
constexpr std::array<const char*, 2> kTabs{"MODELS", "TRAINING STATS"};
constexpr std::array<const char*, 6> kChartNames{
    "SCORE", "WIN RATE", "FILL SHARE", "REWARD", "THROUGHPUT",
    "LEARNING RATE"};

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
constexpr Color kEvalLine{208, 166, 99, 255};

Rectangle Panel() {
  const float width =
      std::min(1120.0F, static_cast<float>(GetScreenWidth()) - 32.0F);
  const float height =
      std::min(720.0F, static_cast<float>(GetScreenHeight()) - 32.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width,
          height};
}

Rectangle TabBounds(int index) {
  const Rectangle panel = Panel();
  return {panel.x + 22.0F + static_cast<float>(index) * 170.0F,
          panel.y + 61.0F, 160.0F, 28.0F};
}

Rectangle RunRow(int visibleIndex) {
  const Rectangle panel = Panel();
  return {panel.x + 22.0F,
          panel.y + 105.0F + static_cast<float>(visibleIndex) * kRunRowPitch,
          310.0F, kRunRowHeight};
}

Rectangle ModelButton(int index) {
  const Rectangle panel = Panel();
  return {panel.x + 356.0F + static_cast<float>(index) * 210.0F,
          panel.y + panel.height - 98.0F, 196.0F, 38.0F};
}

Rectangle ChartBounds() {
  const Rectangle panel = Panel();
  return {panel.x + 354.0F, panel.y + 145.0F, panel.width - 382.0F, 310.0F};
}

void DrawRightText(const char* text, int right, int y, int fontSize,
                   Color color) {
  DrawText(text, right - MeasureText(text, fontSize), y, fontSize, color);
}

void DrawFrame(const char* status) {
  const Rectangle panel = Panel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);
  DrawText("SNAKE-AI / WATCH AI", static_cast<int>(panel.x) + 22,
           static_cast<int>(panel.y) + 18, 19, kPhosphor);
  DrawRightText(status, static_cast<int>(panel.x + panel.width) - 22,
                static_cast<int>(panel.y) + 20, 14, kMuted);
  DrawLine(static_cast<int>(panel.x) + 18, static_cast<int>(panel.y) + 52,
           static_cast<int>(panel.x + panel.width) - 18,
           static_cast<int>(panel.y) + 52, kBorder);
}

double ChartValue(const snake::training::MetricSample& sample, int chart,
                  bool evaluation) {
  switch (chart) {
    case 0:
      return evaluation ? sample.evaluationAverageScore
                        : sample.recentAverageScore;
    case 1:
      return (evaluation ? sample.evaluationWinRate : sample.recentWinRate) *
             100.0;
    case 2:
      return (evaluation ? sample.evaluationFillShare : sample.recentFillShare) *
             100.0;
    case 3:
      return sample.recentAverageReward;
    case 4:
      return sample.stepsPerSecond;
    case 5:
      return sample.learningRate;
    default:
      return 0.0;
  }
}

void DrawSeries(const std::vector<snake::training::MetricSample>& samples,
                Rectangle plot, int chart, bool evaluation, double minimum,
                double maximum, Color color) {
  if (samples.empty()) {
    return;
  }
  const double range = maximum - minimum;
  const float width = plot.width - 2.0F;
  const float height = plot.height - 2.0F;
  if (samples.size() == 1) {
    const double value =
        (ChartValue(samples.front(), chart, evaluation) - minimum) / range;
    DrawCircle(static_cast<int>(plot.x + plot.width / 2.0F),
               static_cast<int>(plot.y + 1.0F +
                                height * (1.0F - static_cast<float>(value))),
               3.0F, color);
    return;
  }
  for (std::size_t index = 1; index < samples.size(); ++index) {
    const double previous =
        (ChartValue(samples[index - 1], chart, evaluation) - minimum) / range;
    const double current =
        (ChartValue(samples[index], chart, evaluation) - minimum) / range;
    const float x1 = plot.x + 1.0F +
                     width * static_cast<float>(index - 1) /
                         static_cast<float>(samples.size() - 1);
    const float x2 = plot.x + 1.0F +
                     width * static_cast<float>(index) /
                         static_cast<float>(samples.size() - 1);
    const float y1 = plot.y + 1.0F + height *
                                        (1.0F - static_cast<float>(previous));
    const float y2 = plot.y + 1.0F + height *
                                        (1.0F - static_cast<float>(current));
    DrawLineEx({x1, y1}, {x2, y2}, 2.0F, color);
  }
}

void DrawChart(const snake::training::RunAnalytics& analytics, int chart) {
  const Rectangle bounds = ChartBounds();
  DrawText(kChartNames[static_cast<std::size_t>(chart)],
           static_cast<int>(bounds.x), static_cast<int>(bounds.y) - 24, 15,
           kAmber);
  DrawRightText("LEFT / RIGHT CHANGE GRAPH",
                static_cast<int>(bounds.x + bounds.width),
                static_cast<int>(bounds.y) - 24, 12, kMuted);

  Rectangle plot{bounds.x + 45.0F, bounds.y + 10.0F, bounds.width - 52.0F,
                 bounds.height - 34.0F};
  DrawRectangleRec(plot, kBackground);
  DrawRectangleLinesEx(plot, 1.0F, kBorder);
  if (analytics.metrics.empty()) {
    DrawText("NO METRIC DATA", static_cast<int>(plot.x) + 16,
             static_cast<int>(plot.y) + 20, 14, kMuted);
    return;
  }

  double minimum = ChartValue(analytics.metrics.front(), chart, false);
  double maximum = minimum;
  for (const auto& sample : analytics.metrics) {
    minimum = std::min(minimum, ChartValue(sample, chart, false));
    maximum = std::max(maximum, ChartValue(sample, chart, false));
    if (chart <= 2) {
      minimum = std::min(minimum, ChartValue(sample, chart, true));
      maximum = std::max(maximum, ChartValue(sample, chart, true));
    }
  }
  if (chart == 1 || chart == 2) {
    minimum = std::max(0.0, std::floor(minimum / 10.0) * 10.0);
    maximum = std::min(100.0, std::ceil(maximum / 10.0) * 10.0);
  } else {
    const double margin = std::max(1.0, (maximum - minimum) * 0.08);
    minimum = std::max(0.0, minimum - margin);
    maximum += margin;
  }
  if (maximum <= minimum) {
    maximum = minimum + 1.0;
  }
  const std::string units = chart == 1 || chart == 2 ? "%" : "";
  DrawRightText(TextFormat("%.1f%s", maximum, units.c_str()),
                static_cast<int>(bounds.x) + 38,
                static_cast<int>(plot.y) + 3, 10, kMuted);
  DrawRightText(TextFormat("%.1f%s", minimum, units.c_str()),
                static_cast<int>(bounds.x) + 38,
                static_cast<int>(plot.y + plot.height) - 10, 10, kMuted);
  for (int line = 1; line < 4; ++line) {
    const float y = plot.y + plot.height * static_cast<float>(line) / 4.0F;
    DrawLine(static_cast<int>(plot.x) + 1, static_cast<int>(y),
             static_cast<int>(plot.x + plot.width) - 1,
             static_cast<int>(y), kBorder);
  }
  DrawSeries(analytics.metrics, plot, chart, false, minimum, maximum,
             kPhosphor);
  if (chart <= 2) {
    DrawSeries(analytics.metrics, plot, chart, true, minimum, maximum,
               kEvalLine);
  }

  const double latestTraining =
      ChartValue(analytics.metrics.back(), chart, false);
  const double latestEvaluation = chart <= 2
                                      ? ChartValue(analytics.metrics.back(),
                                                   chart, true)
                                      : 0.0;
  DrawText(TextFormat("UPDATE %llu", static_cast<unsigned long long>(
                                         analytics.metrics.front().iteration)),
           static_cast<int>(plot.x), static_cast<int>(plot.y + plot.height) + 5,
           11, kMuted);
  DrawRightText(TextFormat("UPDATE %llu", static_cast<unsigned long long>(
                                              analytics.metrics.back().iteration)),
                static_cast<int>(plot.x + plot.width),
                static_cast<int>(plot.y + plot.height) + 5, 11, kMuted);
  DrawText(TextFormat("TRAIN %.1f%s", latestTraining, units.c_str()),
           static_cast<int>(bounds.x), static_cast<int>(bounds.y + bounds.height) + 4,
           12, kPhosphor);
  if (chart <= 2) {
    DrawText(TextFormat("EVAL %.1f%s", latestEvaluation, units.c_str()),
             static_cast<int>(bounds.x) + 140,
             static_cast<int>(bounds.y + bounds.height) + 4, 12, kEvalLine);
  }
}

}  // namespace

void WatchScreen::refresh() {
  try {
    const std::string selectedId =
        runs_.empty() || selectedRun_ >= static_cast<int>(runs_.size())
            ? std::string{}
            : runs_[static_cast<std::size_t>(selectedRun_)].modelName + "/" +
                  runs_[static_cast<std::size_t>(selectedRun_)].runId;
    runs_ = snake::training::discoverModelRuns();
    selectedRun_ = 0;
    for (std::size_t index = 0; index < runs_.size(); ++index) {
      if (runs_[index].modelName + "/" + runs_[index].runId == selectedId) {
        selectedRun_ = static_cast<int>(index);
        break;
      }
    }
    firstVisibleRun_ = std::clamp(
        selectedRun_ - kVisibleRuns + 1, 0,
        std::max(0, static_cast<int>(runs_.size()) - kVisibleRuns));
    analyticsLoaded_ = false;
    error_.clear();
    initialized_ = true;
  } catch (const std::exception& exception) {
    error_ = exception.what();
    initialized_ = true;
  }
}

void WatchScreen::selectRun(int index) {
  if (runs_.empty()) {
    selectedRun_ = 0;
    return;
  }
  selectedRun_ = std::clamp(index, 0, static_cast<int>(runs_.size()) - 1);
  firstVisibleRun_ =
      std::clamp(firstVisibleRun_, 0,
                 std::max(0, static_cast<int>(runs_.size()) - kVisibleRuns));
  if (selectedRun_ < firstVisibleRun_) {
    firstVisibleRun_ = selectedRun_;
  } else if (selectedRun_ >= firstVisibleRun_ + kVisibleRuns) {
    firstVisibleRun_ = selectedRun_ - kVisibleRuns + 1;
  }
  analyticsLoaded_ = false;
  error_.clear();
}

void WatchScreen::loadAnalytics() {
  if (analyticsLoaded_ || runs_.empty()) {
    return;
  }
  try {
    analytics_ = snake::training::loadRunAnalytics(
        runs_[static_cast<std::size_t>(selectedRun_)]);
    error_.clear();
  } catch (const std::exception& exception) {
    error_ = exception.what();
    analytics_ = {};
  }
  analyticsLoaded_ = true;
}

WatchScreenAction WatchScreen::watch(
    snake::training::CheckpointKind checkpoint) {
  if (runs_.empty()) {
    error_ = "No saved model runs found. Train a model first.";
    return {};
  }
  try {
    const auto& run = runs_[static_cast<std::size_t>(selectedRun_)];
    snake::training::checkpointPath(run, checkpoint);
    error_.clear();
    return {WatchScreenActionKind::WatchCheckpoint, run, checkpoint};
  } catch (const std::exception& exception) {
    error_ = exception.what();
    return {};
  }
}

WatchScreenAction WatchScreen::Update() {
  if (!initialized_) {
    refresh();
  }
  if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) {
    return {WatchScreenActionKind::Back};
  }
  if (IsKeyPressed(KEY_R)) {
    refresh();
  }
  if (IsKeyPressed(KEY_TAB)) {
    selectedTab_ = (selectedTab_ + 1) % static_cast<int>(kTabs.size());
    if (selectedTab_ == 1) {
      loadAnalytics();
    }
  }
  if (IsKeyPressed(KEY_UP)) {
    selectRun(selectedRun_ - 1);
  } else if (IsKeyPressed(KEY_DOWN)) {
    selectRun(selectedRun_ + 1);
  }

  if (selectedTab_ == 1) {
    if (IsKeyPressed(KEY_LEFT)) {
      selectedChart_ =
          (selectedChart_ + static_cast<int>(kChartNames.size()) - 1) %
          static_cast<int>(kChartNames.size());
    } else if (IsKeyPressed(KEY_RIGHT)) {
      selectedChart_ = (selectedChart_ + 1) %
                       static_cast<int>(kChartNames.size());
    }
  } else {
    if (IsKeyPressed(KEY_B)) {
      return watch(snake::training::CheckpointKind::Best);
    }
    if (IsKeyPressed(KEY_L)) {
      return watch(snake::training::CheckpointKind::Latest);
    }
  }

  const Vector2 mouse = GetMousePosition();
  for (int tab = 0; tab < static_cast<int>(kTabs.size()); ++tab) {
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) &&
        CheckCollisionPointRec(mouse, TabBounds(tab))) {
      selectedTab_ = tab;
      if (selectedTab_ == 1) {
        loadAnalytics();
      }
      return {};
    }
  }
  for (int visible = 0; visible < kVisibleRuns; ++visible) {
    const int runIndex = firstVisibleRun_ + visible;
    if (runIndex >= static_cast<int>(runs_.size())) {
      break;
    }
    if (CheckCollisionPointRec(mouse, RunRow(visible))) {
      if (selectedRun_ != runIndex) {
        selectRun(runIndex);
      }
      if (selectedTab_ == 1) {
        loadAnalytics();
      }
    }
  }
  if (selectedTab_ == 0) {
    const float wheel = GetMouseWheelMove();
    if (wheel != 0.0F) {
      const int movement = -static_cast<int>(wheel);
      firstVisibleRun_ = std::clamp(
          firstVisibleRun_ + movement, 0,
          std::max(0, static_cast<int>(runs_.size()) - kVisibleRuns));
      selectRun(selectedRun_ + movement);
    }
    for (int button = 0; button < 2; ++button) {
      if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT) ||
          !CheckCollisionPointRec(mouse, ModelButton(button))) {
        continue;
      }
      return watch(button == 0 ? snake::training::CheckpointKind::Best
                               : snake::training::CheckpointKind::Latest);
    }
  } else {
    loadAnalytics();
  }
  return {};
}

void WatchScreen::Draw() const {
  DrawFrame(selectedTab_ == 0 ? "MODEL CHECKPOINTS" : "RUN ANALYTICS");
  const Rectangle panel = Panel();
  for (int tab = 0; tab < static_cast<int>(kTabs.size()); ++tab) {
    const Rectangle bounds = TabBounds(tab);
    const bool active = selectedTab_ == tab;
    DrawRectangleRec(bounds, active ? kRowSelected : kFrame);
    DrawRectangleLinesEx(bounds, 1.0F, active ? kPhosphor : kBorder);
    DrawText(kTabs[static_cast<std::size_t>(tab)],
             static_cast<int>(bounds.x) + 12,
             static_cast<int>(bounds.y) + 7, 12, active ? kText : kMuted);
  }

  DrawText("TRAINING RUNS", static_cast<int>(panel.x) + 22,
           static_cast<int>(panel.y) + 94, 12, kAmber);
  for (int visible = 0; visible < kVisibleRuns; ++visible) {
    const int runIndex = firstVisibleRun_ + visible;
    if (runIndex >= static_cast<int>(runs_.size())) {
      break;
    }
    const auto& run = runs_[static_cast<std::size_t>(runIndex)];
    const Rectangle bounds = RunRow(visible);
    const bool selected = runIndex == selectedRun_;
    DrawRectangleRec(bounds, selected ? kRowSelected : kFrame);
    DrawRectangleLinesEx(bounds, 1.0F, selected ? kPhosphor : kBorder);
    DrawText(run.displayName.c_str(), static_cast<int>(bounds.x) + 10,
             static_cast<int>(bounds.y) + 6, 14, selected ? kText : kMuted);
    DrawText(TextFormat("%s  //  %s", run.runId.c_str(),
                        run.trainedAtUtc.c_str()),
             static_cast<int>(bounds.x) + 10,
             static_cast<int>(bounds.y) + 27, 10, kMuted);
  }
  if (runs_.empty()) {
    DrawText("No checkpoint folders were found.",
             static_cast<int>(panel.x) + 25,
             static_cast<int>(panel.y) + 132, 13, kMuted);
    DrawText("Train a model to create a named run here.",
             static_cast<int>(panel.x) + 25,
             static_cast<int>(panel.y) + 154, 12, kMuted);
  }

  const int detailX = static_cast<int>(panel.x) + 356;
  const int detailWidth = static_cast<int>(panel.x + panel.width) - detailX - 24;
  if (!runs_.empty()) {
    const auto& run = runs_[static_cast<std::size_t>(selectedRun_)];
    if (selectedTab_ == 0) {
      DrawText(run.displayName.c_str(), detailX,
               static_cast<int>(panel.y) + 105, 20, kPhosphor);
      DrawText(TextFormat("RUN  %s", run.runId.c_str()), detailX,
               static_cast<int>(panel.y) + 137, 13, kMuted);
      DrawText(TextFormat("TRAINED  %s", run.trainedAtUtc.c_str()), detailX,
               static_cast<int>(panel.y) + 160, 13, kText);
      DrawText(TextFormat("DEVICE  %s     BOARD  %dx%d     OBSTACLES  %d%%",
                          run.device.c_str(), run.boardWidth, run.boardHeight,
                          run.obstacleDensityPercent),
               detailX, static_cast<int>(panel.y) + 186, 13, kText);
      DrawLine(detailX, static_cast<int>(panel.y) + 218,
               detailX + detailWidth, static_cast<int>(panel.y) + 218,
               kBorder);
      DrawText(run.bestCheckpoint.empty()
                   ? "BEST CHECKPOINT  unavailable"
                   : TextFormat("BEST CHECKPOINT  update %llu",
                                static_cast<unsigned long long>(
                                    run.bestIteration)),
               detailX, static_cast<int>(panel.y) + 242, 14,
               run.bestCheckpoint.empty() ? kMuted : kText);
      DrawText(run.latestCheckpoint.empty()
                   ? "LATEST CHECKPOINT  unavailable"
                   : TextFormat("LATEST CHECKPOINT  update %llu",
                                static_cast<unsigned long long>(
                                    run.latestIteration)),
               detailX, static_cast<int>(panel.y) + 268, 14,
               run.latestCheckpoint.empty() ? kMuted : kText);
      for (int buttonIndex = 0; buttonIndex < 2; ++buttonIndex) {
        const Rectangle button = ModelButton(buttonIndex);
        const bool available = buttonIndex == 0
                                   ? !run.bestCheckpoint.empty()
                                   : !run.latestCheckpoint.empty();
        DrawRectangleRec(button, available ? kRowSelected : kFrame);
        DrawRectangleLinesEx(button, 1.0F,
                             available ? kPhosphor : kBorder);
        DrawText(buttonIndex == 0 ? "WATCH BEST  [B]" : "WATCH LATEST  [L]",
                 static_cast<int>(button.x) + 12,
                 static_cast<int>(button.y) + 12, 13,
                 available ? kText : kMuted);
      }
      DrawText("Press R to rescan model folders.",
               detailX, static_cast<int>(panel.y + panel.height) - 42, 12,
               kMuted);
    } else {
      DrawChart(analytics_, selectedChart_);
      const int summaryY = static_cast<int>(panel.y + panel.height) - 160;
      DrawText(TextFormat("TRAIN WIN %.1f%% (%llu/%llu)  //  EVAL WIN %.1f%% (%llu/%llu)",
                          analytics_.averageTrainingWinRate * 100.0,
                          static_cast<unsigned long long>(
                              analytics_.trainingWins),
                          static_cast<unsigned long long>(
                              analytics_.trainingEpisodes),
                          analytics_.averageEvaluationWinRate * 100.0,
                          static_cast<unsigned long long>(
                              analytics_.evaluationWins),
                          static_cast<unsigned long long>(
                              analytics_.evaluationEpisodes)),
               detailX, summaryY, 11, kText);
      DrawText(TextFormat("AVG SCORE  train %.1f  eval %.1f  //  BEST SCORE %d",
                          analytics_.averageTrainingScore,
                          analytics_.averageEvaluationScore,
                          analytics_.bestScore),
               detailX, summaryY + 22, 12, kText);
      DrawText(TextFormat("AVG FILL  train %.1f%%  eval %.1f%%  //  BEST FILL %.1f%%",
                          analytics_.averageTrainingFillShare * 100.0,
                          analytics_.averageEvaluationFillShare * 100.0,
                          analytics_.bestFillShare * 100.0),
               detailX, summaryY + 44, 12, kText);
      DrawText(TextFormat("AVG EPISODE  %d steps  //  reward %.2f  //  METRIC ROWS %llu",
                          static_cast<int>(analytics_.averageEpisodeSteps),
                          analytics_.averageEpisodeReward,
                          static_cast<unsigned long long>(
                              analytics_.metricRows)),
               detailX, summaryY + 66, 12, kMuted);
      std::string endings = "END REASONS";
      for (const auto& [reason, count] : analytics_.endReasons) {
        endings += TextFormat("  %s:%llu", reason.c_str(),
                              static_cast<unsigned long long>(count));
      }
      DrawText(endings.c_str(), detailX, summaryY + 88, 10, kMuted);
    }
  }

  const int footerY = static_cast<int>(panel.y + panel.height) - 20;
  if (!error_.empty()) {
    DrawText(error_.c_str(), static_cast<int>(panel.x) + 22, footerY - 20, 11,
             kError);
  }
  DrawText(selectedTab_ == 0
               ? "UP/DOWN SELECT RUN   B WATCH BEST   L WATCH LATEST   TAB STATS   ESC BACK"
               : "UP/DOWN SELECT RUN   LEFT/RIGHT GRAPH   TAB MODELS   R REFRESH   ESC BACK",
           static_cast<int>(panel.x) + 22, footerY, 11, kAmber);
}

void WatchScreen::setError(std::string error) {
  error_ = std::move(error);
}

}  // namespace snake::ui
