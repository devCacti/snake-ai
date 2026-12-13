#include "training_screen.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <string>

#include "raylib.h"

namespace snake::ui {
namespace {

constexpr int kVisibleRows = 8;
constexpr int kPageCount = 4;
constexpr int kRunSettingsCount = 18;
constexpr int kPpoSettingsCount = 14;
constexpr float kRowPitch = 39.0F;
constexpr float kRowHeight = 34.0F;

constexpr std::array<const char*, kRunSettingsCount> kRunLabels{
    "MODEL FOLDER",
    "RESUME LATEST",
    "COMPUTE DEVICE",
    "BATCHED GAMES",
    "TORCH THREADS",
    "ROLLOUT STEPS",
    "TOTAL UPDATES",
    "BOARD WIDTH",
    "BOARD HEIGHT",
    "STAGE 2 OBSTACLES",
    "START SNAKE LENGTH",
    "MAX START LENGTH",
    "CURRICULUM",
    "ADVANCE WIN RATE",
    "EVALUATE EVERY",
    "EVALUATION GAMES",
    "SAVE EVERY",
    "RANDOM SEED",
};

constexpr std::array<const char*, kPpoSettingsCount> kPpoLabels{
    "CONVOLUTION WIDTH",
    "SHARED LAYER WIDTH",
    "PPO UPDATE EPOCHS",
    "MINIBATCH SIZE",
    "LEARNING RATE",
    "DISCOUNT (GAMMA)",
    "GAE LAMBDA",
    "PPO CLIP RANGE",
    "ENTROPY BONUS",
    "VALUE LOSS WEIGHT",
    "MAX GRADIENT NORM",
    "FOOD REWARD",
    "LOSS PENALTY",
    "WIN BONUS",
};

constexpr std::array<const char*, kRunSettingsCount> kRunDescriptions{
    "Groups this training run's checkpoints and CSV logs under one model name.",
    "Continues from the latest saved checkpoint, including optimizer state.",
    "Select CPU, CUDA, MPS, or the experimental GPU-resident Metal backend.",
    "Independent game environments collected together in one PPO rollout.",
    "CPU threads used by LibTorch; more threads can also increase contention.",
    "Steps collected per environment before each PPO update.",
    "Total PPO updates. The learning-rate schedule decays over this duration.",
    "Training board width; curriculum may begin on a smaller board.",
    "Training board height; curriculum may begin on a smaller board.",
    "Obstacle density used in the obstacle curriculum stage; zero disables it.",
    "Shortest starting snake length used by the final curriculum stage.",
    "Longest randomized starting length used by the final curriculum stage.",
    "Gradually introduces board size, obstacles, then longer starting snakes.",
    "Win rate required in two consecutive evaluations to advance a stage.",
    "Run a fixed-seed evaluation after this many PPO updates.",
    "Number of fixed-seed games in each evaluation; larger is more stable.",
    "Save a resumable checkpoint after this many PPO updates.",
    "Reproducible seed for map generation, training randomness, and run logs.",
};

constexpr std::array<const char*, kPpoSettingsCount> kPpoDescriptions{
    "Channels in the three convolution layers that encode local board geometry.",
    "Width of the shared layer feeding the policy and value output heads.",
    "How many shuffled passes PPO makes over each collected rollout.",
    "Larger batches reduce optimizer overhead but change gradient noise.",
    "Optimizer step size; overly large values can destabilize policy updates.",
    "Reward discount: higher values give more weight to distant outcomes.",
    "GAE bias/variance tradeoff for estimating advantages.",
    "PPO policy-ratio clipping range; limits each update's policy change.",
    "Encourages action diversity; too much can prevent the policy settling.",
    "Relative weight of value prediction error in the combined PPO loss.",
    "Caps gradient magnitude to reduce unstable parameter updates.",
    "Reward added for each apple eaten.",
    "Terminal penalty for a loss; must be negative.",
    "Extra terminal reward for winning by eating the final free cell.",
};

struct SettingRef {
  bool ppo;
  int index;
};

constexpr std::array<SettingRef, 8> kRunSettings{{
    {false, 0}, {false, 1}, {false, 2}, {false, 6},
    {false, 17}, {false, 14}, {false, 15}, {false, 16},
}};

constexpr std::array<SettingRef, 10> kEnvironmentSettings{{
    {false, 3},  {false, 4},  {false, 5},  {false, 7}, {false, 8},
    {false, 9},  {false, 10}, {false, 11}, {false, 12}, {false, 13},
}};

constexpr std::array<SettingRef, 2> kNetworkSettings{{
    {true, 0}, {true, 1},
}};

constexpr std::array<SettingRef, 12> kPpoRewardSettings{{
    {true, 2},  {true, 3},  {true, 4},  {true, 5},
    {true, 6},  {true, 7},  {true, 8},  {true, 9},
    {true, 10}, {true, 11}, {true, 12}, {true, 13},
}};

constexpr std::array<const char*, kPageCount> kPageTitles{
    "RUN + CHECKPOINTS",
    "ENVIRONMENT + CURRICULUM",
    "NETWORK",
    "PPO + REWARDS",
};

constexpr std::array<const char*, kPageCount> kPageDescriptions{
    "Choose the run name, compute device, evaluation and save cadence",
    "Choose the batch, board and curriculum difficulty",
    "Choose the CNN and shared policy/value feature widths",
    "Tune PPO optimization and reward values",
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
constexpr Color kError{224, 120, 98, 255};

Rectangle Panel() {
  const float width = std::min(900.0F, static_cast<float>(GetScreenWidth()) - 48.0F);
  const float height = std::min(630.0F, static_cast<float>(GetScreenHeight()) - 40.0F);
  return {(static_cast<float>(GetScreenWidth()) - width) / 2.0F,
          (static_cast<float>(GetScreenHeight()) - height) / 2.0F, width, height};
}

Rectangle Row(int visibleIndex) {
  const Rectangle panel = Panel();
  return {panel.x + 24.0F, panel.y + 120.0F +
                               static_cast<float>(visibleIndex) * kRowPitch,
          panel.width - 48.0F, kRowHeight};
}

Rectangle ValueButton(int visibleIndex, bool increase) {
  const Rectangle row = Row(visibleIndex);
  const float x =
      increase ? row.x + row.width - 46.0F : row.x + row.width - 84.0F;
  return {x, row.y + 3.0F, 30.0F, 28.0F};
}

Rectangle ProgressTestButton(int index) {
  const Rectangle panel = Panel();
  return {panel.x + 34.0F + static_cast<float>(index) * 194.0F,
          panel.y + panel.height - 108.0F, 184.0F, 32.0F};
}

void DrawRightText(const char* text, int right, int y, int fontSize, Color color) {
  DrawText(text, right - MeasureText(text, fontSize), y, fontSize, color);
}

const char* DeviceLabel(snake::training::Device device) {
  switch (device) {
    case snake::training::Device::Auto:
      return "AUTO";
    case snake::training::Device::CPU:
      return "CPU";
    case snake::training::Device::CUDA:
      return "CUDA";
    case snake::training::Device::MPS:
      return "MPS";
    case snake::training::Device::Metal:
      return "METAL";
  }
  return "INVALID";
}

int SettingCount(int page) {
  switch (page) {
    case 0:
      return static_cast<int>(kRunSettings.size());
    case 1:
      return static_cast<int>(kEnvironmentSettings.size());
    case 2:
      return static_cast<int>(kNetworkSettings.size());
    case 3:
      return static_cast<int>(kPpoRewardSettings.size());
    default:
      return 0;
  }
}

int MaxFirstVisibleRow(int page) {
  return std::max(0, SettingCount(page) - kVisibleRows);
}

SettingRef SettingAt(int page, int row) {
  switch (page) {
    case 0:
      return kRunSettings[static_cast<std::size_t>(row)];
    case 1:
      return kEnvironmentSettings[static_cast<std::size_t>(row)];
    case 2:
      return kNetworkSettings[static_cast<std::size_t>(row)];
    case 3:
      return kPpoRewardSettings[static_cast<std::size_t>(row)];
    default:
      return {false, -1};
  }
}

bool IsModelName(SettingRef setting) {
  return !setting.ppo && setting.index == 0;
}

bool IsToggle(SettingRef setting) {
  return !setting.ppo && (setting.index == 1 || setting.index == 12);
}

Rectangle SectionTab(int page) {
  const Rectangle panel = Panel();
  constexpr float gap = 6.0F;
  constexpr float inset = 24.0F;
  const float width =
      (panel.width - 2.0F * inset - gap * (kPageCount - 1)) / kPageCount;
  return {panel.x + inset + static_cast<float>(page) * (width + gap),
          panel.y + 58.0F, width, 25.0F};
}

void ClampMinibatchSize(snake::training::TrainingConfig& config) {
  const std::size_t capacity = std::min<std::size_t>(
      262144, config.environmentCount *
                 static_cast<std::size_t>(config.rolloutSteps));
  config.minibatchSize = std::min(
      config.minibatchSize, static_cast<int>(capacity));
}

void AdjustRunSetting(snake::training::TrainingConfig& config, int row,
                      int direction) {
  switch (row) {
    case 1:
      config.resumeLatest = direction > 0;
      break;
    case 2: {
#if defined(__APPLE__)
      constexpr std::array<snake::training::Device, 5> devices{
          snake::training::Device::Auto,
          snake::training::Device::CPU,
          snake::training::Device::CUDA,
          snake::training::Device::MPS,
          snake::training::Device::Metal,
      };
#else
      constexpr std::array<snake::training::Device, 4> devices{
          snake::training::Device::Auto,
          snake::training::Device::CPU,
          snake::training::Device::CUDA,
          snake::training::Device::MPS,
      };
#endif
      auto current =
          std::find(devices.begin(), devices.end(), config.device);
      int index = current == devices.end()
                      ? 0
                      : static_cast<int>(current - devices.begin());
      index = (index + direction + static_cast<int>(devices.size())) %
              static_cast<int>(devices.size());
      config.device = devices[static_cast<std::size_t>(index)];
      break;
    }
    case 3:
      config.environmentCount = static_cast<std::size_t>(
          std::clamp(static_cast<int>(config.environmentCount) + direction * 8,
                     1, 512));
      ClampMinibatchSize(config);
      break;
    case 4:
      config.cpuThreads = std::clamp(config.cpuThreads + direction, 1, 64);
      break;
    case 5:
      config.rolloutSteps = std::clamp(config.rolloutSteps + direction * 8, 8, 4096);
      ClampMinibatchSize(config);
      break;
    case 6:
      config.totalIterations = std::clamp(
          config.totalIterations + direction *
                                      std::max(1, config.totalIterations / 20),
          1, 10000000);
      break;
    case 7:
      config.boardWidth = std::clamp(config.boardWidth + direction, 8, 40);
      config.maximumInitialSnakeLength =
          std::min(config.maximumInitialSnakeLength,
                   std::min(config.boardWidth - config.boardWidth / 2,
                            config.boardHeight - config.boardHeight / 2));
      config.initialSnakeLength =
          std::min(config.initialSnakeLength, config.maximumInitialSnakeLength);
      break;
    case 8:
      config.boardHeight = std::clamp(config.boardHeight + direction, 8, 40);
      config.maximumInitialSnakeLength =
          std::min(config.maximumInitialSnakeLength,
                   std::min(config.boardWidth - config.boardWidth / 2,
                            config.boardHeight - config.boardHeight / 2));
      config.initialSnakeLength =
          std::min(config.initialSnakeLength, config.maximumInitialSnakeLength);
      break;
    case 9:
      config.obstacleDensityPercent =
          std::clamp(config.obstacleDensityPercent + direction, 0, 30);
      break;
    case 10:
      config.initialSnakeLength =
          std::clamp(config.initialSnakeLength + direction, 1,
                     config.maximumInitialSnakeLength);
      break;
    case 11:
      config.maximumInitialSnakeLength =
          std::clamp(config.maximumInitialSnakeLength + direction,
                     config.initialSnakeLength,
                     std::min(config.boardWidth - config.boardWidth / 2,
                              config.boardHeight - config.boardHeight / 2));
      break;
    case 12:
      config.curriculumEnabled = direction > 0;
      break;
    case 13:
      config.curriculumAdvanceWinRate =
          std::clamp(config.curriculumAdvanceWinRate +
                         static_cast<float>(direction) * 0.05F,
                     0.0F, 1.0F);
      break;
    case 14:
      config.evaluationInterval =
          std::clamp(config.evaluationInterval + direction, 1, 100000);
      break;
    case 15:
      config.evaluationEpisodes =
          std::clamp(config.evaluationEpisodes + direction, 1, 1024);
      break;
    case 16:
      config.checkpointInterval =
          std::clamp(config.checkpointInterval + direction, 1, 100000);
      break;
    case 17:
      if (direction > 0 &&
          config.seed < std::numeric_limits<std::uint64_t>::max()) {
        ++config.seed;
      } else if (direction < 0 && config.seed > 0) {
        --config.seed;
      }
      break;
    default:
      break;
  }
}

void AdjustPpoSetting(snake::training::TrainingConfig& config, int row,
                     int direction) {
  switch (row) {
    case 0:
      config.convolutionWidth =
          std::clamp(config.convolutionWidth + direction * 2, 8, 128);
      if (config.convolutionWidth % 2 != 0) {
        config.convolutionWidth += direction;
      }
      break;
    case 1:
      config.hiddenSize =
          std::clamp(config.hiddenSize + direction * 16, 16, 1024);
      break;
    case 2:
      config.ppoEpochs = std::clamp(config.ppoEpochs + direction, 1, 32);
      break;
    case 3: {
      const std::size_t rolloutCapacity = std::min<std::size_t>(
          2048, config.environmentCount *
                    static_cast<std::size_t>(config.rolloutSteps));
      const int maximum = static_cast<int>(rolloutCapacity);
      config.minibatchSize = std::clamp(
          config.minibatchSize + direction * 16, 1, maximum);
      break;
    }
    case 4:
      config.learningRate = std::clamp(
          config.learningRate * (direction > 0 ? 1.25 : 0.8), 1.0e-6, 0.1);
      break;
    case 5:
      config.discount =
          std::clamp(config.discount + direction * 0.001, 0.5, 0.999);
      break;
    case 6:
      config.gaeLambda =
          std::clamp(config.gaeLambda + direction * 0.01, 0.5, 1.0);
      break;
    case 7:
      config.clipRange =
          std::clamp(config.clipRange + direction * 0.01, 0.01, 0.5);
      break;
    case 8:
      config.entropyCoefficient =
          std::clamp(config.entropyCoefficient + direction * 0.001, 0.0, 0.2);
      break;
    case 9:
      config.valueCoefficient =
          std::clamp(config.valueCoefficient + direction * 0.05, 0.0, 5.0);
      break;
    case 10:
      config.maximumGradientNorm =
          std::clamp(config.maximumGradientNorm + direction * 0.05, 0.01, 10.0);
      break;
    case 11:
      config.foodReward =
          std::clamp(config.foodReward + direction * 0.1F, 0.1F, 100.0F);
      break;
    case 12:
      config.lossReward =
          std::clamp(config.lossReward - direction * 0.1F, -100.0F, -0.1F);
      break;
    case 13:
      config.winBonus =
          std::clamp(config.winBonus + direction * 0.5F, 0.0F, 1000.0F);
      break;
    default:
      break;
  }
}

std::string RunValue(const snake::training::TrainingConfig& config, int row) {
  switch (row) {
    case 0:
      return config.modelName;
    case 1:
      return config.resumeLatest ? "ON" : "OFF";
    case 2:
      return DeviceLabel(config.device);
    case 3:
      return TextFormat("%llu", static_cast<unsigned long long>(
                                   config.environmentCount));
    case 4:
      return TextFormat("%d", config.cpuThreads);
    case 5:
      return TextFormat("%d", config.rolloutSteps);
    case 6:
      return TextFormat("%d", config.totalIterations);
    case 7:
      return TextFormat("%d", config.boardWidth);
    case 8:
      return TextFormat("%d", config.boardHeight);
    case 9:
      return TextFormat("%d%%", config.obstacleDensityPercent);
    case 10:
      return TextFormat("%d", config.initialSnakeLength);
    case 11:
      return TextFormat("%d", config.maximumInitialSnakeLength);
    case 12:
      return config.curriculumEnabled ? "ON" : "OFF";
    case 13:
      return TextFormat("%.0f%%", config.curriculumAdvanceWinRate * 100.0F);
    case 14:
      return TextFormat("%d updates", config.evaluationInterval);
    case 15:
      return TextFormat("%d", config.evaluationEpisodes);
    case 16:
      return TextFormat("%d updates", config.checkpointInterval);
    case 17:
      return TextFormat("%llu", static_cast<unsigned long long>(config.seed));
    default:
      return {};
  }
}

std::string PpoValue(const snake::training::TrainingConfig& config, int row) {
  switch (row) {
    case 0:
      return TextFormat("%d / %d / %d", config.convolutionWidth / 2,
                        config.convolutionWidth, config.convolutionWidth);
    case 1:
      return TextFormat("%d", config.hiddenSize);
    case 2:
      return TextFormat("%d", config.ppoEpochs);
    case 3:
      return TextFormat("%d", config.minibatchSize);
    case 4:
      return TextFormat("%.2g", config.learningRate);
    case 5:
      return TextFormat("%.3f", config.discount);
    case 6:
      return TextFormat("%.3f", config.gaeLambda);
    case 7:
      return TextFormat("%.2f", config.clipRange);
    case 8:
      return TextFormat("%.3f", config.entropyCoefficient);
    case 9:
      return TextFormat("%.2f", config.valueCoefficient);
    case 10:
      return TextFormat("%.2f", config.maximumGradientNorm);
    case 11:
      return TextFormat("%.1f", config.foodReward);
    case 12:
      return TextFormat("%.1f", config.lossReward);
    case 13:
      return TextFormat("%.1f", config.winBonus);
    default:
      return {};
  }
}

const char* SettingLabel(SettingRef setting) {
  return setting.ppo
             ? kPpoLabels[static_cast<std::size_t>(setting.index)]
             : kRunLabels[static_cast<std::size_t>(setting.index)];
}

std::string SettingValue(const snake::training::TrainingConfig& config,
                         SettingRef setting) {
  return setting.ppo ? PpoValue(config, setting.index)
                     : RunValue(config, setting.index);
}

const char* SettingDescription(SettingRef setting) {
  return setting.ppo
             ? kPpoDescriptions[static_cast<std::size_t>(setting.index)]
             : kRunDescriptions[static_cast<std::size_t>(setting.index)];
}

void AdjustSetting(snake::training::TrainingConfig& config, SettingRef setting,
                   int direction) {
  if (setting.ppo) {
    AdjustPpoSetting(config, setting.index, direction);
  } else {
    AdjustRunSetting(config, setting.index, direction);
  }
}

void ToggleSetting(snake::training::TrainingConfig& config,
                   SettingRef setting) {
  const bool currentValue =
      setting.index == 1 ? config.resumeLatest : config.curriculumEnabled;
  AdjustRunSetting(config, setting.index, currentValue ? -1 : 1);
}

void DrawPanelFrame(const char* title, const char* status) {
  const Rectangle panel = Panel();
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);
  DrawRectangleRec(panel, kFrame);
  DrawRectangleLinesEx(panel, 1.0F, kBorder);
  DrawText(title, static_cast<int>(panel.x) + 24,
           static_cast<int>(panel.y) + 18, 19, kPhosphor);
  DrawRightText(status, static_cast<int>(panel.x + panel.width) - 24,
                static_cast<int>(panel.y) + 20, 15, kMuted);
  DrawLine(static_cast<int>(panel.x) + 18, static_cast<int>(panel.y) + 52,
           static_cast<int>(panel.x + panel.width) - 18,
           static_cast<int>(panel.y) + 52, kBorder);
}

void DrawMetric(const char* label, const char* value, int x, int y) {
  DrawText(label, x, y, 15, kMuted);
  DrawRightText(value, x + 340, y, 16, kText);
}

const char* StateLabel(snake::training::State state) {
  switch (state) {
    case snake::training::State::Idle:
      return "IDLE";
    case snake::training::State::Starting:
      return "STARTING";
    case snake::training::State::Running:
      return "RUNNING";
    case snake::training::State::Paused:
      return "PAUSED";
    case snake::training::State::Stopping:
      return "STOPPING";
    case snake::training::State::Completed:
      return "COMPLETE";
    case snake::training::State::Failed:
      return "FAILED";
  }
  return "UNKNOWN";
}

}  // namespace

TrainingSettingsAction TrainingSettingsScreen::Update(
    snake::training::TrainingConfig& config, std::string& error) {
  if (editingModelName_) {
    if (IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_ENTER)) {
      editingModelName_ = false;
      return TrainingSettingsAction::None;
    }
    if (IsKeyPressed(KEY_BACKSPACE) && !config.modelName.empty()) {
      config.modelName.pop_back();
      error.clear();
    }
    int character = GetCharPressed();
    while (character > 0) {
      const bool allowed =
          (character >= 'a' && character <= 'z') ||
          (character >= 'A' && character <= 'Z') ||
          (character >= '0' && character <= '9') || character == '_' ||
          character == '-';
      if (allowed && config.modelName.size() < 64) {
        config.modelName.push_back(static_cast<char>(character));
        error.clear();
      }
      character = GetCharPressed();
    }
    return TrainingSettingsAction::None;
  }

  if (IsKeyPressed(KEY_ESCAPE)) {
    return TrainingSettingsAction::Back;
  }
  if (IsKeyPressed(KEY_TAB) || IsKeyPressed(KEY_PAGE_DOWN)) {
    page_ = (page_ + 1) % kPageCount;
    selected_ = 0;
    firstVisibleRow_ = 0;
  } else if (IsKeyPressed(KEY_PAGE_UP)) {
    page_ = (page_ + kPageCount - 1) % kPageCount;
    selected_ = 0;
    firstVisibleRow_ = 0;
  }
  if (IsKeyPressed(KEY_UP)) {
    selected_ = (selected_ + SettingCount(page_) - 1) % SettingCount(page_);
  }
  if (IsKeyPressed(KEY_DOWN)) {
    selected_ = (selected_ + 1) % SettingCount(page_);
  }
  firstVisibleRow_ =
      std::clamp(firstVisibleRow_, 0, MaxFirstVisibleRow(page_));
  if (selected_ < firstVisibleRow_) {
    firstVisibleRow_ = selected_;
  } else if (selected_ >= firstVisibleRow_ + kVisibleRows) {
    firstVisibleRow_ = selected_ - kVisibleRows + 1;
  }

  const SettingRef selectedSetting = SettingAt(page_, selected_);
  if (IsKeyPressed(KEY_LEFT)) {
    AdjustSetting(config, selectedSetting, -1);
    error.clear();
  } else if (IsKeyPressed(KEY_RIGHT)) {
    AdjustSetting(config, selectedSetting, 1);
    error.clear();
  } else if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_SPACE)) {
    if (IsModelName(selectedSetting)) {
      editingModelName_ = true;
    } else if (IsToggle(selectedSetting)) {
      ToggleSetting(config, selectedSetting);
      error.clear();
    }
  }

  if (IsKeyPressed(KEY_F5)) {
    return TrainingSettingsAction::Start;
  }

  const Vector2 mouse = GetMousePosition();
  for (int page = 0; page < kPageCount; ++page) {
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) &&
        CheckCollisionPointRec(mouse, SectionTab(page))) {
      page_ = page;
      selected_ = 0;
      firstVisibleRow_ = 0;
      return TrainingSettingsAction::None;
    }
  }

  const float wheel = GetMouseWheelMove();
  if (wheel != 0.0F) {
    firstVisibleRow_ = std::clamp(
        firstVisibleRow_ - static_cast<int>(wheel), 0,
        MaxFirstVisibleRow(page_));
  }
  for (int visible = 0; visible < kVisibleRows; ++visible) {
    const int row = firstVisibleRow_ + visible;
    const Rectangle bounds = Row(visible);
    if (row >= SettingCount(page_) || !CheckCollisionPointRec(mouse, bounds)) {
      continue;
    }
    selected_ = row;
    const SettingRef setting = SettingAt(page_, row);
    if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      continue;
    }
    if (IsModelName(setting)) {
      editingModelName_ = true;
    } else if (IsToggle(setting)) {
      ToggleSetting(config, setting);
      error.clear();
    } else if (CheckCollisionPointRec(mouse, ValueButton(visible, false))) {
      AdjustSetting(config, setting, -1);
      error.clear();
    } else if (CheckCollisionPointRec(mouse, ValueButton(visible, true))) {
      AdjustSetting(config, setting, 1);
      error.clear();
    }
  }

  const Rectangle panel = Panel();
  const Rectangle startButton{panel.x + 24.0F, panel.y + panel.height - 70.0F,
                              220.0F, 38.0F};
  const Rectangle backButton{panel.x + panel.width - 164.0F,
                             panel.y + panel.height - 70.0F, 140.0F, 38.0F};
  if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) &&
      CheckCollisionPointRec(mouse, startButton)) {
    return TrainingSettingsAction::Start;
  }
  if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) &&
      CheckCollisionPointRec(mouse, backButton)) {
    return TrainingSettingsAction::Back;
  }
  return TrainingSettingsAction::None;
}

void TrainingSettingsScreen::Draw(
    const snake::training::TrainingConfig& config,
    const std::string& error) const {
  DrawPanelFrame("SNAKE-AI / TRAINING CONFIGURATION",
                 TextFormat("%s  [%d/%d]", kPageTitles[page_], page_ + 1,
                            kPageCount));
  const Rectangle panel = Panel();
  for (int page = 0; page < kPageCount; ++page) {
    const Rectangle tab = SectionTab(page);
    const bool active = page == page_;
    DrawRectangleRec(tab, active ? kRowSelected : kFrame);
    DrawRectangleLinesEx(tab, 1.0F, active ? kPhosphor : kBorder);
    const int textWidth = MeasureText(kPageTitles[page], 12);
    DrawText(kPageTitles[page],
             static_cast<int>(tab.x + (tab.width - textWidth) / 2.0F),
             static_cast<int>(tab.y) + 7, 12, active ? kText : kMuted);
  }
  DrawText(kPageDescriptions[page_], static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y) + 94, 13, kAmber);

  const Vector2 mouse = GetMousePosition();
  for (int visible = 0; visible < kVisibleRows; ++visible) {
    const int row = firstVisibleRow_ + visible;
    if (row >= SettingCount(page_)) {
      break;
    }
    const Rectangle bounds = Row(visible);
    const bool hovered = CheckCollisionPointRec(mouse, bounds);
    const bool selected = row == selected_ || hovered;
    DrawRectangleRec(bounds, selected ? kRowSelected : kFrame);
    DrawRectangleLinesEx(bounds, 1.0F, selected ? kPhosphor : kBorder);
    DrawText(selected ? ">" : " ", static_cast<int>(bounds.x) + 10,
             static_cast<int>(bounds.y) + 7, 17, kPhosphor);

    const SettingRef setting = SettingAt(page_, row);
    const std::string value = SettingValue(config, setting);
    DrawText(SettingLabel(setting), static_cast<int>(bounds.x) + 34,
             static_cast<int>(bounds.y) + 9, 15,
             selected ? kText : kMuted);
    DrawRightText(value.c_str(), static_cast<int>(bounds.x + bounds.width) - 100,
                  static_cast<int>(bounds.y) + 9, 15, kText);

    if (IsModelName(setting) || IsToggle(setting)) {
      continue;
    }
    const Rectangle minus = ValueButton(visible, false);
    const Rectangle plus = ValueButton(visible, true);
    DrawRectangleRec(minus, kRow);
    DrawRectangleLinesEx(minus, 1.0F, kBorder);
    DrawText("-", static_cast<int>(minus.x) + 11,
             static_cast<int>(minus.y) + 5, 17, kPhosphor);
    DrawRectangleRec(plus, kRow);
    DrawRectangleLinesEx(plus, 1.0F, kBorder);
    DrawText("+", static_cast<int>(plus.x) + 9,
             static_cast<int>(plus.y) + 5, 17, kPhosphor);
  }

  const SettingRef selectedSetting = SettingAt(page_, selected_);
  DrawText("SETTING HELP", static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y + panel.height) - 154, 11, kAmber);
  DrawText(SettingDescription(selectedSetting),
           static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y + panel.height) - 137, 12, kText);
  if (error.empty()) {
    const char* path = TextFormat("OUTPUT: checkpoints/%s/<run-id>/",
                                  config.modelName.c_str());
    DrawText(path, static_cast<int>(panel.x) + 26,
             static_cast<int>(panel.y + panel.height) - 113, 12, kMuted);
  } else {
    DrawText(error.c_str(), static_cast<int>(panel.x) + 26,
             static_cast<int>(panel.y + panel.height) - 113, 12, kError);
  }

  const Rectangle startButton{panel.x + 24.0F, panel.y + panel.height - 70.0F,
                              220.0F, 38.0F};
  const Rectangle backButton{panel.x + panel.width - 164.0F,
                             panel.y + panel.height - 70.0F, 140.0F, 38.0F};
  DrawRectangleRec(startButton, kRowSelected);
  DrawRectangleLinesEx(startButton, 1.0F, kPhosphor);
  DrawText("START TRAINING  [F5]",
           static_cast<int>(startButton.x) + 12,
           static_cast<int>(startButton.y) + 11, 13, kText);
  DrawRectangleRec(backButton, kRow);
  DrawRectangleLinesEx(backButton, 1.0F, kBorder);
  DrawText("BACK  [ESC]", static_cast<int>(backButton.x) + 14,
           static_cast<int>(backButton.y) + 11, 13, kMuted);
  DrawText("ARROWS CHANGE   ENTER EDITS / TOGGLES   TAB / PGUP / PGDN OR CLICK SECTION",
           static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y + panel.height) - 22, 12, kAmber);
  if (editingModelName_) {
    DrawText("TYPE MODEL FOLDER NAME  //  ENTER DONE  //  BACKSPACE DELETE",
             static_cast<int>(panel.x) + 26,
             static_cast<int>(panel.y + panel.height) - 82, 12, kPhosphor);
  }
}

TrainingProgressAction TrainingProgressScreen::Update(
    snake::training::TrainingSession& session) {
  const snake::training::Progress progress = session.progress();
  if (!session.isActive() &&
      (progress.state == snake::training::State::Completed ||
       progress.state == snake::training::State::Failed)) {
    session.join();
  }
  if (IsKeyPressed(KEY_P) && session.isActive()) {
    session.setPaused(progress.state != snake::training::State::Paused);
  }
  if (IsKeyPressed(KEY_B)) {
    return TrainingProgressAction::WatchBest;
  }
  if (IsKeyPressed(KEY_L)) {
    return TrainingProgressAction::WatchLatest;
  }
  const Vector2 mouse = GetMousePosition();
  for (int index = 0; index < 2; ++index) {
    if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT) ||
        !CheckCollisionPointRec(mouse, ProgressTestButton(index))) {
      continue;
    }
    return index == 0 ? TrainingProgressAction::WatchBest
                      : TrainingProgressAction::WatchLatest;
  }
  if ((IsKeyPressed(KEY_S) || IsKeyPressed(KEY_ESCAPE)) &&
      session.isActive()) {
    session.requestStop();
    return TrainingProgressAction::None;
  }
  if ((IsKeyPressed(KEY_ESCAPE) || IsKeyPressed(KEY_BACKSPACE)) &&
      !session.isActive()) {
    return TrainingProgressAction::Back;
  }
  return TrainingProgressAction::None;
}

void TrainingProgressScreen::Draw(
    const snake::training::TrainingConfig& config,
    const snake::training::Progress& progress) const {
  DrawPanelFrame("SNAKE-AI / TRAINING RUN", StateLabel(progress.state));
  const Rectangle panel = Panel();
  DrawText(TextFormat("MODEL  %s  //  DEVICE  %s", config.modelName.c_str(),
                      progress.deviceName.empty() ? "SELECTING"
                                                  : progress.deviceName.c_str()),
           static_cast<int>(panel.x) + 26, static_cast<int>(panel.y) + 72, 15,
           kAmber);
  DrawText(progress.message.c_str(), static_cast<int>(panel.x) + 26,
           static_cast<int>(panel.y) + 98, 15, kText);

  const int leftX = static_cast<int>(panel.x) + 34;
  const int rightX = static_cast<int>(panel.x) + 465;
  const int firstY = static_cast<int>(panel.y) + 148;
  const int pitch = 38;
  DrawMetric("UPDATE", TextFormat("%llu / %d",
                                  static_cast<unsigned long long>(
                                      progress.iteration),
                                  config.totalIterations),
             leftX, firstY);
  DrawMetric("ENVIRONMENT STEPS",
             TextFormat("%llu", static_cast<unsigned long long>(
                                    progress.environmentSteps)),
             leftX, firstY + pitch);
  DrawMetric("COMPLETED EPISODES",
             TextFormat("%llu", static_cast<unsigned long long>(
                                    progress.completedEpisodes)),
             leftX, firstY + pitch * 2);
  DrawMetric("THROUGHPUT",
             TextFormat("%.0f steps/sec",
                        progress.environmentStepsPerSecond),
             leftX, firstY + pitch * 3);
  DrawMetric("CURRICULUM STAGE", TextFormat("%d / 3",
                                            progress.curriculumStage),
             leftX, firstY + pitch * 4);
  DrawMetric("ELAPSED", TextFormat("%llu sec",
                                   static_cast<unsigned long long>(
                                       progress.elapsedSeconds)),
             leftX, firstY + pitch * 5);

  DrawMetric("RECENT AVG REWARD",
             TextFormat("%.2f", progress.recentEpisodeReward),
             rightX, firstY);
  DrawMetric("RECENT AVG SCORE",
             TextFormat("%.2f", progress.recentAverageScore),
             rightX, firstY + pitch);
  DrawMetric("RECENT WIN RATE",
             TextFormat("%.1f%%", progress.recentWinRate * 100.0),
             rightX, firstY + pitch * 2);
  DrawMetric("RECENT FILL SHARE",
             TextFormat("%.1f%%", progress.recentFillShare * 100.0),
             rightX, firstY + pitch * 3);
  DrawMetric("FIXED-SEED EVAL",
             TextFormat("%.1f%% win  /  %.1f%% fill",
                        progress.evaluationWinRate * 100.0,
                        progress.evaluationFillShare * 100.0),
             rightX, firstY + pitch * 4);
  DrawMetric("BEST EVAL FILL",
             TextFormat("%.1f%%", progress.bestFillShare * 100.0),
             rightX, firstY + pitch * 5);

  const float progressRatio =
      config.totalIterations > 0
          ? std::clamp(static_cast<float>(progress.iteration) /
                           static_cast<float>(config.totalIterations),
                       0.0F, 1.0F)
          : 0.0F;
  const Rectangle progressBar{panel.x + 34.0F,
                              static_cast<float>(firstY + pitch * 7),
                              panel.width - 68.0F, 18.0F};
  DrawRectangleRec(progressBar, kFrame);
  DrawRectangleRec({progressBar.x, progressBar.y,
                    progressBar.width * progressRatio, progressBar.height},
                   kPhosphor);
  DrawRectangleLinesEx(progressBar, 1.0F, kBorder);
  DrawText(TextFormat("BEST CHECKPOINT FILL  %.1f%%",
                      progress.bestFillShare * 100.0),
           static_cast<int>(panel.x) + 34, firstY + pitch * 7 + 25, 13, kMuted);

  if (!progress.error.empty()) {
    DrawText(progress.error.c_str(), static_cast<int>(panel.x) + 34,
             static_cast<int>(panel.y + panel.height) - 66, 12, kError);
  }
  const bool active = progress.state == snake::training::State::Starting ||
                      progress.state == snake::training::State::Running ||
                      progress.state == snake::training::State::Paused ||
                      progress.state == snake::training::State::Stopping;
  for (int index = 0; index < 2; ++index) {
    const Rectangle button = ProgressTestButton(index);
    DrawRectangleRec(button, kRow);
    DrawRectangleLinesEx(button, 1.0F, kBorder);
    DrawText(index == 0 ? "TEST BEST  [B]" : "TEST LATEST  [L]",
             static_cast<int>(button.x) + 12,
             static_cast<int>(button.y) + 9, 13, kPhosphor);
  }
  DrawText(active ? "P PAUSE/RESUME   S OR ESC STOP AFTER CHECKPOINT"
                  : "ESC / BACKSPACE RETURN TO MENU",
           static_cast<int>(panel.x) + 34,
           static_cast<int>(panel.y + panel.height) - 42, 13, kAmber);
}

}  // namespace snake::ui
