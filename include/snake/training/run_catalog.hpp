#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace snake::training {

enum class CheckpointKind {
  Best,
  Latest,
};

struct ModelRunInfo {
  std::string modelName;
  std::string displayName;
  std::string runId;
  std::string trainedAtUtc;
  std::string device;
  int boardWidth = 10;
  int boardHeight = 10;
  int obstacleDensityPercent = 0;
  int initialSnakeLength = 3;
  int maximumInitialSnakeLength = 3;
  std::filesystem::path checkpointDirectory;
  std::filesystem::path runDirectory;
  std::filesystem::path bestCheckpoint;
  std::filesystem::path latestCheckpoint;
  std::uint64_t bestIteration = 0;
  std::uint64_t latestIteration = 0;
};

std::vector<ModelRunInfo> discoverModelRuns(
    const std::filesystem::path& checkpointsRoot = "checkpoints",
    const std::filesystem::path& runsRoot = "runs");

std::filesystem::path checkpointPath(const ModelRunInfo& run,
                                     CheckpointKind kind);
void renameModelRun(const ModelRunInfo& run, const std::string& displayName);
void deleteModelRun(const ModelRunInfo& run);

struct MetricSample {
  std::uint64_t iteration = 0;
  double stepsPerSecond = 0.0;
  double recentAverageReward = 0.0;
  double recentAverageScore = 0.0;
  double evaluationAverageScore = 0.0;
  double recentWinRate = 0.0;
  double evaluationWinRate = 0.0;
  double recentFillShare = 0.0;
  double evaluationFillShare = 0.0;
  double learningRate = 0.0;
};

struct RunAnalytics {
  std::vector<MetricSample> metrics;
  std::size_t metricRows = 0;
  std::size_t totalEpisodes = 0;
  std::size_t trainingEpisodes = 0;
  std::size_t evaluationEpisodes = 0;
  std::size_t wins = 0;
  std::size_t trainingWins = 0;
  std::size_t evaluationWins = 0;
  int bestScore = 0;
  double bestFillShare = 0.0;
  double averageEpisodeSteps = 0.0;
  double averageEpisodeReward = 0.0;
  double averageTrainingScore = 0.0;
  double averageEvaluationScore = 0.0;
  double averageTrainingFillShare = 0.0;
  double averageEvaluationFillShare = 0.0;
  double averageTrainingWinRate = 0.0;
  double averageEvaluationWinRate = 0.0;
  std::map<std::string, std::size_t> endReasons;
};

RunAnalytics loadRunAnalytics(const ModelRunInfo& run);

}  // namespace snake::training
