#include "snake/training/run_catalog.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace snake::training {
namespace {

namespace fs = std::filesystem;
constexpr std::size_t kMaximumMetricSamples = 512;

using Properties = std::unordered_map<std::string, std::string>;

Properties ReadProperties(const fs::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Could not read run metadata: " + path.string());
  }
  Properties properties;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const std::size_t separator = line.find('=');
    if (separator == std::string::npos || separator == 0) {
      throw std::runtime_error("Malformed run metadata: " + path.string());
    }
    properties.insert_or_assign(line.substr(0, separator),
                                line.substr(separator + 1));
  }
  if (!input.eof()) {
    throw std::runtime_error("Could not finish reading run metadata: " +
                             path.string());
  }
  return properties;
}

void WriteProperties(const fs::path& path, const Properties& properties) {
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
      throw std::runtime_error("Could not write run metadata: " +
                               temporary.string());
    }
    for (const auto& [key, value] : properties) {
      output << key << '=' << value << '\n';
    }
    output.flush();
    if (!output) {
      throw std::runtime_error("Could not flush run metadata: " +
                               temporary.string());
    }
  }
  std::error_code error;
  fs::rename(temporary, path, error);
  if (error) {
    fs::remove(path, error);
    error.clear();
    fs::rename(temporary, path, error);
    if (error) {
      throw fs::filesystem_error("Could not update run metadata", temporary,
                                 path, error);
    }
  }
}

void RemoveRunDirectory(const fs::path& path, const std::string& modelName,
                        const std::string& runId) {
  if (path.empty()) {
    return;
  }
  if (path.filename() != runId ||
      path.parent_path().filename() != modelName ||
      modelName.empty() || runId.empty() ||
      fs::path(modelName).filename() != modelName ||
      fs::path(runId).filename() != runId) {
    throw std::invalid_argument("Run directory is outside its expected folder");
  }
  std::error_code error;
  const fs::file_status status = fs::symlink_status(path, error);
  if (error == std::errc::no_such_file_or_directory ||
      status.type() == fs::file_type::not_found) {
    return;
  }
  if (error) {
    throw fs::filesystem_error("Could not inspect run directory", path, error);
  }
  if (fs::is_symlink(status) || !fs::is_directory(status)) {
    throw std::runtime_error("Run path is not a regular directory: " +
                             path.string());
  }
  fs::remove_all(path);
}

fs::path ResolvePointer(const fs::path& directory, const char* pointerName);

void WritePointer(const fs::path& path, const std::string& value) {
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
      throw std::runtime_error("Could not write checkpoint pointer: " +
                               temporary.string());
    }
    output << value << '\n';
    output.flush();
    if (!output) {
      throw std::runtime_error("Could not flush checkpoint pointer: " +
                               temporary.string());
    }
  }
  std::error_code error;
  fs::rename(temporary, path, error);
  if (error) {
    fs::remove(path, error);
    error.clear();
    fs::rename(temporary, path, error);
    if (error) {
      throw fs::filesystem_error("Could not update checkpoint pointer",
                                 temporary, path, error);
    }
  }
}

void UpdateGlobalLatestPointer(const fs::path& modelRoot,
                               const std::string& removedRunId) {
  const fs::path pointerPath = modelRoot / "latest.txt";
  if (!fs::exists(pointerPath)) {
    return;
  }
  std::ifstream input(pointerPath);
  std::string current;
  if (!input || !std::getline(input, current) || current.empty()) {
    throw std::runtime_error("Could not read model latest pointer: " +
                             pointerPath.string());
  }
  const fs::path relative(current);
  if (relative.is_absolute() || relative.begin() == relative.end()) {
    throw std::runtime_error("Invalid model latest pointer: " +
                             pointerPath.string());
  }
  for (const fs::path& component : relative) {
    if (component == "..") {
      throw std::runtime_error("Model latest pointer escapes its folder: " +
                               pointerPath.string());
    }
  }
  if (*relative.begin() != removedRunId) {
    return;
  }

  std::vector<fs::directory_entry> candidates;
  for (const fs::directory_entry& entry : fs::directory_iterator(modelRoot)) {
    if (entry.is_directory() &&
        entry.path().filename() != removedRunId &&
        fs::exists(entry.path() / "latest.txt")) {
      candidates.push_back(entry);
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const fs::directory_entry& left,
               const fs::directory_entry& right) {
              return left.path().filename().string() >
                     right.path().filename().string();
            });
  if (!candidates.empty()) {
    const fs::path checkpoint =
        ResolvePointer(candidates.front().path(), "latest.txt");
    WritePointer(pointerPath,
                 (candidates.front().path().filename() /
                  checkpoint.filename())
                     .generic_string());
    return;
  }
  fs::remove(pointerPath);
}

void RemoveEmptyModelRoot(const fs::path& modelRoot,
                          const std::string& modelName) {
  if (modelRoot.filename() != modelName) {
    throw std::invalid_argument("Model directory is outside its expected root");
  }
  std::error_code error;
  const fs::file_status status = fs::symlink_status(modelRoot, error);
  if (error == std::errc::no_such_file_or_directory ||
      status.type() == fs::file_type::not_found) {
    return;
  }
  if (error) {
    throw fs::filesystem_error("Could not inspect model directory", modelRoot,
                               error);
  }
  if (fs::is_symlink(status) || !fs::is_directory(status)) {
    throw std::runtime_error("Model path is not a regular directory: " +
                             modelRoot.string());
  }
  if (fs::is_empty(modelRoot)) {
    fs::remove(modelRoot);
  }
}

std::string Property(const Properties& properties, const std::string& key,
                     std::string fallback = {}) {
  const auto found = properties.find(key);
  return found == properties.end() ? std::move(fallback) : found->second;
}

int IntegerProperty(const Properties& properties, const std::string& key,
                    int fallback) {
  const auto found = properties.find(key);
  if (found == properties.end()) {
    return fallback;
  }
  std::size_t consumed = 0;
  const int value = std::stoi(found->second, &consumed);
  if (consumed != found->second.size()) {
    throw std::runtime_error("Invalid integer in model metadata: " + key);
  }
  return value;
}

std::vector<std::string> ParseCsvRow(const std::string& line) {
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false;
  for (std::size_t index = 0; index < line.size(); ++index) {
    const char character = line[index];
    if (quoted) {
      if (character == '"' && index + 1 < line.size() &&
          line[index + 1] == '"') {
        field.push_back('"');
        ++index;
      } else if (character == '"') {
        quoted = false;
      } else {
        field.push_back(character);
      }
    } else if (character == ',' && !quoted) {
      fields.push_back(std::move(field));
      field.clear();
    } else if (character == '"' && field.empty()) {
      quoted = true;
    } else {
      field.push_back(character);
    }
  }
  if (quoted) {
    throw std::runtime_error("Malformed quoted field in training CSV");
  }
  fields.push_back(std::move(field));
  return fields;
}

std::unordered_map<std::string, std::size_t> HeaderColumns(
    const std::vector<std::string>& header) {
  std::unordered_map<std::string, std::size_t> columns;
  for (std::size_t index = 0; index < header.size(); ++index) {
    columns.emplace(header[index], index);
  }
  return columns;
}

std::size_t RequiredColumn(
    const std::unordered_map<std::string, std::size_t>& columns,
    const std::string& name) {
  const auto found = columns.find(name);
  if (found == columns.end()) {
    throw std::runtime_error("Training CSV is missing column: " + name);
  }
  return found->second;
}

const std::string& Field(const std::vector<std::string>& row,
                         std::size_t column) {
  if (column >= row.size()) {
    throw std::runtime_error("Training CSV row has fewer fields than its header");
  }
  return row[column];
}

double Number(const std::string& text, const std::string& fieldName) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::runtime_error("Invalid numeric value in CSV column: " +
                             fieldName);
  }
  return value;
}

std::uint64_t UnsignedNumber(const std::string& text,
                             const std::string& fieldName) {
  if (text.empty() ||
      !std::all_of(text.begin(), text.end(),
                   [](char character) {
                     return character >= '0' && character <= '9';
                   })) {
    throw std::runtime_error("Invalid integer value in CSV column: " +
                             fieldName);
  }
  std::size_t consumed = 0;
  const unsigned long long value = std::stoull(text, &consumed);
  if (consumed != text.size()) {
    throw std::runtime_error("Invalid integer value in CSV column: " +
                             fieldName);
  }
  return static_cast<std::uint64_t>(value);
}

fs::path ResolvePointer(const fs::path& directory, const char* pointerName) {
  const fs::path pointerPath = directory / pointerName;
  if (!fs::exists(pointerPath)) {
    return {};
  }
  std::ifstream input(pointerPath);
  if (!input) {
    throw std::runtime_error("Could not read checkpoint pointer: " +
                             pointerPath.string());
  }
  std::string value;
  if (!std::getline(input, value) || value.empty()) {
    throw std::runtime_error("Checkpoint pointer is empty: " +
                             pointerPath.string());
  }
  const fs::path relative(value);
  if (relative.is_absolute()) {
    throw std::runtime_error("Checkpoint pointer must be relative: " +
                             pointerPath.string());
  }
  for (const fs::path& component : relative) {
    if (component == "..") {
      throw std::runtime_error("Checkpoint pointer escapes its run directory: " +
                               pointerPath.string());
    }
  }
  const fs::path checkpoint = (directory / relative).lexically_normal();
  if (!fs::is_regular_file(checkpoint)) {
    throw std::runtime_error("Checkpoint pointer target is missing: " +
                             checkpoint.string());
  }
  return checkpoint;
}

std::uint64_t CheckpointIteration(const fs::path& checkpoint) {
  const std::string stem = checkpoint.stem().string();
  const std::size_t separator = stem.find_last_of('-');
  if (separator == std::string::npos || separator + 1 == stem.size()) {
    return 0;
  }
  const std::string suffix = stem.substr(separator + 1);
  try {
    return UnsignedNumber(suffix, "checkpoint iteration");
  } catch (const std::exception&) {
    const std::size_t firstDigit = stem.find_first_of("0123456789");
    if (firstDigit == std::string::npos) {
      return 0;
    }
    std::size_t end = firstDigit;
    while (end < stem.size() && stem[end] >= '0' && stem[end] <= '9') {
      ++end;
    }
    return UnsignedNumber(stem.substr(firstDigit, end - firstDigit),
                          "checkpoint iteration");
  }
}

std::string LegacyTrainedAt(const std::string& runId) {
  if (runId.size() < 15) {
    return runId;
  }
  return runId.substr(0, 4) + "-" + runId.substr(4, 2) + "-" +
         runId.substr(6, 2) + "T" + runId.substr(9, 2) + ":" +
         runId.substr(11, 2) + ":" + runId.substr(13, 2) + "Z";
}

ModelRunInfo ReadRun(const fs::path& modelDirectory,
                     const fs::path& checkpointDirectory,
                     const fs::path& runsRoot) {
  ModelRunInfo run;
  run.modelName = modelDirectory.filename().string();
  run.runId = checkpointDirectory.filename().string();
  run.checkpointDirectory = checkpointDirectory;
  run.runDirectory = runsRoot / run.modelName / run.runId;

  const fs::path metadataPath = checkpointDirectory / "model.info";
  const fs::path legacyConfig = run.runDirectory / "config.txt";
  Properties properties;
  if (fs::is_regular_file(metadataPath)) {
    properties = ReadProperties(metadataPath);
  } else if (fs::is_regular_file(legacyConfig)) {
    properties = ReadProperties(legacyConfig);
  }
  run.displayName = Property(properties, "display_name", run.modelName);
  run.trainedAtUtc =
      Property(properties, "created_at_utc", LegacyTrainedAt(run.runId));
  run.device = Property(properties, "device", "Unknown");
  run.boardWidth = IntegerProperty(properties, "board_width", 10);
  run.boardHeight = IntegerProperty(properties, "board_height", 10);
  run.obstacleDensityPercent =
      IntegerProperty(properties, "obstacle_density_percent", 0);
  run.initialSnakeLength =
      IntegerProperty(properties, "initial_snake_length", 3);
  run.maximumInitialSnakeLength =
      IntegerProperty(properties, "maximum_initial_snake_length",
                      run.initialSnakeLength);
  run.bestCheckpoint = ResolvePointer(checkpointDirectory, "best.txt");
  run.latestCheckpoint = ResolvePointer(checkpointDirectory, "latest.txt");
  run.bestIteration = run.bestCheckpoint.empty()
                          ? 0
                          : CheckpointIteration(run.bestCheckpoint);
  run.latestIteration = run.latestCheckpoint.empty()
                            ? 0
                            : CheckpointIteration(run.latestCheckpoint);
  return run;
}

void ThinMetricSamples(std::vector<MetricSample>& samples,
                       std::size_t& stride) {
  if (samples.size() < kMaximumMetricSamples) {
    return;
  }
  std::vector<MetricSample> reduced;
  reduced.reserve(kMaximumMetricSamples / 2);
  for (std::size_t index = 0; index < samples.size(); index += 2) {
    reduced.push_back(samples[index]);
  }
  samples = std::move(reduced);
  stride *= 2;
}

}  // namespace

std::vector<ModelRunInfo> discoverModelRuns(const fs::path& checkpointsRoot,
                                            const fs::path& runsRoot) {
  std::vector<ModelRunInfo> runs;
  std::set<std::string> seenRuns;
  const auto scanRoot = [&](const fs::path& root) {
    if (!fs::exists(root)) {
      return;
    }
    const fs::file_status rootStatus = fs::symlink_status(root);
    if (fs::is_symlink(rootStatus) || !fs::is_directory(rootStatus)) {
      throw std::runtime_error("Run root is not a directory: " + root.string());
    }
    for (const fs::directory_entry& modelEntry :
         fs::directory_iterator(root)) {
      if (modelEntry.is_symlink() || !modelEntry.is_directory()) {
        continue;
      }
      for (const fs::directory_entry& runEntry :
           fs::directory_iterator(modelEntry.path())) {
        if (runEntry.is_symlink() || !runEntry.is_directory()) {
          continue;
        }
        const fs::path directory = runEntry.path();
        if (!fs::exists(directory / "best.txt") &&
            !fs::exists(directory / "latest.txt")) {
          continue;
        }
        const std::string key = modelEntry.path().filename().string() + "/" +
                                directory.filename().string();
        if (seenRuns.insert(key).second) {
          runs.push_back(ReadRun(modelEntry.path(), directory, runsRoot));
        }
      }
    }
  };
  scanRoot(checkpointsRoot);
  if (checkpointsRoot.lexically_normal() != runsRoot.lexically_normal()) {
    scanRoot(runsRoot);
  }
  std::sort(runs.begin(), runs.end(),
            [](const ModelRunInfo& left, const ModelRunInfo& right) {
              if (left.trainedAtUtc != right.trainedAtUtc) {
                return left.trainedAtUtc > right.trainedAtUtc;
              }
              if (left.modelName != right.modelName) {
                return left.modelName < right.modelName;
              }
              return left.runId > right.runId;
            });
  return runs;
}

fs::path checkpointPath(const ModelRunInfo& run, CheckpointKind kind) {
  const fs::path& path = kind == CheckpointKind::Best
                             ? run.bestCheckpoint
                             : run.latestCheckpoint;
  if (path.empty()) {
    throw std::runtime_error(kind == CheckpointKind::Best
                                 ? "This run has no best checkpoint yet"
                                 : "This run has no latest checkpoint yet");
  }
  return path;
}

void renameModelRun(const ModelRunInfo& run,
                    const std::string& displayName) {
  if (displayName.empty() ||
      std::all_of(displayName.begin(), displayName.end(),
                  [](unsigned char character) {
                    return std::isspace(character) != 0;
                  }) ||
      displayName.size() > 64 ||
      std::any_of(displayName.begin(), displayName.end(),
                  [](unsigned char character) {
                    return character < 32 || character == 127;
                  })) {
    throw std::invalid_argument(
        "Run name must contain 1-64 printable characters");
  }
  Properties properties;
  const fs::path metadataPath = run.checkpointDirectory / "model.info";
  const fs::path configPath = run.runDirectory / "config.txt";
  if (fs::is_regular_file(metadataPath)) {
    properties = ReadProperties(metadataPath);
  } else if (fs::is_regular_file(configPath)) {
    properties = ReadProperties(configPath);
  }
  properties.insert_or_assign("display_name", displayName);
  WriteProperties(metadataPath, properties);
}

void deleteModelRun(const ModelRunInfo& run) {
  const fs::path runModelRoot = run.runDirectory.parent_path();
  const fs::path checkpointModelRoot = run.checkpointDirectory.parent_path();
  UpdateGlobalLatestPointer(runModelRoot, run.runId);
  if (checkpointModelRoot != runModelRoot) {
    UpdateGlobalLatestPointer(checkpointModelRoot, run.runId);
  }
  RemoveRunDirectory(run.runDirectory, run.modelName, run.runId);
  if (run.checkpointDirectory != run.runDirectory) {
    RemoveRunDirectory(run.checkpointDirectory, run.modelName, run.runId);
  }
  RemoveEmptyModelRoot(runModelRoot, run.modelName);
  if (checkpointModelRoot != runModelRoot) {
    RemoveEmptyModelRoot(checkpointModelRoot, run.modelName);
  }
}

RunAnalytics loadRunAnalytics(const ModelRunInfo& run) {
  RunAnalytics analytics;
  double configuredLearningRate = 0.0;
  std::uint64_t configuredIterations = 0;
  const fs::path configPath = run.runDirectory / "config.txt";
  if (fs::is_regular_file(configPath)) {
    const Properties config = ReadProperties(configPath);
    const auto learningRate = config.find("learning_rate");
    const auto totalIterations = config.find("total_iterations");
    if (learningRate != config.end() && totalIterations != config.end()) {
      configuredLearningRate =
          Number(learningRate->second, "learning_rate");
      configuredIterations =
          UnsignedNumber(totalIterations->second, "total_iterations");
    }
  }
  const fs::path metricsPath = run.runDirectory / "metrics.csv";
  std::ifstream metrics(metricsPath);
  if (!metrics) {
    throw std::runtime_error("Could not open training metrics: " +
                             metricsPath.string());
  }
  std::string line;
  if (!std::getline(metrics, line)) {
    throw std::runtime_error("Training metrics CSV has no header");
  }
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  const auto metricColumns = HeaderColumns(ParseCsvRow(line));
  const std::size_t iterationColumn =
      RequiredColumn(metricColumns, "iteration");
  const std::size_t speedColumn =
      RequiredColumn(metricColumns, "steps_per_second");
  const std::size_t recentRewardColumn =
      RequiredColumn(metricColumns, "recent_reward");
  const std::size_t recentScoreColumn =
      RequiredColumn(metricColumns, "recent_score");
  const std::size_t evaluationScoreColumn =
      RequiredColumn(metricColumns, "evaluation_average_score");
  const std::size_t recentWinColumn =
      RequiredColumn(metricColumns, "recent_win_rate");
  const std::size_t evaluationWinColumn =
      RequiredColumn(metricColumns, "evaluation_win_rate");
  const std::size_t recentFillColumn =
      RequiredColumn(metricColumns, "recent_fill_share");
  const std::size_t evaluationFillColumn =
      RequiredColumn(metricColumns, "evaluation_fill_share");
  const std::size_t learningRateColumn =
      RequiredColumn(metricColumns, "learning_rate");

  std::size_t stride = 1;
  MetricSample lastSample;
  while (std::getline(metrics, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const auto row = ParseCsvRow(line);
    MetricSample sample{
        UnsignedNumber(Field(row, iterationColumn), "iteration"),
        Number(Field(row, speedColumn), "steps_per_second"),
        Number(Field(row, recentRewardColumn), "recent_reward"),
        Number(Field(row, recentScoreColumn), "recent_score"),
        Number(Field(row, evaluationScoreColumn),
               "evaluation_average_score"),
        Number(Field(row, recentWinColumn), "recent_win_rate"),
        Number(Field(row, evaluationWinColumn), "evaluation_win_rate"),
        Number(Field(row, recentFillColumn), "recent_fill_share"),
        Number(Field(row, evaluationFillColumn), "evaluation_fill_share"),
        Number(Field(row, learningRateColumn), "learning_rate"),
    };
    if (sample.learningRate == 0.0 && sample.iteration > 0 &&
        configuredLearningRate > 0.0 && configuredIterations > 0) {
      const double progress = std::min(
          1.0, static_cast<double>(sample.iteration - 1) /
                   static_cast<double>(configuredIterations));
      sample.learningRate = configuredLearningRate * (1.0 - progress);
    }
    lastSample = sample;
    if (analytics.metricRows % stride == 0) {
      analytics.metrics.push_back(sample);
    }
    ++analytics.metricRows;
    ThinMetricSamples(analytics.metrics, stride);
  }
  if (!metrics.eof()) {
    throw std::runtime_error("Could not finish reading training metrics");
  }
  if (analytics.metricRows == 0) {
    throw std::runtime_error("Training metrics CSV contains no data rows");
  }
  if (analytics.metrics.empty() ||
      analytics.metrics.back().iteration != lastSample.iteration) {
    analytics.metrics.push_back(lastSample);
  }

  const fs::path episodesPath = run.runDirectory / "episodes.csv";
  std::ifstream episodes(episodesPath);
  if (!episodes) {
    throw std::runtime_error("Could not open episode log: " +
                             episodesPath.string());
  }
  if (!std::getline(episodes, line)) {
    throw std::runtime_error("Episode CSV has no header");
  }
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  const auto episodeColumns = HeaderColumns(ParseCsvRow(line));
  const std::size_t phaseColumn = RequiredColumn(episodeColumns, "phase");
  const std::size_t scoreColumn = RequiredColumn(episodeColumns, "score");
  const std::size_t wonColumn = RequiredColumn(episodeColumns, "won");
  const std::size_t stepsColumn = RequiredColumn(episodeColumns, "steps");
  const std::size_t fillColumn = RequiredColumn(episodeColumns, "fill_share");
  const std::size_t rewardColumn =
      RequiredColumn(episodeColumns, "total_reward");
  const std::size_t endReasonColumn =
      RequiredColumn(episodeColumns, "end_reason");

  double trainingScoreSum = 0.0;
  double evaluationScoreSum = 0.0;
  double trainingFillSum = 0.0;
  double evaluationFillSum = 0.0;
  double trainingStepSum = 0.0;
  double evaluationStepSum = 0.0;
  double trainingRewardSum = 0.0;
  double evaluationRewardSum = 0.0;
  while (std::getline(episodes, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const auto row = ParseCsvRow(line);
    const std::string& phase = Field(row, phaseColumn);
    const int score = static_cast<int>(Number(Field(row, scoreColumn), "score"));
    const std::string& wonValue = Field(row, wonColumn);
    if (wonValue != "0" && wonValue != "1") {
      throw std::runtime_error("Invalid win flag in episode CSV");
    }
    const bool won = wonValue == "1";
    const double steps = Number(Field(row, stepsColumn), "steps");
    const double fillShare = Number(Field(row, fillColumn), "fill_share");
    const double reward = Number(Field(row, rewardColumn), "total_reward");
    const std::string& endReason = Field(row, endReasonColumn);
    ++analytics.totalEpisodes;
    analytics.bestScore = std::max(analytics.bestScore, score);
    analytics.bestFillShare = std::max(analytics.bestFillShare, fillShare);
    if (won) {
      ++analytics.wins;
    }
    ++analytics.endReasons[endReason];
    if (phase == "training") {
      ++analytics.trainingEpisodes;
      if (won) {
        ++analytics.trainingWins;
      }
      trainingScoreSum += score;
      trainingFillSum += fillShare;
      trainingStepSum += steps;
      trainingRewardSum += reward;
    } else if (phase == "evaluation") {
      ++analytics.evaluationEpisodes;
      if (won) {
        ++analytics.evaluationWins;
      }
      evaluationScoreSum += score;
      evaluationFillSum += fillShare;
      evaluationStepSum += steps;
      evaluationRewardSum += reward;
    } else {
      throw std::runtime_error("Unknown phase in episode CSV: " + phase);
    }
  }
  if (!episodes.eof()) {
    throw std::runtime_error("Could not finish reading episode log");
  }
  if (analytics.trainingEpisodes != 0) {
    analytics.averageTrainingScore =
        trainingScoreSum / static_cast<double>(analytics.trainingEpisodes);
    analytics.averageTrainingFillShare =
        trainingFillSum / static_cast<double>(analytics.trainingEpisodes);
    analytics.averageTrainingWinRate =
        static_cast<double>(analytics.trainingWins) /
        static_cast<double>(analytics.trainingEpisodes);
  }
  if (analytics.evaluationEpisodes != 0) {
    analytics.averageEvaluationScore =
        evaluationScoreSum / static_cast<double>(analytics.evaluationEpisodes);
    analytics.averageEvaluationFillShare =
        evaluationFillSum / static_cast<double>(analytics.evaluationEpisodes);
    analytics.averageEvaluationWinRate =
        static_cast<double>(analytics.evaluationWins) /
        static_cast<double>(analytics.evaluationEpisodes);
  }
  analytics.averageEpisodeSteps =
      analytics.totalEpisodes == 0
          ? 0.0
          : (trainingStepSum + evaluationStepSum) /
                static_cast<double>(analytics.totalEpisodes);
  analytics.averageEpisodeReward =
      analytics.totalEpisodes == 0
          ? 0.0
          : (trainingRewardSum + evaluationRewardSum) /
                static_cast<double>(analytics.totalEpisodes);
  return analytics;
}

}  // namespace snake::training
