#include "snake/training/training.hpp"

#include <torch/cuda.h>
#include <torch/mps.h>
#include <torch/serialize.h>
#include <torch/torch.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "snake/env/environment.hpp"

#if defined(__APPLE__)
#include "metal_backend.hpp"
#include "metal_ppo_graph.hpp"
#include "metal_policy.hpp"
#include "metal_rollout.hpp"
#endif

namespace snake::training {
namespace {

namespace fs = std::filesystem;

struct ActorCriticImpl : torch::nn::Module {
  ActorCriticImpl(int convolutionWidth, int hiddenSize)
      : first_(register_module(
            "first",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(
                                  snake::env::kObservationChannels,
                                  convolutionWidth / 2, 3)
                                  .padding(1)))),
        second_(register_module(
            "second",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(
                                  convolutionWidth / 2, convolutionWidth, 3)
                                  .padding(1)))),
        third_(register_module(
            "third",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(
                                  convolutionWidth, convolutionWidth, 3)
                                  .padding(1)))),
        shared_(register_module(
            "shared",
            torch::nn::Linear(
                convolutionWidth *
                        static_cast<int>(snake::env::kObservationCellCount) +
                    static_cast<int>(snake::env::kObservationFeatureCount),
                hiddenSize))),
        policy_(register_module(
            "policy", torch::nn::Linear(hiddenSize, snake::env::kActionCount))),
        value_(register_module("value", torch::nn::Linear(hiddenSize, 1))) {}

  std::pair<torch::Tensor, torch::Tensor> forward(
      const torch::Tensor& grid, const torch::Tensor& features) {
    auto encoded = first_->forward(grid);
    torch::relu_(encoded);
    encoded = second_->forward(encoded);
    torch::relu_(encoded);
    encoded = third_->forward(encoded);
    torch::relu_(encoded);
    encoded = torch::flatten(encoded, 1);
    auto shared = shared_->forward(torch::cat({encoded, features}, 1));
    torch::relu_(shared);
    return {policy_->forward(shared), value_->forward(shared).squeeze(1)};
  }

  torch::nn::Conv2d first_{nullptr};
  torch::nn::Conv2d second_{nullptr};
  torch::nn::Conv2d third_{nullptr};
  torch::nn::Linear shared_{nullptr};
  torch::nn::Linear policy_{nullptr};
  torch::nn::Linear value_{nullptr};
};
TORCH_MODULE(ActorCritic);

class TrainingRng {
 public:
  explicit TrainingRng(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    std::uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
  }

  std::size_t below(std::size_t bound) {
    if (bound == 0) {
      throw std::invalid_argument("Cannot sample from an empty range");
    }
    const auto unsignedBound = static_cast<std::uint64_t>(bound);
    const std::uint64_t threshold = (0U - unsignedBound) % unsignedBound;
    std::uint64_t value = 0;
    do {
      value = next();
    } while (value < threshold);
    return static_cast<std::size_t>(value % unsignedBound);
  }

  double unit() {
    return static_cast<double>(next() >> 11U) *
           (1.0 / 9007199254740992.0);
  }

  std::uint64_t state() const noexcept { return state_; }
  void setState(std::uint64_t state) noexcept { state_ = state; }

 private:
  std::uint64_t state_;
};

struct Transition {
  snake::env::Observation observation;
  std::int64_t action = 0;
  float oldLogProbability = 0.0F;
  float value = 0.0F;
  float reward = 0.0F;
  bool done = false;
  bool policyValid = true;
  float advantage = 0.0F;
  float returnValue = 0.0F;
};

struct ActionBatch {
  std::vector<snake::game::Action> actions;
  std::vector<float> logProbabilities;
  std::vector<float> values;
  std::vector<bool> policyValid;
};

struct DeviceChoice {
  torch::Device device;
  std::string name;
};

struct TensorBatch {
  torch::Tensor grid;
  torch::Tensor features;
  torch::Tensor masks;
};

struct PackedTensorBatch {
  torch::Tensor grid;
  torch::Tensor features;
  torch::Tensor masks;
};

DeviceChoice ChooseDevice(Device requested) {
  const bool cudaAvailable = torch::cuda::is_available();
  const bool mpsAvailable = torch::mps::is_available();
  switch (requested) {
    case Device::Auto:
      if (cudaAvailable) {
        return {torch::Device(torch::kCUDA), "CUDA"};
      }
      if (mpsAvailable) {
        return {torch::Device(torch::kMPS), "MPS"};
      }
      return {torch::Device(torch::kCPU), "CPU"};
    case Device::CPU:
      return {torch::Device(torch::kCPU), "CPU"};
    case Device::CUDA:
      if (!cudaAvailable) {
        throw std::runtime_error("CUDA was selected but LibTorch reports it unavailable");
      }
      return {torch::Device(torch::kCUDA), "CUDA"};
    case Device::MPS:
      if (!mpsAvailable) {
        throw std::runtime_error("MPS was selected but LibTorch reports it unavailable");
      }
      return {torch::Device(torch::kMPS), "MPS"};
    case Device::Metal:
      throw std::runtime_error(
          "The GPU-resident Metal training path is not available yet");
  }
  throw std::invalid_argument("Invalid training device");
}

template <typename ObservationAt, typename ActionMaskAt>
PackedTensorBatch MakePackedTensorBatch(std::size_t count,
                                        ObservationAt observationAt,
                                        ActionMaskAt actionMaskAt,
                                        const torch::Device& device) {
  const std::int64_t batchSize = static_cast<std::int64_t>(count);
  std::vector<std::uint8_t> grid;
  std::vector<float> features;
  std::vector<std::uint8_t> masks;
  grid.reserve(count * snake::env::kObservationChannels *
               snake::env::kObservationCellCount);
  features.reserve(count *
                   snake::env::kObservationFeatureCount);
  masks.reserve(count * snake::env::kActionCount);
  for (std::size_t index = 0; index < count; ++index) {
    const snake::env::Observation& observation = observationAt(index);
    grid.insert(grid.end(), observation.grid.begin(), observation.grid.end());
    features.insert(features.end(), observation.features.begin(),
                    observation.features.end());
    for (const bool safe : actionMaskAt(index)) {
      masks.push_back(safe ? 1U : 0U);
    }
  }

  auto gridTensor =
      torch::from_blob(
          grid.data(),
          {batchSize,
           static_cast<std::int64_t>(snake::env::kObservationChannels),
           static_cast<std::int64_t>(snake::env::kObservationSide),
           static_cast<std::int64_t>(snake::env::kObservationSide)},
          torch::TensorOptions().dtype(torch::kUInt8))
          .clone()
          .to(device);
  auto featureTensor =
      torch::from_blob(
          features.data(),
          {batchSize, static_cast<std::int64_t>(
                          snake::env::kObservationFeatureCount)},
          torch::TensorOptions().dtype(torch::kFloat32))
          .clone()
          .to(device);
  auto maskTensor =
      torch::from_blob(
          masks.data(),
          {batchSize,
           static_cast<std::int64_t>(snake::env::kActionCount)},
          torch::TensorOptions().dtype(torch::kUInt8))
          .clone()
          .to(device, torch::kBool);
  return {std::move(gridTensor), std::move(featureTensor),
          std::move(maskTensor)};
}

TensorBatch MakeTensorBatch(
    const std::vector<snake::env::Observation>& observations,
    const torch::Device& device) {
  PackedTensorBatch packed = MakePackedTensorBatch(
      observations.size(),
      [&observations](std::size_t index) -> const snake::env::Observation& {
        return observations[index];
      },
      [&observations](std::size_t index) -> const auto& {
        return observations[index].actionMask;
      },
      device);
  return {packed.grid.to(torch::kFloat32), std::move(packed.features),
          std::move(packed.masks)};
}

PackedTensorBatch MakeTransitionBatch(
    const std::vector<Transition>& transitions, const torch::Device& device) {
  return MakePackedTensorBatch(
      transitions.size(),
      [&transitions](std::size_t index)
          -> const snake::env::Observation& {
        return transitions[index].observation;
      },
      [&transitions](std::size_t index) {
        if (!transitions[index].policyValid) {
          return std::array<bool, snake::env::kActionCount>{true, true, true};
        }
        return transitions[index].observation.actionMask;
      },
      device);
}

std::pair<torch::Tensor, torch::Tensor> Forward(
    ActorCritic& model,
    const std::vector<snake::env::Observation>& observations,
    const torch::Device& device) {
  TensorBatch batch = MakeTensorBatch(observations, device);
  return model->forward(batch.grid, batch.features);
}

ActionBatch SelectActions(
    ActorCritic& model,
    const std::vector<snake::env::Observation>& observations,
    const torch::Device& device, TrainingRng& rng, bool deterministic) {
  c10::InferenceMode inferenceMode;
  TensorBatch batch = MakeTensorBatch(observations, device);
  auto [logits, values] = model->forward(batch.grid, batch.features);
  const torch::Tensor probabilities =
      torch::softmax(logits.masked_fill(~batch.masks, -1.0e9), 1);
  const torch::Tensor outputs =
      torch::cat({probabilities, values.unsqueeze(1)}, 1)
          .to(torch::kCPU)
          .contiguous();
  const float* outputData = outputs.data_ptr<float>();
  constexpr std::size_t kOutputWidth = snake::env::kActionCount + 1;

  ActionBatch result;
  result.actions.reserve(observations.size());
  result.logProbabilities.reserve(observations.size());
  result.values.reserve(observations.size());
  result.policyValid.reserve(observations.size());
  for (std::size_t row = 0; row < observations.size(); ++row) {
    const float* rowOutputs = outputData + row * kOutputWidth;
    const auto& mask = observations[row].actionMask;
    const bool anySafe = std::any_of(mask.begin(), mask.end(),
                                     [](bool safe) { return safe; });
    result.values.push_back(rowOutputs[snake::env::kActionCount]);
    result.policyValid.push_back(anySafe);
    if (!anySafe) {
      // The environment records this as a forced terminal transition. It is
      // excluded from the policy loss but still trains the value estimate.
      result.actions.push_back(snake::game::Action::Straight);
      result.logProbabilities.push_back(0.0F);
      continue;
    }

    const float* rowProbabilities = rowOutputs;
    std::size_t selected = 0;
    if (deterministic) {
      for (std::size_t action = 1; action < snake::env::kActionCount; ++action) {
        if (rowProbabilities[action] > rowProbabilities[selected]) {
          selected = action;
        }
      }
    } else {
      const double sample = rng.unit();
      double cumulative = 0.0;
      std::size_t lastSafeAction = 0;
      for (std::size_t action = 0; action < snake::env::kActionCount; ++action) {
        if (!mask[action]) {
          continue;
        }
        lastSafeAction = action;
        cumulative += rowProbabilities[action];
        if (sample < cumulative) {
          selected = action;
          break;
        }
      }
      if (sample >= cumulative) {
        selected = lastSafeAction;
      }
    }
    result.actions.push_back(static_cast<snake::game::Action>(selected));
    result.logProbabilities.push_back(
        std::log(std::max(rowProbabilities[selected], 1.0e-12F)));
  }
  return result;
}

std::vector<float> EvaluateValues(
    ActorCritic& model,
    const std::vector<snake::env::Observation>& observations,
    const torch::Device& device) {
  c10::InferenceMode inferenceMode;
  auto [unusedLogits, values] = Forward(model, observations, device);
  static_cast<void>(unusedLogits);
  const torch::Tensor cpuValues = values.to(torch::kCPU).contiguous();
  const float* data = cpuValues.data_ptr<float>();
  return {data, data + observations.size()};
}

torch::Tensor FloatTensor(const std::vector<float>& values,
                          const torch::Device& device) {
  return torch::from_blob(
             const_cast<float*>(values.data()),
             {static_cast<std::int64_t>(values.size())},
             torch::TensorOptions().dtype(torch::kFloat32))
      .clone()
      .to(device);
}

torch::Tensor IntTensor(const std::vector<std::int64_t>& values,
                        const torch::Device& device) {
  return torch::from_blob(
             const_cast<std::int64_t*>(values.data()),
             {static_cast<std::int64_t>(values.size())},
             torch::TensorOptions().dtype(torch::kInt64))
      .clone()
      .to(device);
}

void ComputeAdvantages(std::vector<Transition>& transitions,
                       std::size_t environmentCount, int rolloutSteps,
                       const std::vector<float>& bootstrapValues,
                       const TrainingConfig& config) {
  std::vector<float> generalizedAdvantage(environmentCount, 0.0F);
  for (int time = rolloutSteps - 1; time >= 0; --time) {
    for (std::size_t environment = 0; environment < environmentCount;
         ++environment) {
      const std::size_t index =
          static_cast<std::size_t>(time) * environmentCount + environment;
      Transition& transition = transitions[index];
      const bool terminal = transition.done;
      const float nextValue =
          terminal ? 0.0F
                   : (time == rolloutSteps - 1
                          ? bootstrapValues[environment]
                          : transitions[index + environmentCount].value);
      const float continuation = terminal ? 0.0F : 1.0F;
      const float delta = transition.reward +
                          static_cast<float>(config.discount) * nextValue -
                          transition.value;
      generalizedAdvantage[environment] =
          delta + static_cast<float>(config.discount * config.gaeLambda) *
                      continuation * generalizedAdvantage[environment];
      transition.advantage = generalizedAdvantage[environment];
      transition.returnValue =
          transition.advantage + transition.value;
    }
  }
}

struct RunPaths {
  fs::path modelRoot;
  fs::path runDirectory;
  fs::path checkpointDirectory;
  fs::path metricsFile;
  fs::path episodesFile;
  std::string runId;
};

std::string Timestamp() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &time);
#else
  gmtime_r(&time, &utc);
#endif
  std::ostringstream result;
  result << std::put_time(&utc, "%Y%m%d-%H%M%S");
  return result.str();
}

RunPaths CreateRunPaths(const TrainingConfig& config) {
  const fs::path modelRoot = fs::path("runs") / config.modelName;
  fs::create_directories(modelRoot);
  const fs::path legacyModelRoot =
      fs::path("checkpoints") / config.modelName;

  const std::string baseRunId = Timestamp() + "-seed" +
                                std::to_string(config.seed);
  std::string runId = baseRunId;
  for (std::uint32_t suffix = 1;
       fs::exists(modelRoot / runId) || fs::exists(legacyModelRoot / runId);
       ++suffix) {
    runId = baseRunId + "-" + std::to_string(suffix);
  }
  const fs::path runDirectory = modelRoot / runId;
  const fs::path checkpointDirectory = runDirectory;
  fs::create_directories(runDirectory);
  return {modelRoot, runDirectory, checkpointDirectory,
          runDirectory / "metrics.csv", runDirectory / "episodes.csv",
          runId};
}

std::string TimestampUtc() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &time);
#else
  gmtime_r(&time, &utc);
#endif
  std::ostringstream result;
  result << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return result.str();
}

void WriteModelMetadata(const fs::path& path, const TrainingConfig& config,
                        const std::string& deviceName,
                        const std::string& runId) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Could not create model metadata");
  }
  output << "display_name=" << config.modelName << '\n'
         << "model_name=" << config.modelName << '\n'
         << "run_id=" << runId << '\n'
         << "created_at_utc=" << TimestampUtc() << '\n'
         << "device=" << deviceName << '\n'
         << "seed=" << config.seed << '\n'
         << "board_width=" << config.boardWidth << '\n'
         << "board_height=" << config.boardHeight << '\n'
         << "obstacle_density_percent=" << config.obstacleDensityPercent
         << '\n'
         << "initial_snake_length=" << config.initialSnakeLength << '\n'
         << "maximum_initial_snake_length="
         << config.maximumInitialSnakeLength << '\n'
         << "curriculum_enabled=" << config.curriculumEnabled << '\n'
         << "convolution_width=" << config.convolutionWidth << '\n'
         << "hidden_size=" << config.hiddenSize << '\n'
         << "metadata_version=1\n"
         << "model_version=1\n"
         << "observation_version=1\n";
  if (!output) {
    throw std::runtime_error("Could not write model metadata");
  }
}

void WriteMetadata(const fs::path& path, const TrainingConfig& config,
                   const std::string& deviceName) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Could not create training configuration log");
  }
  output << "model_name=" << config.modelName << '\n'
         << "device=" << deviceName << '\n'
         << "seed=" << config.seed << '\n'
         << "environment_count=" << config.environmentCount << '\n'
         << "cpu_threads=" << config.cpuThreads << '\n'
         << "rollout_steps=" << config.rolloutSteps << '\n'
         << "total_iterations=" << config.totalIterations << '\n'
         << "ppo_epochs=" << config.ppoEpochs << '\n'
         << "minibatch_size=" << config.minibatchSize << '\n'
         << "board_width=" << config.boardWidth << '\n'
         << "board_height=" << config.boardHeight << '\n'
         << "obstacle_density_percent=" << config.obstacleDensityPercent << '\n'
         << "initial_snake_length=" << config.initialSnakeLength << '\n'
         << "maximum_initial_snake_length="
         << config.maximumInitialSnakeLength << '\n'
         << "curriculum_enabled=" << config.curriculumEnabled << '\n'
         << "convolution_width=" << config.convolutionWidth << '\n'
         << "hidden_size=" << config.hiddenSize << '\n'
         << "model_version=1\n"
         << "observation_version=1\n"
         << "learning_rate=" << config.learningRate << '\n'
         << "discount=" << config.discount << '\n'
         << "gae_lambda=" << config.gaeLambda << '\n'
         << "clip_range=" << config.clipRange << '\n'
         << "entropy_coefficient=" << config.entropyCoefficient << '\n'
         << "value_coefficient=" << config.valueCoefficient << '\n'
         << "maximum_gradient_norm=" << config.maximumGradientNorm << '\n'
         << "food_reward=" << config.foodReward << '\n'
         << "loss_reward=" << config.lossReward << '\n'
         << "win_bonus=" << config.winBonus << '\n'
         << "evaluation_interval=" << config.evaluationInterval << '\n'
         << "evaluation_episodes=" << config.evaluationEpisodes << '\n'
         << "checkpoint_interval=" << config.checkpointInterval << '\n'
         << "resume_latest=" << config.resumeLatest << '\n';
  if (!output) {
    throw std::runtime_error("Could not write training configuration log");
  }
}

void WritePointer(const fs::path& path, const std::string& value) {
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
      throw std::runtime_error("Could not write checkpoint pointer");
    }
    output << value << '\n';
    output.flush();
    if (!output) {
      throw std::runtime_error("Could not flush checkpoint pointer");
    }
  }
  std::error_code error;
  fs::rename(temporary, path, error);
  if (error) {
    fs::remove(path, error);
    error.clear();
    fs::rename(temporary, path, error);
    if (error) {
      throw std::filesystem::filesystem_error(
          "Could not update checkpoint pointer", temporary, path, error);
    }
  }
}

fs::path LatestCheckpoint(const fs::path& modelRoot,
                          const fs::path& legacyModelRoot) {
  fs::path checkpointRoot = modelRoot;
  if (!fs::exists(checkpointRoot / "latest.txt") &&
      fs::exists(legacyModelRoot / "latest.txt")) {
    checkpointRoot = legacyModelRoot;
  }
  std::ifstream input(checkpointRoot / "latest.txt");
  std::string relative;
  if (!input || !std::getline(input, relative) || relative.empty()) {
    throw std::runtime_error("No resumable checkpoint exists for this model");
  }
  const fs::path relativePath(relative);
  if (relativePath.is_absolute()) {
    throw std::runtime_error("Checkpoint pointer contains an absolute path");
  }
  for (const fs::path& component : relativePath) {
    if (component == "..") {
      throw std::runtime_error("Checkpoint pointer escapes its model folder");
    }
  }
  const fs::path checkpoint = checkpointRoot / relativePath;
  if (!fs::is_regular_file(checkpoint)) {
    throw std::runtime_error("The latest checkpoint file is missing");
  }
  return checkpoint;
}

void SaveCheckpoint(const fs::path& path, const fs::path& modelRoot,
                   const fs::path& checkpointDirectory, ActorCritic& model,
                   torch::optim::Adam& optimizer,
                   const TrainingConfig& config, std::uint64_t iteration,
                   std::uint64_t environmentSteps,
                   std::uint64_t completedEpisodes, std::uint64_t rngState,
                   int curriculumStage, int successfulEvaluations,
                   double bestFillShare, bool updateLatest) {
  torch::serialize::OutputArchive modelArchive;
  model->save(modelArchive);
  torch::serialize::OutputArchive optimizerArchive;
  optimizer.save(optimizerArchive);

  torch::serialize::OutputArchive archive;
  archive.write("model", modelArchive);
  archive.write("optimizer", optimizerArchive);
  archive.write("model_version", torch::tensor(std::int64_t{1}));
  archive.write("observation_version", torch::tensor(std::int64_t{1}));
  archive.write("convolution_width",
                torch::tensor(static_cast<std::int64_t>(
                    config.convolutionWidth)));
  archive.write("hidden_size",
                torch::tensor(static_cast<std::int64_t>(config.hiddenSize)));
  archive.write("iteration",
                torch::tensor(static_cast<std::int64_t>(iteration)));
  archive.write("environment_steps",
                torch::tensor(static_cast<std::int64_t>(environmentSteps)));
  archive.write("completed_episodes",
                torch::tensor(static_cast<std::int64_t>(completedEpisodes)));
  archive.write("rng_state", torch::tensor(std::bit_cast<std::int64_t>(rngState)));
  archive.write("curriculum_stage",
                torch::tensor(static_cast<std::int64_t>(curriculumStage)));
  archive.write("successful_evaluations",
                torch::tensor(static_cast<std::int64_t>(successfulEvaluations)));
  archive.write("best_fill_share", torch::tensor(bestFillShare));

  const fs::path temporary = path.string() + ".tmp";
  archive.save_to(temporary.string());
  fs::rename(temporary, path);

  if (updateLatest) {
    const std::string runRelative =
        fs::relative(path, modelRoot).generic_string();
    WritePointer(checkpointDirectory / "latest.txt", path.filename().string());
    WritePointer(modelRoot / "latest.txt", runRelative);
  }
}

struct ResumeState {
  std::uint64_t iteration = 0;
  std::uint64_t environmentSteps = 0;
  std::uint64_t completedEpisodes = 0;
  std::uint64_t rngState = 1;
  int curriculumStage = 0;
  int successfulEvaluations = 0;
  double bestFillShare = 0.0;
  std::vector<std::uint64_t> policyRandomStates;
};

ResumeState LoadCheckpoint(const fs::path& path, ActorCritic& model,
                           torch::optim::Adam& optimizer,
                           const torch::Device& device,
                           const TrainingConfig& config) {
  torch::serialize::InputArchive archive;
  archive.load_from(path.string(), device);
  torch::serialize::InputArchive modelArchive;
  archive.read("model", modelArchive);
  model->load(modelArchive);
  torch::serialize::InputArchive optimizerArchive;
  archive.read("optimizer", optimizerArchive);
  optimizer.load(optimizerArchive);

  torch::Tensor modelVersion;
  torch::Tensor observationVersion;
  torch::Tensor convolutionWidth;
  torch::Tensor hiddenSize;
  torch::Tensor iteration;
  torch::Tensor environmentSteps;
  torch::Tensor completedEpisodes;
  torch::Tensor rngState;
  torch::Tensor curriculumStage;
  torch::Tensor successfulEvaluations;
  torch::Tensor bestFillShare;
  archive.read("model_version", modelVersion);
  archive.read("observation_version", observationVersion);
  archive.read("convolution_width", convolutionWidth);
  archive.read("hidden_size", hiddenSize);
  archive.read("iteration", iteration);
  archive.read("environment_steps", environmentSteps);
  archive.read("completed_episodes", completedEpisodes);
  archive.read("rng_state", rngState);
  archive.read("curriculum_stage", curriculumStage);
  archive.read("successful_evaluations", successfulEvaluations);
  archive.read("best_fill_share", bestFillShare);
  if (modelVersion.item<std::int64_t>() != 1 ||
      observationVersion.item<std::int64_t>() != 1) {
    throw std::runtime_error("Checkpoint uses an unsupported model or observation version");
  }
  if (convolutionWidth.item<std::int64_t>() != config.convolutionWidth ||
      hiddenSize.item<std::int64_t>() != config.hiddenSize) {
    throw std::runtime_error(
        "Network size differs from the selected checkpoint; match its settings to resume");
  }
  return {
      static_cast<std::uint64_t>(iteration.item<std::int64_t>()),
      static_cast<std::uint64_t>(environmentSteps.item<std::int64_t>()),
      static_cast<std::uint64_t>(completedEpisodes.item<std::int64_t>()),
      std::bit_cast<std::uint64_t>(rngState.item<std::int64_t>()),
      static_cast<int>(curriculumStage.item<std::int64_t>()),
      static_cast<int>(successfulEvaluations.item<std::int64_t>()),
      bestFillShare.item<double>(),
  };
}

snake::env::EnvironmentConfig MakeEnvironmentConfig(
    const TrainingConfig& config, int stage, std::size_t environmentCount,
    std::uint64_t seed, bool retainPreviousDifficulty) {
  snake::env::EnvironmentConfig environment;
  environment.environmentCount = environmentCount;
  environment.width = config.boardWidth;
  environment.height = config.boardHeight;
  environment.initialSnakeLength = config.initialSnakeLength;
  environment.maximumInitialSnakeLength = config.maximumInitialSnakeLength;
  environment.obstacleDensityPercent = config.obstacleDensityPercent;
  environment.seed = seed;
  environment.foodReward = config.foodReward;
  environment.lossReward = config.lossReward;
  environment.winBonus = config.winBonus;

  const auto variantForStage = [&config](int requestedStage) {
    snake::env::EnvironmentConfig::Variant variant{
        config.boardWidth,
        config.boardHeight,
        config.initialSnakeLength,
        config.maximumInitialSnakeLength,
        config.obstacleDensityPercent,
    };
    if (!config.curriculumEnabled) {
      return variant;
    }

    variant.maximumInitialSnakeLength = config.initialSnakeLength;
    if (requestedStage == 0) {
      variant.width = std::max(8, config.boardWidth - 2);
      variant.height = std::max(8, config.boardHeight - 2);
      variant.obstacleDensityPercent = 0;
    } else if (requestedStage == 1) {
      variant.obstacleDensityPercent = 0;
    } else if (requestedStage == 2) {
      variant.obstacleDensityPercent = config.obstacleDensityPercent;
    } else {
      variant.maximumInitialSnakeLength =
          config.maximumInitialSnakeLength;
    }
    return variant;
  };

  const auto currentVariant = variantForStage(stage);
  environment.width = currentVariant.width;
  environment.height = currentVariant.height;
  environment.initialSnakeLength = currentVariant.initialSnakeLength;
  environment.maximumInitialSnakeLength =
      currentVariant.maximumInitialSnakeLength;
  environment.obstacleDensityPercent =
      currentVariant.obstacleDensityPercent;
  environment.variants.reserve(environmentCount);
  for (std::size_t index = 0; index < environmentCount; ++index) {
    const bool retainEasyCase =
        retainPreviousDifficulty && config.curriculumEnabled && stage > 0 &&
        index % 4U == 0U;
    const auto variant =
        retainEasyCase ? variantForStage(stage - 1) : currentVariant;
    environment.variants.push_back(variant);
  }
  return environment;
}

double Average(const std::vector<double>& values) {
  if (values.empty()) {
    return 0.0;
  }
  return std::accumulate(values.begin(), values.end(), 0.0) /
         static_cast<double>(values.size());
}

void WriteMetricsHeader(const fs::path& path) {
  std::ofstream output(path, std::ios::trunc);
  if (!output) {
    throw std::runtime_error("Could not create the training metrics log");
  }
  output << "iteration,environment_steps,episodes,steps_per_second,"
            "recent_reward,recent_score,recent_win_rate,recent_fill_share,"
            "evaluation_win_rate,evaluation_fill_share,evaluation_average_score,"
            "best_fill_share,"
            "curriculum_stage,learning_rate\n";
}

void WriteEpisodesHeader(const fs::path& path) {
  std::ofstream output(path, std::ios::trunc);
  if (!output) {
    throw std::runtime_error("Could not create the episode log");
  }
  output << "phase,iteration,curriculum_stage,seed,width,height,obstacles,"
            "score,steps,won,fill_share,total_reward,food_reward,"
            "terminal_reward,end_reason\n";
}

const char* EventName(snake::game::Event event) {
  switch (event) {
    case snake::game::Event::None:
      return "none";
    case snake::game::Event::Moved:
      return "moved";
    case snake::game::Event::AteFood:
      return "ate_food";
    case snake::game::Event::HitWall:
      return "hit_wall";
    case snake::game::Event::HitObstacle:
      return "hit_obstacle";
    case snake::game::Event::HitSnake:
      return "hit_snake";
    case snake::game::Event::Starved:
      return "starved";
    case snake::game::Event::Won:
      return "won";
    case snake::game::Event::AlreadyFinished:
      return "already_finished";
    case snake::game::Event::Trapped:
      return "trapped";
  }
  return "unknown";
}

void AppendEpisode(std::ostream& output,
                   const snake::env::EpisodeSummary& episode,
                   const char* phase, std::uint64_t iteration,
                   int curriculumStage) {
  output << phase << ',' << iteration << ',' << curriculumStage << ','
         << episode.seed << ',' << episode.width << ',' << episode.height << ','
         << episode.obstacleCount << ',' << episode.score << ',' << episode.steps
         << ',' << episode.won << ',' << std::fixed << std::setprecision(5)
         << episode.fillShare << ',' << episode.totalReward << ','
         << episode.foodReward << ',' << episode.terminalReward << ','
         << EventName(episode.endReason) << '\n';
  if (!output) {
    throw std::runtime_error("Could not write to the episode log");
  }
}

void FlushEpisodeLog(std::ofstream& output) {
  output.flush();
  if (!output) {
    throw std::runtime_error("Could not flush the episode log");
  }
}

void AppendMetrics(const fs::path& path, const Progress& progress,
                   double learningRate) {
  std::ofstream output(path, std::ios::app);
  if (!output) {
    throw std::runtime_error("Could not append to the training metrics log");
  }
  output << progress.iteration << ',' << progress.environmentSteps << ','
         << progress.completedEpisodes << ','
         << std::fixed << std::setprecision(3)
         << progress.environmentStepsPerSecond << ','
         << progress.recentEpisodeReward << ',' << progress.recentAverageScore
         << ',' << progress.recentWinRate << ',' << progress.recentFillShare
         << ',' << progress.evaluationWinRate << ','
         << progress.evaluationFillShare << ','
         << progress.evaluationAverageScore << ',' << progress.bestFillShare
         << ',' << progress.curriculumStage << ',' << std::scientific
         << std::setprecision(6) << learningRate << std::defaultfloat << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("Could not flush the training metrics log");
  }
}

struct EvaluationResult {
  double winRate = 0.0;
  double fillShare = 0.0;
  double averageScore = 0.0;
  std::vector<snake::env::EpisodeSummary> episodes;
};

EvaluationResult Evaluate(ActorCritic& model, const TrainingConfig& config,
                          int stage, const DeviceChoice& device) {
  model->eval();
  constexpr std::uint64_t kEvaluationSeed = 0x6a09e667f3bcc909ULL;
  const std::size_t episodeCount =
      static_cast<std::size_t>(config.evaluationEpisodes);
  auto environmentConfig = MakeEnvironmentConfig(
      config, stage, episodeCount,
      kEvaluationSeed + static_cast<std::uint64_t>(stage), false);
  snake::env::VectorEnvironment environments(environmentConfig);
  TrainingRng unusedRng(kEvaluationSeed);
  std::vector<double> winRates;
  std::vector<double> fillShares;
  std::vector<double> scores;
  std::vector<snake::env::EpisodeSummary> episodes;
  std::vector<bool> episodeRecorded(episodeCount, false);
  winRates.reserve(episodeCount);
  fillShares.reserve(episodeCount);
  scores.reserve(episodeCount);

  const std::uint64_t maxStepsPerEpisode =
      static_cast<std::uint64_t>(4 * config.boardWidth * config.boardHeight +
                                 4 * (2 * config.boardWidth *
                                          config.boardHeight +
                                      5 * config.maximumInitialSnakeLength));
  std::uint64_t steps = 0;
  while (winRates.size() < episodeCount && steps < maxStepsPerEpisode * 4U) {
    ActionBatch selected = SelectActions(model, environments.observations(),
                                         device.device, unusedRng, true);
    const auto result = environments.step(selected.actions);
    for (std::size_t environment = 0; environment < result.size(); ++environment) {
      const auto& step = result[environment];
      if (!step.episode.has_value() || episodeRecorded[environment]) {
        continue;
      }
      episodeRecorded[environment] = true;
      winRates.push_back(step.episode->won ? 1.0 : 0.0);
      fillShares.push_back(step.episode->fillShare);
      scores.push_back(step.episode->score);
      episodes.push_back(*step.episode);
    }
    steps += 1;
  }
  if (winRates.size() != episodeCount) {
    throw std::runtime_error("Evaluation did not complete its requested episodes");
  }
  return {Average(winRates), Average(fillShares), Average(scores),
          std::move(episodes)};
}

#if defined(__APPLE__)
metal::PPOConfig MakeMetalPPOConfig(const TrainingConfig& config,
                                    std::size_t batchSize) {
  metal::PPOConfig result;
  result.batchSize = batchSize;
  result.convolutionWidth = static_cast<std::size_t>(config.convolutionWidth);
  result.hiddenSize = static_cast<std::size_t>(config.hiddenSize);
  result.learningRate = static_cast<float>(config.learningRate);
  result.clipRange = static_cast<float>(config.clipRange);
  result.valueCoefficient = static_cast<float>(config.valueCoefficient);
  result.entropyCoefficient = static_cast<float>(config.entropyCoefficient);
  return result;
}

std::vector<snake::game::GameConfig> CurrentGameConfigs(
    const snake::env::VectorEnvironment& environments) {
  std::vector<snake::game::GameConfig> result;
  result.reserve(environments.size());
  for (std::size_t index = 0; index < environments.size(); ++index) {
    result.push_back(environments.gameConfig(index));
  }
  return result;
}

std::size_t InitialReachableCells(const snake::game::GameConfig& config) {
  const snake::game::Game game(config);
  return game.state().snake.size() + game.reachableFreeCellCount();
}

snake::env::EpisodeSummary MetalEpisodeSummary(
    const snake::game::GameState& state,
    const snake::game::GameConfig& gameConfig,
    std::size_t initialReachableCellCount, const TrainingConfig& config) {
  const bool won = state.status == snake::game::Status::Won;
  const float foodReward = static_cast<float>(state.score) * config.foodReward;
  const float terminalReward = won ? config.winBonus : config.lossReward;
  return {
      state.score,
      state.steps,
      won,
      initialReachableCellCount == 0
          ? 0.0F
          : static_cast<float>(state.snake.size()) /
                static_cast<float>(initialReachableCellCount),
      foodReward + terminalReward,
      foodReward,
      terminalReward,
      state.endReason,
      gameConfig.seed,
      gameConfig.width,
      gameConfig.height,
      gameConfig.obstacles.size(),
  };
}

void SaveMetalCheckpoint(
    const fs::path& path, const fs::path& modelRoot,
    const fs::path& checkpointDirectory, metal::MetalPPOGraph& graph,
    const ResumeState& state, bool updateLatest) {
  graph.saveCheckpoint(path);
  const fs::path statePath = path.string() + ".state";
  const fs::path temporary = statePath.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
      throw std::runtime_error("Could not create Metal checkpoint state");
    }
    output << "SNAKE_METAL_STATE_2\n"
           << state.iteration << '\n'
           << state.environmentSteps << '\n'
           << state.completedEpisodes << '\n'
           << state.rngState << '\n'
           << state.curriculumStage << '\n'
           << state.successfulEvaluations << '\n'
           << std::setprecision(17) << state.bestFillShare << '\n'
           << state.policyRandomStates.size() << '\n';
    for (const std::uint64_t randomState : state.policyRandomStates) {
      output << randomState << '\n';
    }
    output.flush();
    if (!output) {
      throw std::runtime_error("Could not write Metal checkpoint state");
    }
  }
  std::error_code error;
  fs::rename(temporary, statePath, error);
  if (error) {
    throw fs::filesystem_error("Could not publish Metal checkpoint state",
                               temporary, statePath, error);
  }
  if (updateLatest) {
    const std::string runRelative =
        fs::relative(path, modelRoot).generic_string();
    WritePointer(checkpointDirectory / "latest.txt", path.filename().string());
    WritePointer(modelRoot / "latest.txt", runRelative);
  }
}

ResumeState ReadMetalCheckpointState(const fs::path& path) {
  std::ifstream input(path.string() + ".state");
  std::string magic;
  ResumeState state;
  if (!(input >> magic >> state.iteration >> state.environmentSteps >>
        state.completedEpisodes >> state.rngState >> state.curriculumStage >>
        state.successfulEvaluations >> state.bestFillShare) ||
      (magic != "SNAKE_METAL_STATE_1" && magic != "SNAKE_METAL_STATE_2")) {
    throw std::runtime_error(
        "Metal checkpoint is missing valid trainer state metadata");
  }
  if (magic == "SNAKE_METAL_STATE_2") {
    std::size_t stateCount = 0;
    if (!(input >> stateCount) || stateCount == 0 || stateCount > 512) {
      throw std::runtime_error(
          "Metal checkpoint contains invalid policy RNG state metadata");
    }
    state.policyRandomStates.resize(stateCount);
    for (std::uint64_t& randomState : state.policyRandomStates) {
      if (!(input >> randomState)) {
        throw std::runtime_error(
            "Metal checkpoint has incomplete policy RNG state metadata");
      }
    }
  }
  std::string trailing;
  if (input >> trailing) {
    throw std::runtime_error(
        "Metal checkpoint trainer state contains trailing data");
  }
  return state;
}

EvaluationResult EvaluateMetal(metal::MetalPPOGraph& policy,
                               const TrainingConfig& config, int stage) {
  constexpr std::uint64_t kEvaluationSeed = 0x6a09e667f3bcc909ULL;
  const std::size_t environmentCount = config.environmentCount;
  const std::size_t episodeCount =
      static_cast<std::size_t>(config.evaluationEpisodes);
  auto environmentConfig = MakeEnvironmentConfig(
      config, stage, environmentCount,
      kEvaluationSeed + static_cast<std::uint64_t>(stage), false);
  snake::env::VectorEnvironment environments(environmentConfig);
  std::vector<snake::game::GameConfig> gameConfigs =
      CurrentGameConfigs(environments);
  std::vector<std::size_t> initialReachable;
  initialReachable.reserve(environmentCount);
  for (const auto& gameConfig : gameConfigs) {
    initialReachable.push_back(InitialReachableCells(gameConfig));
  }
  metal::Batch simulator(gameConfigs);
  metal::PPOBuffers policyBuffers;
  policyBuffers.logits =
      policy.allocateSharedBuffer(environmentCount * 3U * sizeof(float));
  policyBuffers.values =
      policy.allocateSharedBuffer(environmentCount * sizeof(float));

  std::vector<double> wins;
  std::vector<double> fillShares;
  std::vector<double> scores;
  std::vector<snake::env::EpisodeSummary> episodes;
  wins.reserve(episodeCount);
  fillShares.reserve(episodeCount);
  scores.reserve(episodeCount);
  episodes.reserve(episodeCount);
  const std::uint64_t maxStepsPerEpisode =
      static_cast<std::uint64_t>(4 * config.boardWidth * config.boardHeight +
                                 4 * (2 * config.boardWidth *
                                          config.boardHeight +
                                      5 * config.maximumInitialSnakeLength));
  std::uint64_t steps = 0;
  while (episodes.size() < episodeCount &&
         steps < maxStepsPerEpisode * 4U) {
    const auto observations = simulator.deviceObservationBuffers();
    simulator.synchronize();
    policyBuffers.grid = observations.grids;
    policyBuffers.features = observations.features;
    policy.infer(policyBuffers);
    policy.synchronize();
    simulator.samplePolicyActions(policyBuffers.logits, true);
    simulator.enqueueStepFromDeviceActions();
    const auto results = simulator.waitForStepResults();
    if (std::any_of(results.begin(), results.end(),
                    [](const auto& result) { return result.done; })) {
      const auto states = simulator.states();
      for (std::size_t index = 0; index < results.size(); ++index) {
        if (!results[index].done || episodes.size() >= episodeCount) {
          continue;
        }
        const auto episode = MetalEpisodeSummary(
            states[index], gameConfigs[index], initialReachable[index], config);
        episodes.push_back(episode);
        wins.push_back(episode.won ? 1.0 : 0.0);
        fillShares.push_back(episode.fillShare);
        scores.push_back(episode.score);
        environments.resetEnvironment(index);
        gameConfigs[index] = environments.gameConfig(index);
        initialReachable[index] = InitialReachableCells(gameConfigs[index]);
        simulator.reset(index, gameConfigs[index]);
      }
    }
    ++steps;
  }
  if (episodes.size() != episodeCount) {
    throw std::runtime_error(
        "Metal evaluation did not complete its requested episodes");
  }
  return {Average(wins), Average(fillShares), Average(scores),
          std::move(episodes)};
}
#endif

}  // namespace

struct CheckpointPolicy::Impl {
  Impl(const fs::path& checkpoint, Device requestedDevice)
      : choice(ChooseDevice(requestedDevice == Device::Metal
                                ? Device::CPU
                                : requestedDevice)) {
    if (!fs::is_regular_file(checkpoint)) {
      throw std::runtime_error("Checkpoint file does not exist: " +
                               checkpoint.string());
    }

    std::ifstream checkpointHeader(checkpoint, std::ios::binary);
    std::array<char, 8> checkpointMagic{};
    checkpointHeader.read(checkpointMagic.data(), checkpointMagic.size());
    constexpr std::array<char, 8> metalMagic = {
        'S', 'N', 'K', 'M', 'T', 'L', '0', '1'};
    if (checkpointHeader &&
        checkpointMagic == metalMagic) {
#if defined(__APPLE__)
      metalPolicy =
          std::make_unique<metal::CheckpointPolicy>(checkpoint);
      savedIterationNumber = metalPolicy->iteration();
      return;
#else
      throw std::runtime_error(
          "This Metal checkpoint can only be loaded on Apple platforms");
#endif
    }
    if (requestedDevice == Device::Metal) {
      throw std::runtime_error(
          "Metal is only supported for checkpoints trained with the Metal backend");
    }

    torch::serialize::InputArchive archive;
    archive.load_from(checkpoint.string(), torch::Device(torch::kCPU));
    torch::Tensor modelVersion;
    torch::Tensor observationVersion;
    torch::Tensor convolutionWidth;
    torch::Tensor hiddenSize;
    torch::Tensor savedIteration;
    archive.read("model_version", modelVersion);
    archive.read("observation_version", observationVersion);
    archive.read("convolution_width", convolutionWidth);
    archive.read("hidden_size", hiddenSize);
    archive.read("iteration", savedIteration);
    if (modelVersion.item<std::int64_t>() != 1 ||
        observationVersion.item<std::int64_t>() != 1) {
      throw std::runtime_error(
          "Checkpoint uses an unsupported model or observation version");
    }
    const std::int64_t convolutionWidthValue =
        convolutionWidth.item<std::int64_t>();
    const std::int64_t hiddenSizeValue = hiddenSize.item<std::int64_t>();
    if (convolutionWidthValue < 8 || convolutionWidthValue > 128 ||
        convolutionWidthValue % 2 != 0 || hiddenSizeValue < 16 ||
        hiddenSizeValue > 1024) {
      throw std::runtime_error("Checkpoint contains invalid network sizes");
    }
    const std::int64_t savedIterationValue =
        savedIteration.item<std::int64_t>();
    if (savedIterationValue < 0) {
      throw std::runtime_error("Checkpoint contains an invalid iteration");
    }

    model = ActorCritic(static_cast<int>(convolutionWidthValue),
                        static_cast<int>(hiddenSizeValue));
    model->to(choice.device);
    torch::serialize::InputArchive modelArchive;
    archive.read("model", modelArchive);
    model->load(modelArchive);
    model->eval();
    savedIterationNumber = static_cast<std::uint64_t>(savedIterationValue);
  }

  game::Action action(const game::Game& game) {
#if defined(__APPLE__)
    if (metalPolicy) {
      return metalPolicy->action(game);
    }
#endif
    std::vector<snake::env::Observation> observations;
    observations.push_back(snake::env::observe(game));
    TrainingRng rng(1);
    return SelectActions(model, observations, choice.device, rng, true)
        .actions.front();
  }

  ActorCritic model{nullptr};
  DeviceChoice choice;
  std::uint64_t savedIterationNumber = 0;
#if defined(__APPLE__)
  std::unique_ptr<metal::CheckpointPolicy> metalPolicy;
#endif
};

CheckpointPolicy::CheckpointPolicy(const std::filesystem::path& checkpoint,
                                   Device device)
    : impl_(std::make_unique<Impl>(checkpoint, device)) {}

CheckpointPolicy::~CheckpointPolicy() = default;
CheckpointPolicy::CheckpointPolicy(CheckpointPolicy&&) noexcept = default;
CheckpointPolicy& CheckpointPolicy::operator=(CheckpointPolicy&&) noexcept =
    default;

game::Action CheckpointPolicy::action(const game::Game& game) {
  return impl_->action(game);
}

std::uint64_t CheckpointPolicy::iteration() const noexcept {
  return impl_->savedIterationNumber;
}

void validate(const TrainingConfig& config) {
  if (config.modelName.empty() || config.modelName.size() > 64) {
    throw std::invalid_argument("Model folder name must contain 1 to 64 characters");
  }
  if (!std::all_of(config.modelName.begin(), config.modelName.end(),
                   [](unsigned char character) {
                     return (character >= 'a' && character <= 'z') ||
                            (character >= 'A' && character <= 'Z') ||
                            (character >= '0' && character <= '9') ||
                            character == '_' || character == '-';
                   })) {
    throw std::invalid_argument(
        "Model folder name may use only letters, numbers, hyphens, and underscores");
  }
  if (config.environmentCount == 0 || config.environmentCount > 512 ||
      config.cpuThreads < 1 || config.cpuThreads > 64) {
    throw std::invalid_argument(
        "Environment count or CPU thread count is outside its supported range");
  }
  if (config.rolloutSteps < 8 || config.rolloutSteps > 4096) {
    throw std::invalid_argument("Rollout length must be between 8 and 4096");
  }
  const std::size_t rolloutSize =
      config.environmentCount * static_cast<std::size_t>(config.rolloutSteps);
  if (rolloutSize > 262144) {
    throw std::invalid_argument(
        "Environment count times rollout length exceeds the memory limit");
  }
  if (config.totalIterations <= 0 || config.totalIterations > 10000000 ||
      config.ppoEpochs <= 0 ||
      config.ppoEpochs > 32) {
    throw std::invalid_argument("Training iterations and PPO epochs must be positive");
  }
  if (config.minibatchSize <= 0 || config.minibatchSize > 2048 ||
      static_cast<std::size_t>(config.minibatchSize) > rolloutSize) {
    throw std::invalid_argument("Minibatch size must fit within one rollout");
  }
  if (config.boardWidth < 8 || config.boardWidth > 40 ||
      config.boardHeight < 8 || config.boardHeight > 40) {
    throw std::invalid_argument("Training board dimensions must be between 8 and 40");
  }
  if (config.initialSnakeLength <= 0 ||
      config.maximumInitialSnakeLength < config.initialSnakeLength ||
      config.maximumInitialSnakeLength >
          std::min(config.boardWidth - config.boardWidth / 2,
                   config.boardHeight - config.boardHeight / 2)) {
    throw std::invalid_argument("Initial snake length range is invalid");
  }
  if (config.obstacleDensityPercent < 0 ||
      config.obstacleDensityPercent > 30) {
    throw std::invalid_argument("Obstacle density must be between 0 and 30 percent");
  }
  if (config.convolutionWidth < 8 || config.convolutionWidth > 128 ||
      config.convolutionWidth % 2 != 0 || config.hiddenSize < 16 ||
      config.hiddenSize > 1024) {
    throw std::invalid_argument("Network widths are outside supported limits");
  }
  if (!std::isfinite(config.learningRate) ||
      !std::isfinite(config.discount) || !std::isfinite(config.gaeLambda) ||
      !std::isfinite(config.clipRange) ||
      !std::isfinite(config.entropyCoefficient) ||
      !std::isfinite(config.valueCoefficient) ||
      !std::isfinite(config.maximumGradientNorm) ||
      config.learningRate < 1.0e-6 || config.learningRate > 0.1 ||
      config.discount < 0.5 ||
      config.discount >= 1.0 || config.gaeLambda < 0.5 ||
      config.gaeLambda > 1.0 || config.clipRange <= 0.0 ||
      config.clipRange > 0.5 || config.entropyCoefficient < 0.0 ||
      config.entropyCoefficient > 0.2 || config.valueCoefficient < 0.0 ||
      config.valueCoefficient > 5.0 || config.maximumGradientNorm <= 0.0 ||
      config.maximumGradientNorm > 10.0) {
    throw std::invalid_argument("One or more PPO hyperparameters are invalid");
  }
  if (!std::isfinite(config.curriculumAdvanceWinRate) ||
      config.curriculumAdvanceWinRate < 0.0F ||
      config.curriculumAdvanceWinRate > 1.0F ||
      config.evaluationInterval <= 0 || config.evaluationEpisodes <= 0 ||
      config.evaluationEpisodes > 1024 || config.evaluationInterval > 100000 ||
      config.checkpointInterval <= 0 || config.checkpointInterval > 100000) {
    throw std::invalid_argument("Evaluation or checkpoint settings are invalid");
  }
  if (!std::isfinite(config.foodReward) || config.foodReward <= 0.0F ||
      !std::isfinite(config.lossReward) || config.lossReward >= 0.0F ||
      !std::isfinite(config.winBonus) || config.winBonus < 0.0F) {
    throw std::invalid_argument("Reward values must be finite and have valid signs");
  }
}

struct TrainingSession::Impl {
  mutable std::mutex mutex;
  std::condition_variable condition;
  std::thread worker;
  bool active = false;
  bool pauseRequested = false;
  bool stopRequested = false;
  Progress progress;

  void updateProgress(const std::function<void(Progress&)>& update) {
    std::lock_guard lock(mutex);
    update(progress);
  }

  bool shouldStop() {
    std::lock_guard lock(mutex);
    return stopRequested;
  }

  void waitIfPaused() {
    std::unique_lock lock(mutex);
    if (pauseRequested && !stopRequested) {
      progress.state = State::Paused;
      progress.message = "Paused at an iteration boundary";
      condition.wait(lock, [this] { return !pauseRequested || stopRequested; });
    }
    if (!stopRequested) {
      progress.state = State::Running;
      progress.message = "Preparing next rollout";
    }
  }

#if defined(__APPLE__)
  void executeMetal(const TrainingConfig& config) {
    if (!metal::available()) {
      throw std::runtime_error("No Apple Metal device is available");
    }
    const auto startedAt = std::chrono::steady_clock::now();
    const std::string deviceName = "Metal (GPU-resident)";
    updateProgress([&](Progress& value) {
      value.deviceName = deviceName;
      value.message = "Initializing GPU-resident Metal training";
      value.state = State::Starting;
    });

    RunPaths paths = CreateRunPaths(config);
    WriteMetadata(paths.runDirectory / "config.txt", config, deviceName);
    WriteModelMetadata(paths.checkpointDirectory / "model.info", config,
                       deviceName, paths.runId);
    WriteMetricsHeader(paths.metricsFile);
    WriteEpisodesHeader(paths.episodesFile);
    std::ofstream episodeLog(paths.episodesFile, std::ios::app);
    if (!episodeLog) {
      throw std::runtime_error("Could not open the episode log");
    }
    updateProgress([&](Progress& value) { value.runId = paths.runId; });

    const metal::PPOConfig inferenceConfig =
        MakeMetalPPOConfig(config, config.environmentCount);
    const metal::PPOConfig trainingConfig =
        MakeMetalPPOConfig(config, static_cast<std::size_t>(config.minibatchSize));
    metal::PPOBuffers inferenceBuffers;

    ResumeState resume;
    fs::path resumeCheckpoint;
    if (config.resumeLatest) {
      resumeCheckpoint = LatestCheckpoint(
          paths.modelRoot, fs::path("checkpoints") / config.modelName);
      resume = ReadMetalCheckpointState(resumeCheckpoint);
    }
    int curriculumStage = config.curriculumEnabled
                              ? std::clamp(resume.curriculumStage, 0, 3)
                              : 3;
    int successfulEvaluations = resume.successfulEvaluations;
    double bestFillShare = resume.bestFillShare;
    std::uint64_t iteration = resume.iteration;
    std::uint64_t environmentSteps = resume.environmentSteps;
    std::uint64_t completedEpisodes = resume.completedEpisodes;
    TrainingRng rng(config.seed ^ 0x243f6a8885a308d3ULL);

    auto environmentConfig = MakeEnvironmentConfig(
        config, curriculumStage, config.environmentCount,
        config.seed + resume.iteration * 0x9e3779b97f4a7c15ULL, true);
    snake::env::VectorEnvironment environments(environmentConfig);
    std::vector<snake::game::GameConfig> gameConfigs =
        CurrentGameConfigs(environments);
    std::vector<std::size_t> initialReachable;
    initialReachable.reserve(config.environmentCount);
    for (const auto& gameConfig : gameConfigs) {
      initialReachable.push_back(InitialReachableCells(gameConfig));
    }
    metal::Batch simulator(gameConfigs);
    const metal::DeviceObservationBuffers initialObservations =
        simulator.deviceObservationBuffers();
    metal::MetalPPOGraph inferenceGraph(initialObservations.device,
                                        initialObservations.commandQueue,
                                        inferenceConfig);
    metal::MetalPPOGraph trainingGraph(initialObservations.device,
                                       initialObservations.commandQueue,
                                       trainingConfig);
    inferenceBuffers.logits = inferenceGraph.allocateSharedBuffer(
        config.environmentCount * 3U * sizeof(float));
    inferenceBuffers.values = inferenceGraph.allocateSharedBuffer(
        config.environmentCount * sizeof(float));
    trainingGraph.copyStateTo(inferenceGraph);

    if (config.resumeLatest) {
      trainingGraph.loadCheckpoint(resumeCheckpoint);
      trainingGraph.copyStateTo(inferenceGraph);
      if (!resume.policyRandomStates.empty()) {
        simulator.restorePolicyRandomStates(resume.policyRandomStates);
      }
      rng.setState(resume.rngState);
      iteration = resume.iteration;
      environmentSteps = resume.environmentSteps;
      completedEpisodes = resume.completedEpisodes;
      bestFillShare = resume.bestFillShare;
      curriculumStage = config.curriculumEnabled
                            ? std::clamp(resume.curriculumStage, 0, 3)
                            : 3;
      successfulEvaluations = resume.successfulEvaluations;
    }

    metal::RolloutBuffer rollout(
        initialObservations.device, initialObservations.commandQueue,
        config.environmentCount, static_cast<std::size_t>(config.rolloutSteps),
        static_cast<std::size_t>(config.minibatchSize), config.foodReward,
        config.lossReward, config.winBonus);
    const std::size_t rolloutSize =
        config.environmentCount * static_cast<std::size_t>(config.rolloutSteps);
    std::vector<snake::env::EpisodeSummary> recentEpisodes;
    recentEpisodes.reserve(100);
    updateProgress([&](Progress& value) {
      value.iteration = iteration;
      value.environmentSteps = environmentSteps;
      value.completedEpisodes = completedEpisodes;
      value.bestFillShare = bestFillShare;
      value.curriculumStage = curriculumStage;
      value.message = config.resumeLatest
                          ? "Resumed Metal model and optimizer"
                          : "Collecting GPU-resident rollout";
    });

    for (std::uint64_t nextIteration = iteration + 1;
         nextIteration <= static_cast<std::uint64_t>(config.totalIterations);
         ++nextIteration) {
      waitIfPaused();
      if (shouldStop()) {
        break;
      }
      const auto iterationStartedAt = std::chrono::steady_clock::now();
      updateProgress([&](Progress& value) {
        value.iteration = iteration;
        value.curriculumStage = curriculumStage;
        value.message = "Collecting GPU-resident rollout";
      });

      void* iterationCommandBuffer = simulator.beginCommandBuffer();
      for (int step = 0; step < config.rolloutSteps; ++step) {
        const auto observations =
            simulator.deviceObservationBuffers(iterationCommandBuffer);
        inferenceBuffers.grid = observations.grids;
        inferenceBuffers.features = observations.features;
        inferenceGraph.infer(inferenceBuffers, iterationCommandBuffer);
        const auto actions =
            simulator.samplePolicyActions(inferenceBuffers.logits, false,
                                           iterationCommandBuffer);
        rollout.captureBeforeStep(static_cast<std::size_t>(step), observations,
                                  actions, inferenceBuffers.values,
                                  iterationCommandBuffer);
        simulator.enqueueStepFromDeviceActions(iterationCommandBuffer);
        rollout.captureAfterStep(
            static_cast<std::size_t>(step),
            simulator.deviceStepResultBuffer().results,
            iterationCommandBuffer);
      }

      const auto bootstrapObservations =
          simulator.deviceObservationBuffers(iterationCommandBuffer);
      inferenceBuffers.grid = bootstrapObservations.grids;
      inferenceBuffers.features = bootstrapObservations.features;
      inferenceGraph.infer(inferenceBuffers, iterationCommandBuffer);
      updateProgress([](Progress& value) {
        value.message = "Computing GPU rollout advantages";
      });
      rollout.computeAdvantages(static_cast<float>(config.discount),
                                static_cast<float>(config.gaeLambda),
                                inferenceBuffers.values,
                                iterationCommandBuffer);

      environmentSteps += rolloutSize;
      const double progressFraction =
          std::min(1.0, static_cast<double>(nextIteration - 1) /
                           static_cast<double>(config.totalIterations));
      const double currentLearningRate =
          config.learningRate * (1.0 - progressFraction);
      rollout.setLearningRate(static_cast<float>(currentLearningRate));
      updateProgress([](Progress& value) {
        value.message = "Updating PPO policy on Metal";
      });

      std::vector<std::uint32_t> order(rolloutSize);
      std::iota(order.begin(), order.end(), 0U);
      for (int epoch = 0; epoch < config.ppoEpochs; ++epoch) {
        for (std::size_t index = order.size(); index > 1; --index) {
          std::swap(order[index - 1], order[rng.below(index)]);
        }
        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(config.minibatchSize)) {
          const std::size_t count = std::min(
              static_cast<std::size_t>(config.minibatchSize),
              order.size() - start);
          rollout.gather(
              std::span<const std::uint32_t>(order.data() + start, count),
              count, iterationCommandBuffer);
          trainingGraph.trainStep(rollout.minibatchBuffers(),
                                  iterationCommandBuffer);
        }
      }
      simulator.commitCommandBuffer(iterationCommandBuffer);
      inferenceGraph.synchronize(iterationCommandBuffer);
      trainingGraph.synchronize(iterationCommandBuffer);
      rollout.synchronize(iterationCommandBuffer);

      const auto terminal = simulator.terminalEnvironments();
      if (std::any_of(terminal.begin(), terminal.end(),
                      [](std::uint8_t value) { return value != 0; })) {
        const auto states = simulator.states();
        for (std::size_t index = 0; index < terminal.size(); ++index) {
          if (terminal[index] == 0) {
            continue;
          }
          const auto episode = MetalEpisodeSummary(
              states[index], gameConfigs[index], initialReachable[index],
              config);
          recentEpisodes.push_back(episode);
          if (recentEpisodes.size() > 100) {
            recentEpisodes.erase(recentEpisodes.begin());
          }
          ++completedEpisodes;
          AppendEpisode(episodeLog, episode, "training", nextIteration,
                        curriculumStage);
          environments.resetEnvironment(index);
          gameConfigs[index] = environments.gameConfig(index);
          initialReachable[index] = InitialReachableCells(gameConfigs[index]);
          simulator.reset(index, gameConfigs[index]);
        }
      }

      trainingGraph.copyStateTo(inferenceGraph);

      ++iteration;
      const auto iterationEndedAt = std::chrono::steady_clock::now();
      const double iterationSeconds =
          std::chrono::duration<double>(iterationEndedAt -
                                        iterationStartedAt)
              .count();
      const double stepsPerSecond =
          iterationSeconds > 0.0
              ? static_cast<double>(rolloutSize) / iterationSeconds
              : 0.0;
      std::vector<double> recentRewards;
      std::vector<double> recentScores;
      std::vector<double> recentWins;
      std::vector<double> recentFillShares;
      for (const auto& episode : recentEpisodes) {
        recentRewards.push_back(episode.totalReward);
        recentScores.push_back(episode.score);
        recentWins.push_back(episode.won ? 1.0 : 0.0);
        recentFillShares.push_back(episode.fillShare);
      }
      const auto elapsedSeconds = static_cast<std::uint64_t>(
          std::chrono::duration<double>(iterationEndedAt - startedAt).count());
      updateProgress([&](Progress& value) {
        value.iteration = iteration;
        value.environmentSteps = environmentSteps;
        value.completedEpisodes = completedEpisodes;
        value.elapsedSeconds = elapsedSeconds;
        value.environmentStepsPerSecond = stepsPerSecond;
        value.recentEpisodeReward = Average(recentRewards);
        value.recentAverageScore = Average(recentScores);
        value.recentWinRate = Average(recentWins);
        value.recentFillShare = Average(recentFillShares);
        value.curriculumStage = curriculumStage;
        value.message = "Updating PPO policy on Metal";
      });

      bool shouldCheckpoint =
          iteration % static_cast<std::uint64_t>(config.checkpointInterval) == 0;
      if (iteration % static_cast<std::uint64_t>(config.evaluationInterval) ==
              0 ||
          iteration == 1) {
        updateProgress([](Progress& value) {
          value.message = "Evaluating Metal policy on fixed seeds";
        });
        const EvaluationResult evaluation =
            EvaluateMetal(inferenceGraph, config, curriculumStage);
        for (const auto& episode : evaluation.episodes) {
          AppendEpisode(episodeLog, episode, "evaluation", iteration,
                        curriculumStage);
        }
        updateProgress([&](Progress& value) {
          value.evaluationWinRate = evaluation.winRate;
          value.evaluationFillShare = evaluation.fillShare;
          value.evaluationAverageScore = evaluation.averageScore;
          value.bestFillShare =
              std::max(value.bestFillShare, evaluation.fillShare);
        });
        const bool improvedEvaluation =
            evaluation.fillShare > bestFillShare;
        if (improvedEvaluation) {
          bestFillShare = evaluation.fillShare;
          ResumeState bestState{
              iteration,
              environmentSteps,
              completedEpisodes,
              rng.state(),
              curriculumStage,
              successfulEvaluations,
              bestFillShare,
          };
          const fs::path bestPath =
              paths.checkpointDirectory /
              ("best-" + std::to_string(iteration) + ".metal");
          SaveMetalCheckpoint(bestPath, paths.modelRoot,
                              paths.checkpointDirectory, trainingGraph,
                              bestState, false);
          WritePointer(paths.checkpointDirectory / "best.txt",
                       bestPath.filename().string());
        }
        if (config.curriculumEnabled && curriculumStage < 3) {
          if (evaluation.winRate >= config.curriculumAdvanceWinRate) {
            ++successfulEvaluations;
          } else {
            successfulEvaluations = 0;
          }
          if (successfulEvaluations >= 2) {
            ++curriculumStage;
            successfulEvaluations = 0;
            environmentConfig = MakeEnvironmentConfig(
                config, curriculumStage, config.environmentCount,
                config.seed + iteration * 0x9e3779b97f4a7c15ULL, true);
            environments = snake::env::VectorEnvironment(environmentConfig);
            gameConfigs = CurrentGameConfigs(environments);
            for (std::size_t index = 0; index < gameConfigs.size(); ++index) {
              initialReachable[index] =
                  InitialReachableCells(gameConfigs[index]);
              simulator.reset(index, gameConfigs[index]);
            }
            updateProgress([&](Progress& value) {
              value.curriculumStage = curriculumStage;
              value.message = "Curriculum advanced; Metal games reset";
            });
          }
        }
        shouldCheckpoint = shouldCheckpoint || improvedEvaluation;
      }

      FlushEpisodeLog(episodeLog);
      if (shouldCheckpoint) {
        ResumeState checkpointState{
            iteration,
            environmentSteps,
            completedEpisodes,
            rng.state(),
            curriculumStage,
            successfulEvaluations,
            bestFillShare,
        };
        checkpointState.policyRandomStates = simulator.policyRandomStates();
        const fs::path checkpointPath =
            paths.checkpointDirectory /
            ("checkpoint-" + std::to_string(iteration) + ".metal");
        SaveMetalCheckpoint(checkpointPath, paths.modelRoot,
                            paths.checkpointDirectory, trainingGraph,
                            checkpointState, true);
      }

      Progress snapshot;
      {
        std::lock_guard lock(mutex);
        snapshot = progress;
      }
      AppendMetrics(paths.metricsFile, snapshot, currentLearningRate);
      if (shouldStop()) {
        break;
      }
    }

    if (iteration > resume.iteration) {
      ResumeState finalState{
          iteration,
          environmentSteps,
          completedEpisodes,
          rng.state(),
          curriculumStage,
          successfulEvaluations,
          bestFillShare,
      };
      finalState.policyRandomStates = simulator.policyRandomStates();
      const fs::path checkpointPath =
          paths.checkpointDirectory /
          ("checkpoint-" + std::to_string(iteration) + "-final.metal");
      SaveMetalCheckpoint(checkpointPath, paths.modelRoot,
                          paths.checkpointDirectory, trainingGraph,
                          finalState, true);
    }
  }
#endif

  void execute(const TrainingConfig& config) {
#if defined(__APPLE__)
    if (config.device == Device::Metal) {
      executeMetal(config);
      return;
    }
#endif
    const auto startedAt = std::chrono::steady_clock::now();
    DeviceChoice device = ChooseDevice(config.device);
    torch::set_num_threads(config.cpuThreads);
    torch::manual_seed(static_cast<std::int64_t>(config.seed));

    ActorCritic model(config.convolutionWidth, config.hiddenSize);
    model->to(device.device);
    torch::optim::Adam optimizer(
        model->parameters(),
        torch::optim::AdamOptions(config.learningRate));
    TrainingRng rng(config.seed ^ 0x243f6a8885a308d3ULL);
    Progress current;
    current.deviceName = device.name;
    current.message = "Initializing training run";
    updateProgress([&](Progress& value) {
      value.deviceName = device.name;
      value.message = current.message;
      value.state = State::Starting;
    });

    RunPaths paths = CreateRunPaths(config);
    WriteMetadata(paths.runDirectory / "config.txt", config, device.name);
    WriteModelMetadata(paths.checkpointDirectory / "model.info", config,
                       device.name, paths.runId);
    WriteMetricsHeader(paths.metricsFile);
    WriteEpisodesHeader(paths.episodesFile);
    std::ofstream episodeLog(paths.episodesFile, std::ios::app);
    if (!episodeLog) {
      throw std::runtime_error("Could not open the episode log");
    }
    updateProgress([&](Progress& value) { value.runId = paths.runId; });

    ResumeState resume;
    if (config.resumeLatest) {
      const fs::path checkpoint = LatestCheckpoint(
          paths.modelRoot, fs::path("checkpoints") / config.modelName);
      resume =
          LoadCheckpoint(checkpoint, model, optimizer, device.device, config);
      rng.setState(resume.rngState);
      current.iteration = resume.iteration;
      current.environmentSteps = resume.environmentSteps;
      current.completedEpisodes = resume.completedEpisodes;
      current.bestFillShare = resume.bestFillShare;
      current.curriculumStage = resume.curriculumStage;
      current.message = "Resumed model and optimizer; environments start fresh";
    }

    int curriculumStage = config.curriculumEnabled
                              ? std::clamp(resume.curriculumStage, 0, 3)
                              : 3;
    int successfulEvaluations = resume.successfulEvaluations;
    double bestFillShare = resume.bestFillShare;
    std::uint64_t iteration = resume.iteration;
    std::uint64_t environmentSteps = resume.environmentSteps;
    std::uint64_t completedEpisodes = resume.completedEpisodes;
    std::vector<snake::env::EpisodeSummary> recentEpisodes;
    recentEpisodes.reserve(100);
    updateProgress([&](Progress& value) {
      value.iteration = iteration;
      value.environmentSteps = environmentSteps;
      value.completedEpisodes = completedEpisodes;
      value.bestFillShare = bestFillShare;
      value.curriculumStage = curriculumStage;
    });

    auto environmentConfig = MakeEnvironmentConfig(
        config, curriculumStage, config.environmentCount,
        config.seed + resume.iteration * 0x9e3779b97f4a7c15ULL, true);
    snake::env::VectorEnvironment environments(environmentConfig);
    const std::size_t rolloutSize =
        config.environmentCount * static_cast<std::size_t>(config.rolloutSteps);
    std::vector<snake::env::EnvironmentStep> environmentStepResults(
        config.environmentCount);
    for (std::uint64_t nextIteration = iteration + 1;
         nextIteration <= static_cast<std::uint64_t>(config.totalIterations);
         ++nextIteration) {
      waitIfPaused();
      if (shouldStop()) {
        break;
      }

      const auto iterationStartedAt = std::chrono::steady_clock::now();
      std::vector<Transition> transitions;
      transitions.reserve(rolloutSize);
      updateProgress([&](Progress& value) {
        value.state = State::Running;
        value.iteration = iteration;
        value.curriculumStage = curriculumStage;
        value.message = "Collecting rollout";
      });

      model->eval();
      for (int time = 0; time < config.rolloutSteps; ++time) {
        const auto& observations = environments.observations();
        ActionBatch selected =
            SelectActions(model, observations, device.device, rng, false);
        const std::size_t transitionStart = transitions.size();
        for (std::size_t environment = 0; environment < observations.size();
             ++environment) {
          Transition transition;
          transition.observation = observations[environment];
          transition.action =
              static_cast<std::int64_t>(selected.actions[environment]);
          transition.oldLogProbability =
              selected.logProbabilities[environment];
          transition.value = selected.values[environment];
          transition.policyValid = selected.policyValid[environment];
          transitions.push_back(std::move(transition));
        }
        environments.step(selected.actions, environmentStepResults);
        const auto& steps = environmentStepResults;
        for (std::size_t environment = 0; environment < steps.size();
             ++environment) {
          Transition& transition = transitions[transitionStart + environment];
          transition.reward = steps[environment].reward;
          transition.done = steps[environment].done;
          transition.policyValid = transition.policyValid &&
              !steps[environment].forcedTerminalAction;

          if (steps[environment].episode.has_value()) {
            recentEpisodes.push_back(*steps[environment].episode);
            ++completedEpisodes;
            AppendEpisode(episodeLog,
                          *steps[environment].episode, "training",
                          nextIteration, curriculumStage);
            if (recentEpisodes.size() > 100) {
              recentEpisodes.erase(recentEpisodes.begin());
            }
          }
        }

        if ((time + 1) % 16 == 0 || time + 1 == config.rolloutSteps) {
          updateProgress([&](Progress& value) {
            value.message =
                "Collecting rollout " + std::to_string(time + 1) + "/" +
                std::to_string(config.rolloutSteps);
            value.completedEpisodes = completedEpisodes;
          });
        }
      }

      environmentSteps += rolloutSize;
      const std::vector<float> bootstrapValues =
          EvaluateValues(model, environments.observations(), device.device);
      ComputeAdvantages(transitions, config.environmentCount,
                        config.rolloutSteps, bootstrapValues, config);

      std::vector<float> advantages;
      advantages.reserve(transitions.size());
      std::vector<std::int64_t> actions;
      std::vector<float> policyValid;
      std::vector<float> oldLogProbabilities;
      std::vector<float> returns;
      actions.reserve(transitions.size());
      policyValid.reserve(transitions.size());
      oldLogProbabilities.reserve(transitions.size());
      returns.reserve(transitions.size());
      for (const Transition& transition : transitions) {
        advantages.push_back(transition.advantage);
        actions.push_back(transition.action);
        policyValid.push_back(transition.policyValid ? 1.0F : 0.0F);
        oldLogProbabilities.push_back(transition.oldLogProbability);
        returns.push_back(transition.returnValue);
      }
      PackedTensorBatch rolloutBatch =
          MakeTransitionBatch(transitions, device.device);
      auto actionsTensor = IntTensor(actions, device.device);
      auto policyValidTensor = FloatTensor(policyValid, device.device);
      auto oldLogProbabilitiesTensor =
          FloatTensor(oldLogProbabilities, device.device);
      auto returnsTensor = FloatTensor(returns, device.device);
      auto advantageTensor = FloatTensor(advantages, device.device);
      auto normalizedAdvantages =
          (advantageTensor - advantageTensor.mean()) /
          (advantageTensor.std(false) + 1.0e-8);

      model->train();
      const double progressFraction =
          std::min(1.0, static_cast<double>(nextIteration - 1) /
                           static_cast<double>(config.totalIterations));
      const double currentLearningRate =
          config.learningRate * (1.0 - progressFraction);
      for (auto& parameterGroup : optimizer.param_groups()) {
        static_cast<torch::optim::AdamOptions&>(parameterGroup.options())
            .lr(currentLearningRate);
      }

      std::vector<std::int64_t> order(transitions.size());
      std::iota(order.begin(), order.end(), std::int64_t{0});
      for (int epoch = 0; epoch < config.ppoEpochs; ++epoch) {
        for (std::size_t index = order.size(); index > 1; --index) {
          std::swap(order[index - 1], order[rng.below(index)]);
        }
        const auto orderTensor = IntTensor(order, device.device);
        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(config.minibatchSize)) {
          const std::size_t end = std::min(
              start + static_cast<std::size_t>(config.minibatchSize),
              order.size());
          const auto batchIndicesTensor = orderTensor.narrow(
              0, static_cast<std::int64_t>(start),
              static_cast<std::int64_t>(end - start));
          auto batchGrid =
              rolloutBatch.grid.index_select(0, batchIndicesTensor)
                  .to(torch::kFloat32);
          auto batchFeatures =
              rolloutBatch.features.index_select(0, batchIndicesTensor);
          auto batchMasks =
              rolloutBatch.masks.index_select(0, batchIndicesTensor);
          auto [logits, values] =
              model->forward(batchGrid, batchFeatures);
          auto validTensor =
              policyValidTensor.index_select(0, batchIndicesTensor);
          auto logProbabilities =
              torch::log_softmax(logits.masked_fill(~batchMasks, -1.0e9), 1);
          auto probabilities = torch::exp(logProbabilities);
          auto batchActionsTensor =
              actionsTensor.index_select(0, batchIndicesTensor);
          const auto selectedLogProbabilities =
              logProbabilities.gather(1, batchActionsTensor.unsqueeze(1))
                  .squeeze(1);
          auto batchOldLogProbabilitiesTensor =
              oldLogProbabilitiesTensor.index_select(0, batchIndicesTensor);
          auto newAdvantages =
              normalizedAdvantages.index_select(0, batchIndicesTensor);
          auto batchReturnsTensor =
              returnsTensor.index_select(0, batchIndicesTensor);
          const auto ratio =
              torch::exp(selectedLogProbabilities -
                         batchOldLogProbabilitiesTensor);
          const auto unclipped = ratio * newAdvantages;
          const auto clipped =
              torch::clamp(ratio, 1.0 - config.clipRange,
                           1.0 + config.clipRange) *
              newAdvantages;
          const auto validCount = validTensor.sum().clamp_min(1.0);
          const auto policyLoss =
              -(torch::minimum(unclipped, clipped) * validTensor).sum() /
              validCount;
          const auto entropyPerSample =
              -(probabilities * logProbabilities).sum(1);
          const auto entropy =
              (entropyPerSample * validTensor).sum() / validCount;
          const auto valueLoss = torch::mse_loss(values, batchReturnsTensor);
          const auto loss = policyLoss +
                            config.valueCoefficient * valueLoss -
                            config.entropyCoefficient * entropy;

          optimizer.zero_grad();
          loss.backward();
          torch::nn::utils::clip_grad_norm_(
              model->parameters(), config.maximumGradientNorm);
          optimizer.step();
        }
      }

      ++iteration;
      const auto iterationEndedAt = std::chrono::steady_clock::now();
      const double iterationSeconds =
          std::chrono::duration<double>(iterationEndedAt -
                                        iterationStartedAt)
              .count();
      const double stepsPerSecond =
          iterationSeconds > 0.0
              ? static_cast<double>(rolloutSize) / iterationSeconds
              : 0.0;

      std::vector<double> recentRewards;
      std::vector<double> recentScores;
      std::vector<double> recentWins;
      std::vector<double> recentFillShares;
      for (const auto& episode : recentEpisodes) {
        recentRewards.push_back(episode.totalReward);
        recentScores.push_back(episode.score);
        recentWins.push_back(episode.won ? 1.0 : 0.0);
        recentFillShares.push_back(episode.fillShare);
      }
      const std::uint64_t elapsedSeconds =
          static_cast<std::uint64_t>(
              std::chrono::duration<double>(iterationEndedAt - startedAt)
                  .count());
      updateProgress([&](Progress& value) {
        value.iteration = iteration;
        value.environmentSteps = environmentSteps;
        value.completedEpisodes = completedEpisodes;
        value.elapsedSeconds = elapsedSeconds;
        value.environmentStepsPerSecond = stepsPerSecond;
        value.recentEpisodeReward = Average(recentRewards);
        value.recentAverageScore = Average(recentScores);
        value.recentWinRate = Average(recentWins);
        value.recentFillShare = Average(recentFillShares);
        value.curriculumStage = curriculumStage;
        value.message = "Updating PPO policy";
      });

      bool shouldCheckpoint =
          iteration % static_cast<std::uint64_t>(config.checkpointInterval) == 0;
      if (iteration % static_cast<std::uint64_t>(config.evaluationInterval) == 0 ||
          iteration == 1) {
        updateProgress([](Progress& value) {
          value.message = "Evaluating on fixed seeds";
        });
        const EvaluationResult evaluation =
            Evaluate(model, config, curriculumStage, device);
        for (const auto& episode : evaluation.episodes) {
          AppendEpisode(episodeLog, episode, "evaluation", iteration,
                        curriculumStage);
        }
        updateProgress([&](Progress& value) {
          value.evaluationWinRate = evaluation.winRate;
          value.evaluationFillShare = evaluation.fillShare;
          value.evaluationAverageScore = evaluation.averageScore;
          value.bestFillShare =
              std::max(value.bestFillShare, evaluation.fillShare);
        });

        const bool improvedEvaluation = evaluation.fillShare > bestFillShare;
        if (improvedEvaluation) {
          bestFillShare = evaluation.fillShare;
          const fs::path bestPath =
              paths.checkpointDirectory /
              ("best-" + std::to_string(iteration) + ".pt");
          SaveCheckpoint(bestPath, paths.modelRoot,
                         paths.checkpointDirectory, model, optimizer, config,
                         iteration, environmentSteps, completedEpisodes,
                         rng.state(),
                         curriculumStage, successfulEvaluations,
                         bestFillShare, false);
          WritePointer(paths.checkpointDirectory / "best.txt",
                       bestPath.filename().string());
        }

        if (config.curriculumEnabled && curriculumStage < 3) {
          if (evaluation.winRate >= config.curriculumAdvanceWinRate) {
            ++successfulEvaluations;
          } else {
            successfulEvaluations = 0;
          }
          if (successfulEvaluations >= 2) {
            ++curriculumStage;
            successfulEvaluations = 0;
            environmentConfig = MakeEnvironmentConfig(
                config, curriculumStage, config.environmentCount,
                config.seed + iteration * 0x9e3779b97f4a7c15ULL, true);
            environments = snake::env::VectorEnvironment(environmentConfig);
            updateProgress([&](Progress& value) {
              value.curriculumStage = curriculumStage;
              value.message = "Curriculum advanced; environments reset";
            });
          }
        }
        shouldCheckpoint = shouldCheckpoint || improvedEvaluation;
      }

      FlushEpisodeLog(episodeLog);
      if (shouldCheckpoint) {
        const fs::path checkpointPath =
            paths.checkpointDirectory /
            ("checkpoint-" + std::to_string(iteration) + ".pt");
        SaveCheckpoint(checkpointPath, paths.modelRoot,
                       paths.checkpointDirectory, model, optimizer, config,
                       iteration, environmentSteps, completedEpisodes,
                       rng.state(),
                       curriculumStage, successfulEvaluations, bestFillShare,
                       true);
      }

      Progress snapshot;
      {
        std::lock_guard lock(mutex);
        snapshot = progress;
      }
      AppendMetrics(paths.metricsFile, snapshot, currentLearningRate);
      if (shouldStop()) {
        break;
      }
    }

    if (iteration > resume.iteration) {
      const fs::path checkpointPath =
          paths.checkpointDirectory /
          ("checkpoint-" + std::to_string(iteration) + "-final.pt");
      SaveCheckpoint(checkpointPath, paths.modelRoot,
                     paths.checkpointDirectory, model, optimizer, config,
                     iteration, environmentSteps, completedEpisodes,
                     rng.state(), curriculumStage,
                     successfulEvaluations, bestFillShare, true);
    }
  }

  void run(TrainingConfig config) {
    try {
      execute(config);
      std::lock_guard lock(mutex);
      active = false;
      progress.state = State::Completed;
      progress.message = stopRequested ? "Training stopped and checkpointed"
                                       : "Training completed";
    } catch (const std::exception& error) {
      std::lock_guard lock(mutex);
      active = false;
      progress.state = State::Failed;
      progress.error = error.what();
      progress.message = "Training failed";
    }
    condition.notify_all();
  }
};

TrainingSession::TrainingSession() : impl_(std::make_unique<Impl>()) {}

TrainingSession::~TrainingSession() {
  requestStop();
  join();
}

bool TrainingSession::start(TrainingConfig config) {
  validate(config);
  {
    std::lock_guard lock(impl_->mutex);
    if (impl_->active) {
      return false;
    }
  }
  join();
  std::lock_guard lock(impl_->mutex);
  if (impl_->active) {
    return false;
  }
  impl_->active = true;
  impl_->pauseRequested = false;
  impl_->stopRequested = false;
  impl_->progress = {};
  impl_->progress.state = State::Starting;
  impl_->progress.message = "Starting training worker";
  impl_->worker = std::thread(
      [impl = impl_.get(), config = std::move(config)]() mutable {
        impl->run(std::move(config));
      });
  return true;
}

void TrainingSession::setPaused(bool paused) {
  {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->active) {
      return;
    }
    impl_->pauseRequested = paused;
    if (paused) {
      impl_->progress.state = State::Paused;
      impl_->progress.message = "Pause requested at iteration boundary";
    } else {
      impl_->progress.state = State::Running;
      impl_->progress.message = "Resuming training";
    }
  }
  impl_->condition.notify_all();
}

void TrainingSession::requestStop() {
  {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->active) {
      return;
    }
    impl_->stopRequested = true;
    impl_->pauseRequested = false;
    impl_->progress.state = State::Stopping;
    impl_->progress.message = "Stopping after the current update";
  }
  impl_->condition.notify_all();
}

Progress TrainingSession::progress() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->progress;
}

bool TrainingSession::isActive() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->active;
}

void TrainingSession::join() {
  if (impl_->worker.joinable() &&
      impl_->worker.get_id() != std::this_thread::get_id()) {
    impl_->worker.join();
  }
}

}  // namespace snake::training
