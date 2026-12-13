#include "snake/training/training.hpp"

#include <torch/mps.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

void Benchmark(snake::training::Device device, const char* label,
               const std::string& runId) {
  const std::string modelName = "throughput_bench_" + runId + "_" + label;
  snake::training::TrainingConfig config;
  config.modelName = modelName;
  config.device = device;
  config.seed = 1234;
  config.environmentCount = 64;
  config.cpuThreads = 4;
  config.totalIterations = 2;
  config.minibatchSize = 256;
  config.evaluationInterval = config.totalIterations + 1;
  config.evaluationEpisodes = 1;
  config.checkpointInterval = config.totalIterations + 1;

  try {
    snake::training::TrainingSession session;
    if (!session.start(config)) {
      throw std::runtime_error(std::string(label) +
                               " benchmark session did not start");
    }
    session.join();
    const snake::training::Progress progress = session.progress();
    if (progress.state != snake::training::State::Completed) {
      throw std::runtime_error(std::string(label) +
                               " benchmark failed: " + progress.error);
    }
    std::cout << label << ": " << progress.environmentStepsPerSecond
              << " full-training environment steps/s\n";
  } catch (...) {
    fs::remove_all(fs::path("runs") / modelName);
    fs::remove_all(fs::path("checkpoints") / modelName);
    throw;
  }
  fs::remove_all(fs::path("runs") / modelName);
  fs::remove_all(fs::path("checkpoints") / modelName);
}

}  // namespace

int main() {
  try {
    const std::string runId = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    Benchmark(snake::training::Device::CPU, "CPU", runId);
    if (torch::mps::is_available()) {
      Benchmark(snake::training::Device::MPS, "MPS", runId);
    } else {
      std::cout << "MPS: unavailable in this LibTorch build\n";
    }
    Benchmark(snake::training::Device::Metal, "Metal", runId);
  } catch (const std::exception& error) {
    std::cerr << "Training throughput benchmark failed: " << error.what()
              << '\n';
    return 1;
  }
  return 0;
}
