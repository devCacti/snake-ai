#pragma once

#include "snake/game/game.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace snake::training::metal {

class CheckpointPolicy {
 public:
  explicit CheckpointPolicy(const std::filesystem::path& checkpoint);
  ~CheckpointPolicy();

  CheckpointPolicy(const CheckpointPolicy&) = delete;
  CheckpointPolicy& operator=(const CheckpointPolicy&) = delete;

  game::Action action(const game::Game& game);
  std::uint64_t iteration() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace snake::training::metal
