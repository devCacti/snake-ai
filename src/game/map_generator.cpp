#include "snake/game/map_generator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace snake::game {
namespace {

// Map generation has its own local PRNG state so seed-to-layout behavior is
// reproducible and does not depend on standard-library distributions.
class MapRandom {
 public:
  explicit MapRandom(std::uint64_t seed) : state_(seed) {}

  std::uint64_t next() {
    // SplitMix64's fixed-width mixing steps produce a deterministic stream.
    std::uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
  }

  std::size_t below(std::size_t bound) {
    // Rejection sampling gives each candidate index equal probability.
    const auto unsignedBound = static_cast<std::uint64_t>(bound);
    const std::uint64_t threshold = (0U - unsignedBound) % unsignedBound;
    std::uint64_t value = 0;
    do {
      value = next();
    } while (value < threshold);
    return static_cast<std::size_t>(value % unsignedBound);
  }

 private:
  std::uint64_t state_;
};

// Flatten (x, y) into the same row-major layout used by the game engine.
std::size_t CellIndex(int x, int y, int width) {
  return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x);
}

bool IsValidLayout(int width, int height,
                   const std::vector<std::uint8_t>& blocked,
                   std::vector<std::uint8_t>& visited,
                   std::vector<std::size_t>& queue) {
  // First reject dead ends: every open cell must retain at least two open
  // neighbours, including corners which naturally have two.
  const std::size_t cellCount = blocked.size();
  std::size_t openCount = 0;
  std::size_t startIndex = cellCount;

  constexpr int kDeltaX[4]{0, 1, 0, -1};
  constexpr int kDeltaY[4]{-1, 0, 1, 0};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t index = CellIndex(x, y, width);
      if (blocked[index] != 0) {
        continue;
      }

      ++openCount;
      if (startIndex == cellCount) {
        startIndex = index;
      }

      int openNeighbors = 0;
      for (int direction = 0; direction < 4; ++direction) {
        const int neighborX = x + kDeltaX[direction];
        const int neighborY = y + kDeltaY[direction];
        if (neighborX < 0 || neighborY < 0 || neighborX >= width ||
            neighborY >= height) {
          continue;
        }
        if (blocked[CellIndex(neighborX, neighborY, width)] == 0) {
          ++openNeighbors;
        }
      }
      if (openNeighbors < 2) {
        return false;
      }
    }
  }

  if (openCount == 0) {
    return false;
  }

  // Then flood-fill from one open cell and require every other open cell to be
  // connected to it. The caller reuses these buffers across candidates.
  std::fill(visited.begin(), visited.end(), 0);
  queue.clear();
  queue.push_back(startIndex);
  visited[startIndex] = 1;
  for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
    const std::size_t index = queue[cursor];
    const int x = static_cast<int>(index % static_cast<std::size_t>(width));
    const int y = static_cast<int>(index / static_cast<std::size_t>(width));
    for (int direction = 0; direction < 4; ++direction) {
      const int neighborX = x + kDeltaX[direction];
      const int neighborY = y + kDeltaY[direction];
      if (neighborX < 0 || neighborY < 0 || neighborX >= width ||
          neighborY >= height) {
        continue;
      }
      const std::size_t neighborIndex = CellIndex(neighborX, neighborY, width);
      if (blocked[neighborIndex] != 0 || visited[neighborIndex] != 0) {
        continue;
      }
      visited[neighborIndex] = 1;
      queue.push_back(neighborIndex);
    }
  }
  return queue.size() == openCount;
}

}  // namespace

std::vector<Position> generateRandomObstacles(int width, int height,
                                              int densityPercent,
                                              std::uint64_t seed) {
  // Reject unsupported dimensions/densities instead of silently clamping
  // invalid requests from callers other than the settings UI.
  if (width < 3 || height < 3) {
    throw std::invalid_argument("Random maps must be at least 3 by 3");
  }
  if (densityPercent < 0 || densityPercent > 30) {
    throw std::invalid_argument("Obstacle density must be between 0 and 30 percent");
  }

  const auto cellCount = static_cast<std::size_t>(width) *
                         static_cast<std::size_t>(height);
  const std::size_t targetCount =
      cellCount * static_cast<std::size_t>(densityPercent) / 100U;
  if (targetCount == 0) {
    return {};
  }

  // Leave a Manhattan-radius clearance around the default center spawn so the
  // snake body and its initial forward path remain unobstructed.
  const int spawnX = width / 2;
  const int spawnY = height / 2;
  constexpr int kSpawnClearance = 3;
  std::vector<Position> candidates;
  candidates.reserve(cellCount);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int dx = x - spawnX;
      const int dy = y - spawnY;
      if (std::abs(dx) + std::abs(dy) <= kSpawnClearance) {
        continue;
      }
      candidates.push_back({x, y});
    }
  }

  // Work buffers are allocated once and reused while candidate layouts are
  // tested, avoiding a flood-fill allocation for every attempted obstacle.
  std::vector<std::uint8_t> blocked(cellCount, 0);
  std::vector<std::uint8_t> visited(cellCount, 0);
  std::vector<std::size_t> queue;
  queue.reserve(cellCount);
  std::vector<Position> order = candidates;
  std::vector<Position> best;
  MapRandom random(seed);

  // Each attempt tries a different deterministic candidate order. If the
  // requested density cannot satisfy the map constraints, return the largest
  // valid layout found rather than producing an unsafe board.
  constexpr int kMaxAttempts = 12;
  for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
    order = candidates;
    for (std::size_t i = order.size(); i > 1; --i) {
      std::swap(order[i - 1], order[random.below(i)]);
    }

    std::fill(blocked.begin(), blocked.end(), 0);
    std::vector<Position> accepted;
    accepted.reserve(targetCount);
    // Greedily keep an obstacle only when the complete resulting layout is
    // still connected and free of dead ends.
    for (const Position candidate : order) {
      if (accepted.size() >= targetCount) {
        break;
      }
      const std::size_t index = CellIndex(candidate.x, candidate.y, width);
      blocked[index] = 1;
      if (IsValidLayout(width, height, blocked, visited, queue)) {
        accepted.push_back(candidate);
      } else {
        blocked[index] = 0;
      }
    }

    if (accepted.size() > best.size()) {
      best = std::move(accepted);
    }
    if (best.size() == targetCount) {
      break;
    }
  }

  return best;
}

}  // namespace snake::game
