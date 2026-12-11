#pragma once

#include <cstdint>
#include <vector>

#include "snake/game/game.hpp"

namespace snake::game {

// Generate a reproducible obstacle layout. Density is a target percentage;
// fewer obstacles may be returned when needed to preserve connected free space,
// a clear spawn area, and at least two free neighbours per open cell.
std::vector<Position> generateRandomObstacles(int width, int height,
                                              int densityPercent,
                                              std::uint64_t seed);

}  // namespace snake::game
