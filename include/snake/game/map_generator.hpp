#pragma once

#include <cstdint>
#include <vector>

#include "snake/game/game.hpp"

namespace snake::game {

std::vector<Position> generateRandomObstacles(int width, int height,
                                              int densityPercent,
                                              std::uint64_t seed);

}  // namespace snake::game
