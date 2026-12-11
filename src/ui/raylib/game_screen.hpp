#pragma once

#include <optional>

#include "snake/game/game.hpp"

namespace snake::ui {

std::optional<game::Action> ReadHumanAction(game::Direction heading);
std::optional<game::Direction> ReadStartDirection();
void DrawGameScreen(const game::Game& game, bool waitingForStart = false);

}  // namespace snake::ui
