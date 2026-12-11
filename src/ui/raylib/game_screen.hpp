#pragma once

#include <optional>

#include "snake/game/game.hpp"

namespace snake::ui {

std::optional<game::Action> ReadHumanAction(game::Direction heading);
void DrawGameScreen(const game::Game& game);

}  // namespace snake::ui
