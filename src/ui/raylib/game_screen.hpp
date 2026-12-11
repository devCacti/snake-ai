#pragma once

#include <optional>

#include "snake/game/game.hpp"

namespace snake::ui {

// Translate held absolute-direction controls into the core's relative action
// space. No value means no direction key is currently held.
std::optional<game::Action> ReadHumanAction(game::Direction heading);

// Return the arrow key pressed on the paused preview, if any.
std::optional<game::Direction> ReadStartDirection();

// Render the current board. waitingForStart draws the pre-game prompt and does
// not itself advance the simulation.
void DrawGameScreen(
    const game::Game& game, bool waitingForStart = false,
    const char* title = "HUMAN PLAY",
    const char* runningPrompt = "ARROWS / WASD MOVE   REVERSE LOCKED   ESC SETTINGS",
    const char* terminalPrompt = "ENTER PREVIEW RESTART   ESC SETTINGS",
    const char* wonMessage = "NO REACHABLE SPACE LEFT");

}  // namespace snake::ui
