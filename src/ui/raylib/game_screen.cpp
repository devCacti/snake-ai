#include "game_screen.hpp"

#include <algorithm>

#include "raylib.h"

namespace snake::ui {
namespace {

// Low-contrast colors keep the board readable while matching the terminal-like UI.
constexpr Color kBackground{13, 17, 14, 255};
constexpr Color kFrame{20, 26, 21, 255};
constexpr Color kGrid{43, 56, 42, 255};
constexpr Color kBody{118, 157, 83, 255};
constexpr Color kHead{191, 220, 133, 255};
constexpr Color kFood{208, 166, 99, 255};
constexpr Color kObstacle{92, 82, 61, 255};
constexpr Color kText{216, 225, 203, 255};
constexpr Color kMuted{139, 151, 129, 255};
constexpr Color kBorder{64, 83, 63, 255};

}  // namespace

std::optional<game::Action> ReadHumanAction(game::Direction heading) {
  // Resolve held keys to a compass direction; the core/AI action space remains
  // relative, so translate only after choosing the user's requested direction.
  std::optional<game::Direction> requestedDirection;
  if (IsKeyDown(KEY_UP) || IsKeyDown(KEY_W)) {
    requestedDirection = game::Direction::Up;
  } else if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) {
    requestedDirection = game::Direction::Right;
  } else if (IsKeyDown(KEY_DOWN) || IsKeyDown(KEY_S)) {
    requestedDirection = game::Direction::Down;
  } else if (IsKeyDown(KEY_LEFT) || IsKeyDown(KEY_A)) {
    requestedDirection = game::Direction::Left;
  }

  if (!requestedDirection.has_value()) {
    return std::nullopt;
  }
  // The UI accepts familiar absolute directions; the core and AI keep their
  // smaller relative action space. A requested reversal means continue straight.
  return game::actionForDirection(heading, *requestedDirection)
      .value_or(game::Action::Straight);
}

std::optional<game::Direction> ReadStartDirection() {
  // Preview starts on a newly pressed arrow only. Enter is intentionally not
  // accepted, which keeps restart behavior behind the same start gate.
  if (IsKeyPressed(KEY_UP)) {
    return game::Direction::Up;
  }
  if (IsKeyPressed(KEY_RIGHT)) {
    return game::Direction::Right;
  }
  if (IsKeyPressed(KEY_DOWN)) {
    return game::Direction::Down;
  }
  if (IsKeyPressed(KEY_LEFT)) {
    return game::Direction::Left;
  }
  return std::nullopt;
}

void DrawGameScreen(const game::Game& game, bool waitingForStart,
                    const char* title, const char* runningPrompt,
                    const char* terminalPrompt, const char* wonMessage) {
  DrawRectangle(0, 0, GetScreenWidth(), GetScreenHeight(), kBackground);

  const game::GameConfig& config = game.config();
  const game::GameState& state = game.state();
  // Clamp cell size so small boards do not become oversized and large boards
  // remain visible within the available window area.
  const int cellSize = std::max(
      8, std::min({40, (GetScreenWidth() - 96) / config.width,
                   (GetScreenHeight() - 210) / config.height}));
  const int boardWidth = config.width * cellSize;
  const int boardHeight = config.height * cellSize;
  const int boardX = (GetScreenWidth() - boardWidth) / 2;
  const int boardY = (GetScreenHeight() - boardHeight) / 2 + 8;

  DrawText(waitingForStart ? "SNAKE-AI // BOARD PREVIEW"
                           : TextFormat("SNAKE-AI // %s", title),
           32, 24, 20, kHead);
  const int totalCells = config.width * config.height;
  const int obstaclePercent =
      totalCells == 0 ? 0
                      : static_cast<int>(config.obstacles.size() * 100U) /
                            totalCells;
  DrawText(TextFormat("BOARD %dx%d  OBSTACLES %d%%  SCORE %d  LENGTH %d",
                      config.width, config.height, obstaclePercent, state.score,
                      static_cast<int>(state.snake.size())),
           32, 56, 16, kMuted);

  DrawRectangle(boardX - 8, boardY - 8, boardWidth + 16, boardHeight + 16, kFrame);
  DrawRectangleLines(boardX - 8, boardY - 8, boardWidth + 16, boardHeight + 16,
                     kBorder);
  DrawRectangle(boardX, boardY, boardWidth, boardHeight, Color{17, 23, 18, 255});

  // Render the core's cell classification directly; the UI does not recreate
  // the game's occupancy, collision, or food-placement rules.
  for (int y = 0; y < config.height; ++y) {
    for (int x = 0; x < config.width; ++x) {
      const game::Position position{x, y};
      const game::CellType cell = game.cellAt(position);
      const Rectangle tile{static_cast<float>(boardX + x * cellSize + 1),
                           static_cast<float>(boardY + y * cellSize + 1),
                           static_cast<float>(cellSize - 2),
                           static_cast<float>(cellSize - 2)};

      switch (cell) {
        case game::CellType::Empty:
        case game::CellType::Wall:
          break;
        case game::CellType::Obstacle:
          DrawRectangleRec(tile, kObstacle);
          break;
        case game::CellType::Snake:
          DrawRectangleRec(tile, position == state.snake.front() ? kHead : kBody);
          break;
        case game::CellType::Food:
          DrawRectangleRec(tile, kFood);
          break;
      }
    }
  }

  for (int x = 0; x <= config.width; ++x) {
    const int lineX = boardX + x * cellSize;
    DrawLine(lineX, boardY, lineX, boardY + boardHeight, kGrid);
  }
  for (int y = 0; y <= config.height; ++y) {
    const int lineY = boardY + y * cellSize;
    DrawLine(boardX, lineY, boardX + boardWidth, lineY, kGrid);
  }

  if (waitingForStart) {
    DrawText("PRESS AN ARROW TO START   REVERSE LOCKED   ESC SETTINGS", 32,
             GetScreenHeight() - 36, 14, kFood);
  } else if (state.status == game::Status::Running) {
    DrawText(runningPrompt, 32, GetScreenHeight() - 36, 14, kMuted);
  } else {
    const char* result =
        state.status == game::Status::Won ? wonMessage : "GAME OVER";
    DrawText(result, 32, GetScreenHeight() - 54, 20, kFood);
    DrawText(terminalPrompt, 32, GetScreenHeight() - 30, 14, kMuted);
  }
}

}  // namespace snake::ui
