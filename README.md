# Snake AI Trainer

A snake AI trainer written from scratch in C++. The snake **learns** to play through reinforcement learning. There is no scripted solving algorithm (no A*, no Hamiltonian cycle).

## Goals

- Train on my own machines in a reasonable time.
- Keep the overall project fast and resource-efficient, including CPU, GPU, and memory use.
- Fill a 10x10 board consistently.
- Play on other sizes (20x10, 100x100, and so on) with one model.
- Handle obstacles, both random and drawn by the user.

Earlier attempts trained for hours and could not complete a 10x10 board.

## Expectations

- Filling 10x10 is a realistic target.
- Filling 100x100 completely is far harder (close to 10,000 apples without a fatal mistake) and is not promised.
- Obstacles can make a 100% fill impossible, so results are measured as the share of reachable cells filled.

## Tech stack

| Part | Choice |
|---|---|
| Language | C++20 |
| Machine learning | LibTorch (PyTorch C++ API) |
| Build | CMake (3.22+), Ninja |
| Editor | VS Code with C/C++ and CMake Tools |
| Graphical UI | raylib (retro terminal-inspired) |
| Version control | Git, private GitHub repository |

## Machines

| Machine | Backend | Use |
|---|---|---|
| M5 MacBook Air | MPS (Metal) | Coding and short test runs. No fan, so long runs will likely throttle. |
| Desktop, GTX 1660 (assumed Windows) | CUDA | Long training runs. |

- Windows needs MSVC (Visual Studio Build Tools), not MinGW, plus an NVIDIA driver and the CUDA Toolkit matching the LibTorch build. Install raylib with its CMake package discoverable by CMake.
- macOS needs the Xcode command line tools, CMake, Ninja, raylib, and libomp. Install raylib with `brew install raylib`.
- LibTorch lives outside the repository: `~/libtorch` (Mac), `C:\libtorch` (Windows).
- Use Release builds.
- Avoid mixed precision at first, because GTX 16-series cards can produce NaN errors with it.
- Checkpoints must load on both machines.

## Build and run

Run these commands from the repository root. The current `snake_app` needs
CMake and raylib; LibTorch will be needed when the AI and training targets are
implemented.

### macOS

Install raylib if needed with `brew install raylib`, then configure, build, and
run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/snake_app
```

### Windows (PowerShell)

With MSVC and raylib available to CMake:

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
.\build\Release\snake_app.exe
```

The app opens to the main menu. Choose **Play Snake** to play; the AI viewing
and training menu entries are not connected yet.

## Architecture

- **Game:** snake rules, board, obstacles, food. No dependency on LibTorch or raylib.
- **Environments:** thousands of games stepped in parallel across CPU cores, building observations.
- **AI:** network and PPO, running on the GPU.
- **Training:** a non-rendering training workflow started from the graphical
  app's menu.
- **Graphical app:** one application with a menu for human play, AI viewing, or
  training.

## Game rules

- Configurable width, height and obstacles.
- The snake dies on hitting a wall, an obstacle or its body.
- Eating food grows the snake by one cell.
- Food spawns only on free cells.
- The game is won when no free reachable cell remains.

The `snake_game` core has no raylib or LibTorch dependency. Human controls and
AI policies use the same relative actions (`TurnLeft`, `Straight`, `TurnRight`)
through `Game::step`. The public game state exposes the ordered snake, heading,
food, score, step counts, and terminal reason; `cellAt` provides grid data and
`safeActions` provides an immediate-collision mask. The core also tracks the
number of reachable free cells for fill-share metrics and only places food in
reachable space. Each step reports events such as food eaten, collisions,
starvation, or winning so an AI environment can build rewards and training
records without changing the game rules.

## AI design

These are starting points, to be tuned by experiment.

- **Algorithm:** PPO.
- **Network:** small convolutional network with a policy output and a value output.
- **Observation:**
  - A grid centred on the snake's head and rotated to its heading (start with 11x11), with channels for walls and obstacles, body, tail and food.
  - Food direction and distance, since food may be outside the view.
  - Tail direction.
  - Free space left reachable after each move (flood fill), as a share of all free cells.
- **Actions:** turn left, go straight, turn right. Three relative actions fit
  the heading-rotated observation, preserve directional symmetry, and omit the
  impossible 180-degree reversal. Human arrow/WASD input is converted to these
  actions, so the interface remains familiar without expanding the AI output.
- **Action masking:** block moves that die immediately, when a safe move exists.
- **Rewards:** +1 for food, -1 for death, a bonus for winning.
- **Starvation limit:** end the game after too many steps without food, scaled to board size and snake length.

## Training

- Start on small boards without obstacles.
- Then mix board sizes and increase obstacle density, up to about 15%.
- Sometimes spawn the snake already long, to practise endgames.
- Training environments run without rendering; the graphical app can show
  training progress.
- Print every few seconds, and write to CSV: games played, steps per second, average score, best score, share of reachable cells filled.
- Save checkpoints regularly, including optimiser state, so a run can resume on either machine.

## Random maps

- The play settings screen generates seeded obstacle maps; training can reuse
  the same generator when that mode is implemented.
- Keep free cells connected and reject layouts with dead ends (fewer than two
  free neighbours).
- Keep a clear area around the spawn point.
- The generator treats the chosen density as a target and may place fewer
  obstacles to preserve a valid map.
- Each map comes from a seed. Use the project's own random number code, because C++ standard distributions can differ between platforms.
- The same seed, size, density and generator version rebuild the same board.
- Training runs should log seeds so failures can be replayed.

## Graphical app

- Opens with a menu to choose human play, watch an AI model, train, or exit.
- Starts and controls the available modes from one application.
- Choosing human play opens settings for board width/height (8-40), obstacles,
  target obstacle density (0-30%), and game speed (3-20 steps/second).
- The board and snake are previewed before play. Press an arrow key to start;
  Enter does not start the game. The starting arrow also sets the initial turn.
- After a run ends, Enter returns to the paused preview; an arrow key is still
  required to begin the next run.
- Esc returns from preview to settings and from settings to the main menu.
  Choose **Exit** from the main menu to close the app.
- During play, the arrow keys or WASD control absolute directions. Direct
  reversal is blocked because it would collide with the snake.
- Loads and reloads checkpoints.
- Hand-drawn map editing is planned.
- Watch the snake play at an adjustable speed.
- Saving hand-drawn boards is optional and can be added later.
- AI viewing and training are still placeholders until those features are
  connected.
- The current menu is designed to be lightweight: simple 2D drawing capped at
  60 FPS, with static text and no per-frame C++ string allocations. It has not
  been profiled yet, so actual resource use is not measured.

## Evaluation

- Keep a fixed list of seeds and sizes that is never used in training.
- Compare models on that same list.
- Report average and best fill share, and win rate.

## Project structure

This is the intended layout as the project grows. Add folders when their code is
needed; the layout describes responsibilities, not files that already exist.

```
snake-ai/
├── CMakeLists.txt
├── cmake/
├── include/
│   └── snake/
│       ├── game/
│       ├── application/
│       ├── ai/
│       └── env/
├── src/
│   ├── game/
│   ├── application/
│   ├── ai/
│   ├── env/
│   ├── training/
│   └── ui/
│       └── raylib/
├── apps/
│   └── app/
│       └── main.cpp
├── tests/
│   ├── game/
│   ├── application/
│   └── env/
├── maps/
├── checkpoints/
├── runs/
└── build/
```

### Source folders

- `include/snake/` contains headers that form the interfaces between parts of
  the program. Keep implementation-only headers beside their `.cpp` files in
  `src/`.
- `src/game/` implements the board, snake, food, obstacles, game rules, and
  reproducible map generation. It must not depend on raylib or LibTorch.
- `src/application/` coordinates game sessions and application-level actions,
  such as starting a game and applying a player's move.
- `src/ai/` contains observations used by the policy, the neural network,
  inference, PPO, and model checkpoint loading and saving.
- `src/env/` adapts game instances into training environments, builds
  observations, and manages batches of parallel games.
- `src/training/` contains the training loop, curriculum, metrics, and
  evaluation orchestration.
- `src/ui/raylib/` handles menus, drawing, and keyboard or mouse input. It
  translates user input into game actions; it does not implement game rules.
- `apps/app/` contains the single graphical program's entry point. Its menu
  will launch human play, AI viewing, or training modes without requiring a
  separate app for each.
- `tests/` holds automated tests, grouped by the component they exercise.
- `cmake/` is for reusable CMake helpers if the root build file needs them.

### Data and generated files

- `maps/` holds example or user-created map files.
- `checkpoints/` holds generated model checkpoints. Keep these out of Git.
- `runs/` holds generated training logs, such as CSV metrics. Keep these out of
  Git.
- `build/` holds compiler and CMake output. Keep it out of Git.

Keep the game library independent of UI and machine-learning dependencies.
The app links the UI and the modes it offers; tests and the game library should
not need to link raylib unnecessarily.

`.gitignore` excludes `build/`, `.DS_Store`, `checkpoints/`, `runs/`, and
`*.pt`. Models move between machines by cloud drive or USB.

## Roadmap

- [ ] Environment setup and device test on both machines
- [ ] Git repository
- [x] Game engine and tests
- [x] Seeded random map generator
- [x] Menu, game settings, preview, and initial human-play mode
- [ ] Parallel environments and observations
- [ ] PPO trainer
- [ ] Fill 10x10
- [ ] Curriculum: mixed sizes and obstacles
- [ ] Evaluation on unseen boards
