# Snake AI Trainer

A snake AI trainer written from scratch in C++. The snake **learns** to play through reinforcement learning. There is no scripted solving algorithm (no A*, no Hamiltonian cycle).

## Goals

- Train on my own machines in a reasonable time.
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
| Viewer graphics | raylib |
| Version control | Git, private GitHub repository |

## Machines

| Machine | Backend | Use |
|---|---|---|
| M5 MacBook Air | MPS (Metal) | Coding and short test runs. No fan, so long runs will likely throttle. |
| Desktop, GTX 1660 (assumed Windows) | CUDA | Long training runs. |

- Windows needs MSVC (Visual Studio Build Tools), not MinGW, plus an NVIDIA driver and the CUDA Toolkit matching the LibTorch build.
- macOS needs the Xcode command line tools, CMake, Ninja and libomp.
- LibTorch lives outside the repository: `~/libtorch` (Mac), `C:\libtorch` (Windows).
- Use Release builds.
- Avoid mixed precision at first, because GTX 16-series cards can produce NaN errors with it.
- Checkpoints must load on both machines.

## Architecture

- **Game:** snake rules, board, obstacles, food. No dependency on LibTorch or raylib.
- **Environments:** thousands of games stepped in parallel across CPU cores, building observations.
- **AI:** network and PPO, running on the GPU.
- **Trainer:** headless program.
- **Viewer:** separate program that loads saved models.

## Game rules

- Configurable width, height and obstacles.
- The snake dies on hitting a wall, an obstacle or its body.
- Eating food grows the snake by one cell.
- Food spawns only on free cells.
- The game is won when no free reachable cell remains.

## AI design

These are starting points, to be tuned by experiment.

- **Algorithm:** PPO.
- **Network:** small convolutional network with a policy output and a value output.
- **Observation:**
  - A grid centred on the snake's head and rotated to its heading (start with 11x11), with channels for walls and obstacles, body, tail and food.
  - Food direction and distance, since food may be outside the view.
  - Tail direction.
  - Free space left reachable after each move (flood fill), as a share of all free cells.
- **Actions:** turn left, go straight, turn right.
- **Action masking:** block moves that die immediately, when a safe move exists.
- **Rewards:** +1 for food, -1 for death, a bonus for winning.
- **Starvation limit:** end the game after too many steps without food, scaled to board size and snake length.

## Training

- Start on small boards without obstacles.
- Then mix board sizes and increase obstacle density, up to about 15%.
- Sometimes spawn the snake already long, to practise endgames.
- Training runs silently and never renders.
- Print every few seconds, and write to CSV: games played, steps per second, average score, best score, share of reachable cells filled.
- Save checkpoints regularly, including optimiser state, so a run can resume on either machine.

## Random maps

- New obstacles every training game.
- Every free cell must be reachable from the start (flood fill check; regenerate if not).
- Reject or fix boards with dead ends (cells with only one free neighbour).
- Keep a few clear cells in front of the snake at spawn.
- Each map comes from a seed. Use the project's own random number code, because C++ standard distributions can differ between platforms.
- The same seed, size, density and generator version rebuild the same board.
- Log seeds so failures can be replayed.

## Viewer

- Runs separately from training, even while training is in progress.
- Loads and reloads checkpoints.
- Pick the board size.
- Generate a random map, or draw and edit obstacles with the mouse.
- Watch the snake play at an adjustable speed.
- Saving hand-drawn boards is optional and can be added later.

## Evaluation

- Keep a fixed list of seeds and sizes that is never used in training.
- Compare models on that same list.
- Report average and best fill share, and win rate.

## File structure

```
snake-ai/
├── CMakeLists.txt
├── .gitignore
├── README.md
├── src/
│   ├── game/          # rules, board, map generator
│   ├── env/           # parallel games and observations
│   ├── ai/            # network and PPO
│   ├── train/
│   │   └── main.cpp   # headless trainer
│   └── viewer/
│       └── main.cpp   # raylib window
├── tests/             # game rule checks
├── checkpoints/       # saved models (ignored by Git)
├── runs/              # CSV logs (ignored by Git)
└── build/             # compiler output (ignored by Git)
```

`.gitignore` contains: `build/`, `.DS_Store`, `checkpoints/`, `runs/`, `*.pt`. Models move between machines by cloud drive or USB.

## Roadmap

- [ ] Environment setup and device test on both machines
- [ ] Git repository
- [ ] Game engine and tests
- [ ] Map generator
- [ ] Viewer
- [ ] Parallel environments and observations
- [ ] PPO trainer
- [ ] Fill 10x10
- [ ] Curriculum: mixed sizes and obstacles
- [ ] Evaluation on unseen boards
