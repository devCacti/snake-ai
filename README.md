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
| Build | CMake (3.22+); Visual Studio 2022 on Windows |
| Editor | VS Code with C/C++ and CMake Tools |
| Graphical UI | raylib (retro terminal-inspired) |
| Version control | Git, private GitHub repository |

## Machines

| Machine | Backend | Use |
|---|---|---|
| M5 MacBook Air | Metal (experimental) | Coding and short test runs. No fan, so long runs will likely throttle. |
| Desktop, GTX 1660 (assumed Windows) | CUDA | Long training runs. |

- Windows needs the MSVC compiler from Visual Studio 2022 Build Tools, raylib,
  and LibTorch. CUDA is optional; the CPU LibTorch package is enough to build
  and run the trainer on CPU.
- macOS needs the Xcode command line tools, CMake, Ninja, raylib, and libomp. Install raylib with `brew install raylib`.
- LibTorch lives outside the repository: `~/libtorch` (Mac), `C:\libtorch` (Windows).
- Use Release builds.
- Avoid mixed precision at first, because GTX 16-series cards can produce NaN errors with it.
- LibTorch checkpoints must load on both machines; Metal checkpoints are Apple-only.

On Apple platforms, the experimental **Metal** device is a separate training
backend from LibTorch **MPS**. It keeps game simulation, observations, policy
inference, rollout processing, and PPO updates on Metal. Metal checkpoints use
the `.metal` format and can be loaded by Watch AI on Apple platforms, but are
not compatible with the LibTorch CPU, MPS, or CUDA checkpoint formats and
cannot be used on Windows.

Metal remains experimental. A training iteration now encodes rollout,
inference, capture, simulation, reward calculation, GAE, and all PPO minibatches
into one shared MPS command buffer. This removes the explicit per-step and
per-minibatch submissions and waits. MPSGraph may still commit and continue
internally. The CPU still encodes each step and minibatch and handles
terminal-environment readback/reset at the iteration boundary; the GPU does not
autonomously schedule the training iteration. Compute indirect-command-buffer
execution faulted or crashed on the development Mac, so it is not used as a
GPU-side command scheduler.

The end-to-end Release benchmark compares CPU, LibTorch MPS, and Metal using
the project defaults (64 environments, 128 rollout steps, four PPO epochs, and
the default network sizes); the rate includes rollout and PPO work for one
steady-state iteration. Earlier measurements were taken with curriculum
disabled and do not match the project defaults; they should not be used as a
valid comparison. After encoding the full iteration into one shared command
buffer, one run measured 1,890 CPU, 10,615 MPS, and 9,324 Metal environment
steps/s. This single run does not establish a speedup over the earlier
architecture or your existing training rate. Run
`./build/snake_training_throughput_benchmarks` to compare the backends under
the benchmark configuration, or use your actual training settings for a
meaningful comparison. The simulation-only benchmark (512 environments on
40x40 boards for 128 fixed actions) measured about 78,400 steps/s on Metal
versus 169,600 on CPU. Terminal games are reset at the rollout boundary rather
than immediately, so their environments do not contribute samples for the
remainder of that rollout.

## Build and run

Run these commands from the repository root. The current `snake_app` needs
CMake, raylib, and LibTorch. CMake looks in `~/libtorch` by default; set
`SNAKE_LIBTORCH_DIR` when LibTorch is installed elsewhere.

### macOS

Install raylib if needed with `brew install raylib`, then configure, build, and
run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSNAKE_LIBTORCH_DIR="$HOME/libtorch"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/snake_app
```

### Windows 10/11 x64 (PowerShell)

The following starts from a Windows machine with no development tools
installed. Use the x64 MSVC toolchain; MinGW is not supported by this setup.

#### 1. Install Git, CMake, and the MSVC C++ build tools

Install:

- [Git for Windows](https://git-scm.com/download/win).
- [CMake 3.22 or newer](https://cmake.org/download/). In the installer, add
  CMake to `PATH` (for all users or the current user).
- [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022).
  In Visual Studio Installer, select **Desktop development with C++** and
  include the MSVC v143 x64/x86 build tools, a Windows 10 or 11 SDK, and the
  C++ CMake tools. Visual Studio Community with the same workload also works.

Restart PowerShell after installation, then check:

```powershell
git --version
cmake --version
```

#### 2. Install raylib with vcpkg

Open PowerShell and bootstrap Microsoft's C++ package manager. These commands
clone vcpkg to `C:\vcpkg`, then build and install the x64 raylib package:

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\vcpkg
& C:\vcpkg\bootstrap-vcpkg.bat
& C:\vcpkg\vcpkg.exe install raylib:x64-windows
```

See the [vcpkg getting-started guide](https://learn.microsoft.com/vcpkg/get_started/get-started)
if bootstrapping reports a missing compiler or SDK.

#### 3. Download and extract LibTorch

Follow the [official LibTorch C++ installation guide](https://pytorch.org/cppdocs/installing.html)
to download a Windows x64 **Release** archive. Choose the CPU package for the
simplest setup; it builds and runs without an NVIDIA GPU. Extract the archive
so this file exists:

```text
C:\libtorch\share\cmake\Torch\TorchConfig.cmake
```

If the archive extracts into a nested `libtorch` folder, move that folder to
`C:\libtorch` or update `SNAKE_LIBTORCH_DIR` in the configure command below.

CUDA is optional. To train on an NVIDIA GPU, choose a CUDA-enabled LibTorch
package compatible with the installed NVIDIA driver and GPU. Follow the
requirements shown for that package by PyTorch; do not install a separate CUDA
toolkit unless those requirements or another project you use call for it.
This project uses LibTorch's prebuilt C++ libraries and does not compile custom
CUDA kernels.

#### 4. Clone and build the project

Clone the repository (you need access if it is private), or open PowerShell in
an existing checkout:

```powershell
git clone https://github.com/devCacti/snake-ai.git
Set-Location snake-ai
```

Configure with the Visual Studio 2022 x64 generator. The vcpkg toolchain makes
raylib discoverable, and `SNAKE_LIBTORCH_DIR` points CMake to LibTorch:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake `
  -DVCPKG_TARGET_TRIPLET=x64-windows `
  -DSNAKE_LIBTORCH_DIR=C:/libtorch
cmake --build build --config Release --parallel
$env:PATH = "C:\libtorch\lib;$env:PATH"
ctest --test-dir build -C Release --output-on-failure
```

If LibTorch is installed elsewhere, replace `C:/libtorch` with its actual path.
When changing dependency paths or generators, remove only the generated
`build` directory before configuring again, or use a new build directory.

#### 5. Run the app

Make LibTorch's runtime DLLs discoverable in this PowerShell window, then start
the app:

```powershell
$env:PATH = "C:\libtorch\lib;$env:PATH"
.\build\Release\snake_app.exe
```

The app opens to the main menu. **Play Snake** opens the human-game settings;
**Watch AI** browses saved model runs, watches best/latest checkpoints, and
opens run statistics; **Train AI** opens training configuration and progress.

#### Troubleshooting

- **`raylibConfig.cmake` or `raylib` not found:** confirm raylib installation
  completed, then configure with the vcpkg toolchain file shown above.
- **`TorchConfig.cmake` not found:** check that
  `C:\libtorch\share\cmake\Torch\TorchConfig.cmake` exists and that
  `-DSNAKE_LIBTORCH_DIR` points to the directory containing `share`.
- **Compiler or Windows SDK not found:** use the Visual Studio Installer to
  add the **Desktop development with C++** workload and a Windows SDK, then
  rerun CMake configuration.
- **A LibTorch DLL is missing when launching:** set `PATH` as above, and check
  that the LibTorch archive matches the selected Windows architecture and
  configuration.

## Architecture

- **Game:** snake rules, board, obstacles, food. No dependency on LibTorch or raylib.
- **Environments:** a bounded batch of independent games stepped without
  rendering. Games are currently stepped sequentially; parallelize CPU
  simulation only when benchmarks show it helps.
- **AI:** a small shared policy/value network and PPO, using batched inference
  and updates on the selected backend (accelerator when it is beneficial).
- **Training:** a non-rendering training workflow started from the graphical
  app's menu.
- **Graphical app:** one application with a menu for human play, AI viewing, or
  training.

## Game rules

- Configurable width, height and obstacles.
- The snake dies on hitting a wall, an obstacle or its body.
- Eating food grows the snake by one cell.
- Food spawns only on free cells.
- The game is won only when the snake eats food on the last free,
  non-obstacle cell.
- If the snake traps itself so no food cell remains reachable before eating the
  last free cell, the episode is a loss.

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

These are a deliberately small, testable baseline, to be tuned by held-out
evaluation rather than by training reward alone.

- **Algorithm:** PPO.
- **Network:** shared small CNN encoder with separate policy and value heads.
  The default preset uses convolution widths 16/32/32 and a 128-unit shared
  layer, adjustable in training settings. It is large enough to learn local
  geometry without making rollout updates or checkpoints expensive. The
  default model folder name is `snake_ppo_cnn_small`.
- **Observation:**
  - An 11x11 egocentric grid, centered on the head and rotated so forward is
    always the same direction. Planes distinguish board edges, obstacles,
    snake body/tail, and food.
  - A small normalized feature vector for food and tail direction/distance,
    snake length, reachable free-space share, and starvation progress.
  - The observation shape and normalization are versioned with checkpoints.
    This view covers a 10x10 board, but is partially observed on larger boards;
    loading the same model there is supported as an experiment, not a guarantee
    of successful generalization.
- **Actions:** turn left, go straight, turn right. Three relative actions fit
  the heading-rotated observation, preserve directional symmetry, and omit the
  impossible 180-degree reversal. Human arrow/WASD input is converted to these
  actions, so the interface remains familiar without expanding the AI output.
- **Action masking:** apply `safeActions()` before sampling and when computing
  PPO log-probabilities, but only when at least one action is safe. Explicitly
  handle the all-unsafe state so the policy never receives an invalid
  probability distribution. The mask prevents immediate collisions; it does
  not encode long-term safety.
- **Rewards:** begin with +1 per food, a terminal penalty for death/starvation,
  and a distinct win bonus awarded only for eating the final free cell. A
  trapped state before that is a loss, not a win. Keep reward components
  observable in metrics; avoid arbitrary distance rewards initially, adding
  potential-based shaping only if evaluation shows that sparse feedback is
  blocking learning.
- **Starvation limit:** end an episode after too many steps without food,
  scaled to board size and snake length, to bound unproductive episodes.

## Training

- Use standard on-policy PPO: collect a fixed rollout from a bounded pool of
  seeded environments, compute returns with GAE, normalize advantages, then
  perform a small fixed number of minibatch epochs with clipped policy loss,
  value loss, entropy regularization, and gradient clipping. Start with
  conservative, documented hyperparameters and tune against held-out results.
- The LibTorch CPU, MPS, and CUDA paths simulate environments sequentially on
  CPU, then batch policy and optimizer work on the selected backend. The
  experimental Apple Metal path also runs simulation and rollout processing on
  Metal. Keep rollout storage fixed-size; retain grid observations as bytes,
  pack the rollout once, and gather PPO minibatches from that packed batch.
  Benchmark CPU and available accelerators instead of assuming a GPU is always
  faster, and bound environment count and rollout size to the machine's memory.
- The default PPO minibatch is 256, giving each rollout many optimizer updates
  rather than prioritizing large-batch throughput. Larger minibatches change
  gradient noise, so compare them using held-out evaluation. Evaluations use
  64 fixed-seed games by default to make win-rate and curriculum decisions less
  noisy. The displayed
  environment-steps/second rate includes rollout collection and PPO updates,
  but excludes evaluation and checkpoint writing; it is not raw game-simulation
  throughput.
- Curriculum: begin with a smaller empty board, then the selected empty board,
  add the configured obstacle density, and finally vary starting snake length.
  Retain one simpler case for every three current-difficulty games, and advance
  after two consecutive evaluations meet the configured win-rate threshold.
  The obstacle density defaults to 0%, so obstacles are opt-in.
  Larger boards are a later generalization test, not a promise.
- Keep training headless and off the UI thread. The app should display
  iteration, environment steps/second, recent score and fill metrics, and
  evaluation results, while allowing pause and graceful stop.
- Use independent training seeds and a deterministic evaluation seed stream.
  Record episodes, food and terminal reward components, score, win rate, fill
  share, throughput, configuration, seed, and backend in a run log. Define fill
  share against the number of cells reachable at episode start so results are
  comparable across maps.
- The training setup screen groups run/checkpoint, environment/curriculum,
  network, and PPO/reward settings into separate sections. It should offer a
  user-editable model folder name, defaulting to `snake_ppo_cnn_small`, plus a
  recommended curriculum and automatic device selection. Environment count,
  Torch CPU threads, rollout length, update count, board/difficulty settings,
  network widths, PPO hyperparameters, reward values, evaluation cadence, and
  checkpoint cadence are editable and initialized to recommended defaults.
  Store each run's checkpoint files, metadata, configuration, and telemetry
  together under `runs/<model-name>/<run-id>/`; reject unsafe model folder
  names and avoid silently overwriting an existing run. Selecting a setting
  shows a short explanation in the help strip at the bottom of the screen.
- Save `latest` periodically and retain the best held-out checkpoint. Include
  model/observation versions, PPO and curriculum settings, optimizer state,
  progress counters, and RNG state so interrupted training can resume. Per-
  episode logs include seeds and outcomes. A resumed run restores the model,
  optimizer and counters, then starts fresh environments at an iteration
  boundary. Write checkpoints atomically
  and load tensors through a portable device path so CUDA/MPS/CPU runs can
  exchange models.
- Each run folder contains `model.info` with its display name, creation time,
  device, model shape, and training-board settings. The Watch AI browser lists
  runs, lets the user rename or delete a run, and exposes its best and latest
  saved checkpoints. Existing runs using separate `checkpoints/` and `runs/`
  folders remain discoverable and resumable.
- The training progress screen can open either saved checkpoint in a separate
  CPU inference viewer without sharing the live training model. Return to the
  progress screen to continue monitoring training.
- The Watch AI model tab lets the user choose a starting playback speed from
  1 to 30 ticks per second; speed remains adjustable during playback. Its
  **Training Stats** tab plots score, win rate, fill share, reward, throughput,
  and learning rate from `metrics.csv`; learning rates are recorded with
  sufficient precision and shown in scientific notation. Older rounded logs
  recover learning-rate values from their configuration when possible. It also
  summarizes episode outcomes from `episodes.csv`. Large metric histories are
  downsampled for display while episode aggregates are streamed across the full
  log.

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
- Training will open a setup screen for the model folder name and recommended
  run settings, with detailed editable environment, network, PPO, reward, and
  checkpoint values. Its responsive progress screen reports training status,
  throughput, episode/evaluation metrics, and curriculum stage; it never
  renders a game board. Training work must not block drawing or input.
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
- Watch AI browses checkpoint runs and can play best/latest checkpoints at an
  adjustable speed; the viewer supports replay and pause.
- Training statistics are graphed from the run's CSV logs instead of exposing a
  spreadsheet-style CSV table.
- Hand-drawn map editing is planned.
- Saving hand-drawn boards is optional and can be added later.
- Training uses the headless PPO workflow and the progress screen.
- The current menu is designed to be lightweight: simple 2D drawing capped at
  60 FPS, with static text and no per-frame C++ string allocations. It has not
  been profiled yet, so actual resource use is not measured.

## Evaluation

- Training evaluates on a deterministic set of seeds that is separate from the
  training seed stream, at the configured board dimensions and current
  curriculum stage. A broader fixed benchmark across board sizes is still
  needed before claiming generalization.
- Compare models on the same evaluation settings. Report average fill share and
  score, win rate, and best fill share. Fill share is the fraction of cells
  reachable at the start that are occupied by the snake at episode end.

## Project structure

This is the current source layout. Generated run data and build output are
created locally and are not committed.

```
snake-ai/
├── CMakeLists.txt
├── cmake/
├── include/
│   └── snake/
│       ├── game/
│       ├── env/
│       └── training/
├── src/
│   ├── game/
│   ├── env/
│   ├── training/
│   └── ui/
│       └── raylib/
├── apps/
│   └── app/
│       └── main.cpp
├── tests/
│   ├── game/
│   ├── env/
│   └── training/
├── runs/
│   └── <model-name>/<run-id>/
└── build/
```

### Source folders

- `include/snake/` contains headers that form the interfaces between parts of
  the program. Keep implementation-only headers beside their `.cpp` files in
  `src/`.
- `src/game/` implements the board, snake, food, obstacles, game rules, and
  reproducible map generation. It must not depend on raylib or LibTorch.
- `src/env/` adapts game instances into training environments, builds
  observations, and manages batches of games.
- `src/training/` contains the policy, training loop, curriculum, checkpoint
  handling, metrics, and evaluation orchestration.
- `src/ui/raylib/` handles menus, drawing, and keyboard or mouse input. It
  translates user input into game actions; it does not implement game rules.
- `apps/app/` contains the graphical program's entry point and connects its
  human-play, AI-viewing, and training modes.
- `tests/` holds automated tests, grouped by the component they exercise.

### Data and generated files

- `runs/<model-name>/<run-id>/` contains `model.info`, `config.txt`, checkpoint
  files and pointers, and CSV telemetry. Keep this generated data out of Git.
- Older installations may still have checkpoints under
  `checkpoints/<model-name>/<run-id>/`; these remain readable, but new runs use
  the unified `runs/` layout.
- `build/` holds compiler and CMake output. Keep it out of Git.

Keep the game library independent of UI and machine-learning dependencies.
The app links the UI and the modes it offers; tests and the game library should
not need to link raylib unnecessarily.

`.gitignore` excludes `build/`, `.DS_Store`, legacy `checkpoints/`, `runs/`,
and `*.pt`. Models move between machines by cloud drive or USB.

## Roadmap

- [ ] Environment setup and device test on both machines
- [ ] Git repository
- [x] Game engine and tests
- [x] Seeded random map generator
- [x] Menu, game settings, preview, and initial human-play mode
- [x] Headless batched environments and observations
- [x] PPO trainer, checkpointing, and training UI
- [ ] Fill 10x10
- [ ] Curriculum: mixed sizes and obstacles
- [x] Evaluation on fixed unseen seeds
