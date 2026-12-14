cmake_minimum_required(VERSION 3.22)
project(snake_ai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# raylib is used only by the graphical application, not by the game library.
find_package(raylib REQUIRED)

# Prefer the project-local LibTorch cache path, while allowing each machine to
# override it without committing platform-specific paths.
set(SNAKE_LIBTORCH_DIR "" CACHE PATH "Path to the LibTorch distribution")
if(SNAKE_LIBTORCH_DIR)
  list(PREPEND CMAKE_PREFIX_PATH "${SNAKE_LIBTORCH_DIR}")
elseif(DEFINED ENV{LIBTORCH_ROOT})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{LIBTORCH_ROOT}")
elseif(DEFINED ENV{HOME} AND
       EXISTS "$ENV{HOME}/libtorch/share/cmake/Torch/TorchConfig.cmake")
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{HOME}/libtorch")
endif()
find_package(Torch REQUIRED)

# The reusable rule engine can be linked by the UI, tests, and future AI code.
add_library(snake_game
  src/game/game.cpp
  src/game/map_generator.cpp
)
target_include_directories(snake_game PUBLIC include)

# Headless training environments depend on game rules, not on raylib or LibTorch.
add_library(snake_env
  src/env/environment.cpp
)
target_include_directories(snake_env PUBLIC include)
target_link_libraries(snake_env PUBLIC snake_game)

# LibTorch is isolated to the trainer so game/environment tests stay lightweight.
add_library(snake_training
  src/training/training.cpp
  src/training/run_catalog.cpp
)
target_include_directories(snake_training
  PUBLIC include
  PRIVATE ${TORCH_INCLUDE_DIRS}
)
target_link_libraries(snake_training PUBLIC snake_env ${TORCH_LIBRARIES})
separate_arguments(TORCH_COMPILE_OPTIONS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(snake_training PRIVATE ${TORCH_COMPILE_OPTIONS})

# Single graphical executable containing menu, settings, preview, and play UI.
add_executable(snake_app
  apps/app/main.cpp
  src/ui/raylib/game_screen.cpp
  src/ui/raylib/menu.cpp
  src/ui/raylib/settings_screen.cpp
  src/ui/raylib/training_screen.cpp
  src/ui/raylib/watch_screen.cpp
  src/ui/raylib/watch_settings_screen.cpp
  src/ui/raylib/ai_game_screen.cpp
)

target_include_directories(snake_app PRIVATE src/ui/raylib)
target_link_libraries(snake_app PRIVATE raylib snake_training)

# Keep rule tests independent of the windowing system.
include(CTest)
if(BUILD_TESTING)
  add_executable(snake_game_tests tests/game/game_tests.cpp)
  target_link_libraries(snake_game_tests PRIVATE snake_game)
  add_test(NAME snake_game_tests COMMAND snake_game_tests)

  add_executable(snake_environment_tests tests/env/environment_tests.cpp)
  target_link_libraries(snake_environment_tests PRIVATE snake_env)
  add_test(NAME snake_environment_tests COMMAND snake_environment_tests)

  add_executable(snake_training_tests tests/training/training_tests.cpp)
  target_link_libraries(snake_training_tests PRIVATE snake_training)
  add_test(NAME snake_training_tests COMMAND snake_training_tests)
endif()