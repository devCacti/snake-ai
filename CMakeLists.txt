cmake_minimum_required(VERSION 3.22)
project(snake_ai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# raylib is used only by the graphical application, not by the game library.
find_package(raylib REQUIRED)

# The reusable rule engine can be linked by the UI, tests, and future AI code.
add_library(snake_game
  src/game/game.cpp
  src/game/map_generator.cpp
)
target_include_directories(snake_game PUBLIC include)

# Single graphical executable containing menu, settings, preview, and play UI.
add_executable(snake_app
  apps/app/main.cpp
  src/ui/raylib/game_screen.cpp
  src/ui/raylib/menu.cpp
  src/ui/raylib/settings_screen.cpp
)

target_include_directories(snake_app PRIVATE src/ui/raylib)
target_link_libraries(snake_app PRIVATE raylib snake_game)

# Keep rule tests independent of the windowing system.
include(CTest)
if(BUILD_TESTING)
  add_executable(snake_game_tests tests/game/game_tests.cpp)
  target_link_libraries(snake_game_tests PRIVATE snake_game)
  add_test(NAME snake_game_tests COMMAND snake_game_tests)
endif()