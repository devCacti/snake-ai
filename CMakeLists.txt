cmake_minimum_required(VERSION 3.22)
project(snake_ai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(raylib REQUIRED)

add_executable(snake_app
  apps/app/main.cpp
  src/ui/raylib/menu.cpp
)

target_include_directories(snake_app PRIVATE src/ui/raylib)
target_link_libraries(snake_app PRIVATE raylib)