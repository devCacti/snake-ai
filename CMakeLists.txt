cmake_minimum_required(VERSION 3.22)
project(snake_ai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
  list(APPEND CMAKE_PREFIX_PATH "C:/libtorch")
else()
  list(APPEND CMAKE_PREFIX_PATH "$ENV{HOME}/libtorch")
endif()

find_package(Torch REQUIRED)

add_executable(snake_ai main.cpp)
target_link_libraries(snake_ai PRIVATE ${TORCH_LIBRARIES})

if(WIN32)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET snake_ai POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${TORCH_DLLS} $<TARGET_FILE_DIR:snake_ai>)
endif()