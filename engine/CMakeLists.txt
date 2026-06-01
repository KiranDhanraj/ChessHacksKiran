cmake_minimum_required(VERSION 3.16)
project(nnue_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to Release for maximum speed
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler speed flags
if(MSVC)
  add_compile_options(/O2 /arch:AVX2 /fp:fast)
else()
  add_compile_options(-O3 -march=native -funroll-loops -ffast-math)
endif()

# ── Chess library (Disservin/chess-library, header-only) ─────────────────────
# Provides move generation, board representation, and UCI move parsing.
# API docs: https://disservin.github.io/chess-library/
include(FetchContent)
FetchContent_Declare(
  chess
  GIT_REPOSITORY https://github.com/Disservin/chess-library.git
  GIT_TAG        master
)
FetchContent_MakeAvailable(chess)

# ── Engine executable ─────────────────────────────────────────────────────────
add_executable(nnue_engine nnue_engine.cpp)

# The chess library is header-only; link or just include its source dir
if(TARGET chess)
  target_link_libraries(nnue_engine PRIVATE chess)
endif()

# Fallback include paths in case the library doesn't create a CMake target
target_include_directories(nnue_engine PRIVATE
  ${chess_SOURCE_DIR}/src
  ${chess_SOURCE_DIR}/include
)

# After build, copy the binary up to engine/ so Python can find it
add_custom_command(TARGET nnue_engine POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy
    $<TARGET_FILE:nnue_engine>
    ${CMAKE_CURRENT_SOURCE_DIR}/$<TARGET_FILE_NAME:nnue_engine>
  COMMENT "Copying nnue_engine to engine/"
)
