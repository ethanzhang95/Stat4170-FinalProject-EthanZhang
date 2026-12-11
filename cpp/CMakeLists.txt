cmake_minimum_required(VERSION 3.25)
project(stat4170_hotpath LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(HOTPATH_SANITIZE "Build with the address and undefined-behaviour sanitizers" OFF)
option(HOTPATH_NATIVE "Tune for this machine's CPU (-march=native). Use only on the box that runs the timings" OFF)
set(HOTPATH_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../data/models/valid/cpp" CACHE PATH
    "Folder with the models written by python/mbo/export_models.py valid (the [fast] tests skip without it)")

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow)
if(HOTPATH_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# The hot path itself: header-only, no third-party dependencies.
# -ffp-contract=off stops the compiler from fusing a*b+c into one FMA instruction, which would change
# the last bit of some results and break bit-exact agreement with Python. Every target that links
# hp_core inherits it. -ffast-math must never be used for the same reason.
add_library(hp_core INTERFACE)
target_include_directories(hp_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(hp_core INTERFACE -ffp-contract=off -fno-fast-math)
if(HOTPATH_NATIVE)
  target_compile_options(hp_core INTERFACE -march=native)
endif()

# Vendored single-header libraries (see third_party/README.md), for apps and tests only.
add_library(hp_third_party INTERFACE)
target_include_directories(hp_third_party SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.8.1
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(Catch2)

add_subdirectory(app)
enable_testing()
add_subdirectory(tests)
