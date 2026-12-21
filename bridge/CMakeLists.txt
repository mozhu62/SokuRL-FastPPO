cmake_minimum_required(VERSION 3.20)
project(SokuPpoBridge LANGUAGES CXX)
set(SOKU_ENABLE_PPO_STREAM ON CACHE BOOL "Enable PPO frame stream" FORCE)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../tools/soku-data-monitor" monitor)
