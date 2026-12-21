cmake_minimum_required(VERSION 3.20)
project(SokuFastTrain LANGUAGES CXX)

if(NOT MSVC)
    message(FATAL_ERROR "SokuFastTrain requires 32-bit MSVC toolchain (-A Win32).")
endif()
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "th123.exe and SokuLib are 32-bit; pass -A Win32.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SOKULIB_DIR "$ENV{SOKULIB_DIR}" CACHE PATH "Path to SokuLib-dev directory")
add_subdirectory("${SOKULIB_DIR}" "${CMAKE_BINARY_DIR}/SokuLib" EXCLUDE_FROM_ALL)

add_library(SokuFastTrain MODULE SokuFastTrain.cpp)
target_compile_definitions(SokuFastTrain PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    DIRECTINPUT_VERSION=0x0800
)
target_compile_options(SokuFastTrain PRIVATE /utf-8 /O2)
target_link_libraries(SokuFastTrain PRIVATE SokuLib user32)
set_target_properties(SokuFastTrain PROPERTIES
    PREFIX ""
    OUTPUT_NAME "SokuFastTrain"
)
