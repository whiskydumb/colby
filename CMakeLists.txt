cmake_minimum_required(VERSION 3.26)

project(colby C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(COLBY_WARNINGS_AS_ERRORS "treat compiler warnings as errors" ON)
option(COLBY_ENABLE_ASAN "enable AddressSanitizer for supported compilers" OFF)
option(COLBY_ENABLE_UBSAN "enable UndefinedBehaviorSanitizer for supported compilers" OFF)

# core and the future game modules are dlls, so the shared crt is permanent.
if(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
	set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ColbyOptions)
include(Doctest)
include(Dependencies)

enable_testing()

add_subdirectory(src/core)
add_subdirectory(src/asset)
add_subdirectory(src/audio)
add_subdirectory(src/bake)
add_subdirectory(src/engine)
add_subdirectory(src/net)
add_subdirectory(src/physics)
add_subdirectory(src/script)
add_subdirectory(src/ui)
add_subdirectory(src/editor)
add_subdirectory(src/runtime)
add_subdirectory(src/main)
