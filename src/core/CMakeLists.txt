add_library(colby_core SHARED core.cpp)
add_library(colby::core ALIAS colby_core)

target_include_directories(colby_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_compile_definitions(colby_core PRIVATE COLBY_CORE_BUILD)

# the rust layout exports colby_core.dll without a unix-style lib prefix, and
# the future module loader keeps that name on every windows toolchain.
set_target_properties(colby_core PROPERTIES PREFIX "")

colby_configure_target(colby_core)
