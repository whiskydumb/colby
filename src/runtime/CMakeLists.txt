add_library(colby_lodepng STATIC "${CMAKE_SOURCE_DIR}/third_party/lodepng/lodepng.cpp")
target_include_directories(colby_lodepng PUBLIC "${CMAKE_SOURCE_DIR}/third_party/lodepng")
add_library(colby_runtime STATIC runtime.cpp input.cpp step.cpp digest.cpp terrain.cpp strew.cpp sparks.cpp)
add_library(colby::runtime ALIAS colby_runtime)

target_include_directories(colby_runtime PUBLIC "${CMAKE_SOURCE_DIR}/src")

target_link_libraries(
	colby_runtime
	PUBLIC
		colby_core
		colby_engine
	PRIVATE
		SDL3::SDL3
		colby_lodepng
		colby_physics
)

target_compile_definitions(
	colby_runtime
	PRIVATE
		COLBY_LOG_TARGET="colby_runtime"
		"COLBY_SHADER_DIRECTORY=\"${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders\""
)

colby_configure_target(colby_runtime)

add_subdirectory(tests)
