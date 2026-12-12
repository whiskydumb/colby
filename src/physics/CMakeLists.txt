add_library(colby_physics STATIC physics.cpp)
add_library(colby::physics ALIAS colby_physics)

target_include_directories(colby_physics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_physics
	PUBLIC
		colby_core
)

colby_configure_target(colby_physics)
