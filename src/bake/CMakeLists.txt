add_library(colby_bake STATIC atlas.cpp bake.cpp)
add_library(colby::bake ALIAS colby_bake)

target_include_directories(colby_bake PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_bake
	PUBLIC
		colby_core
)

colby_configure_target(colby_bake)
