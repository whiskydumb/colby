add_library(colby_runtime STATIC runtime.cpp)
add_library(colby::runtime ALIAS colby_runtime)

target_include_directories(colby_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_runtime
	PUBLIC
		colby_asset
		colby_audio
		colby_bake
		colby_core
		colby_editor
		colby_engine
		colby_net
		colby_physics
		colby_script
		colby_ui
)

colby_configure_target(colby_runtime)
