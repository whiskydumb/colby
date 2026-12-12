add_library(colby_editor STATIC editor.cpp)
add_library(colby::editor ALIAS colby_editor)

target_include_directories(colby_editor PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_editor
	PUBLIC
		colby_asset
		colby_core
		colby_engine
)

colby_configure_target(colby_editor)
