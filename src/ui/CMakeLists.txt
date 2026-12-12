add_library(colby_ui STATIC ui.cpp)
add_library(colby::ui ALIAS colby_ui)

target_include_directories(colby_ui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_ui
	PUBLIC
		colby_core
		colby_engine
)

colby_configure_target(colby_ui)
