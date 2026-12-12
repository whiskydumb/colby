add_library(colby_script STATIC script.cpp)
add_library(colby::script ALIAS colby_script)

target_include_directories(colby_script PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_script
	PUBLIC
		colby_asset
		colby_core
)

colby_configure_target(colby_script)
