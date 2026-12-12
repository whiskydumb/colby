add_library(colby_asset STATIC asset.cpp)
add_library(colby::asset ALIAS colby_asset)

target_include_directories(colby_asset PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_asset
	PUBLIC
		colby_core
)

colby_configure_target(colby_asset)
