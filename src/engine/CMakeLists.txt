add_library(colby_engine STATIC engine.cpp)
add_library(colby::engine ALIAS colby_engine)

target_include_directories(colby_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_engine
	PUBLIC
		colby_core
)

colby_configure_target(colby_engine)
