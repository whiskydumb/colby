add_library(colby_net STATIC net.cpp)
add_library(colby::net ALIAS colby_net)

target_include_directories(colby_net PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_net
	PUBLIC
		colby_core
)

colby_configure_target(colby_net)
