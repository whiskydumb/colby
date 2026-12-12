add_executable(colby main.cpp)

target_link_libraries(
	colby
	PRIVATE
		colby_core
		colby_runtime
)

colby_configure_target(colby)

add_test(NAME colby_smoke COMMAND colby)
