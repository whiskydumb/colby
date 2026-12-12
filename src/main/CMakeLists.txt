add_executable(colby main.cpp)

target_link_libraries(
	colby
	PRIVATE
		colby_core
		colby_runtime
)

target_compile_definitions(colby PRIVATE COLBY_LOG_TARGET="colby")
colby_configure_target(colby)

add_test(NAME colby_smoke COMMAND colby --frames 60)
add_test(NAME colby_resize_stress COMMAND colby --frames 90 --resize-stress)

set_tests_properties(
	colby_smoke
	colby_resize_stress
	PROPERTIES
		TIMEOUT 30
		ENVIRONMENT "COLBY_LOG=info,colby=debug"
)
