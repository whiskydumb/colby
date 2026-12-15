colby_add_doctest(
	colby_engine_tests
	colby::engine
	main.cpp
	mesh_capture_tests.cpp
	shadow_tests.cpp
	decal_tests.cpp
	detail_tests.cpp
)

target_compile_definitions(colby_engine_tests PRIVATE COLBY_LOG_TARGET="colby_engine_tests")
set_tests_properties(colby_engine_tests PROPERTIES ENVIRONMENT "COLBY_LOG=info,colby=debug")
