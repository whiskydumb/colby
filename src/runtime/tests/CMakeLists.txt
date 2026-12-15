colby_add_doctest(
	colby_runtime_tests
	colby::runtime
	main.cpp
	input_tests.cpp
	step_tests.cpp
	systems_tests.cpp
)

target_link_libraries(colby_runtime_tests PRIVATE colby::physics)
target_compile_definitions(colby_runtime_tests PRIVATE COLBY_LOG_TARGET="colby_runtime_tests")
set_tests_properties(colby_runtime_tests PROPERTIES ENVIRONMENT "COLBY_LOG=info,colby=debug")
