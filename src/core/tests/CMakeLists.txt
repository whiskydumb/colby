colby_add_doctest(
	colby_core_tests
	colby::core
	main.cpp
	abi_tests.cpp
	anim_tests.cpp
	camera_tests.cpp
	character_tests.cpp
	console_tests.cpp
	cvar_tests.cpp
	input_tests.cpp
	material_tests.cpp
	mesh_tests.cpp
	mesh_file_tests.cpp
	navmesh_tests.cpp
	physics_tests.cpp
	pose_tests.cpp
	texture_tests.cpp
	terrain_strew_tests.cpp
	defer_tests.cpp
	error_tests.cpp
	half_tests.cpp
	log_tests.cpp
	path_tests.cpp
	random_tests.cpp
	skeleton_tests.cpp
	time_tests.cpp
)

target_compile_definitions(colby_core_tests PRIVATE COLBY_LOG_TARGET="colby_core" "COLBY_TEST_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"")

# the logger reads COLBY_LOG once per process; pin it so the ported tests do
# not depend on the shell they were started from.
set_tests_properties(colby_core_tests PROPERTIES ENVIRONMENT "COLBY_LOG=info,colby=debug")
