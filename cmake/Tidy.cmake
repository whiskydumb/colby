# runs clang-tidy over the c++ tree using the debug compile database.
# kept as a cmake script so the makefile does not depend on posix shell tools.

if(NOT DEFINED COLBY_ROOT)
	set(COLBY_ROOT ".")
endif()

get_filename_component(colby_root "${COLBY_ROOT}" ABSOLUTE)
set(colby_build "${colby_root}/build")

file(
	GLOB_RECURSE colby_tidy_files
	LIST_DIRECTORIES false
	"${colby_root}/src/*.c"
	"${colby_root}/src/*.cpp"
)

find_program(colby_clang_tidy clang-tidy)

if(NOT colby_clang_tidy)
	message(STATUS "clang-tidy is not installed; lint step skipped")
elseif(NOT colby_tidy_files)
	message(STATUS "there are no c++ sources to lint yet")
elseif(NOT EXISTS "${colby_build}/compile_commands.json")
	message(FATAL_ERROR "build/compile_commands.json is missing; run the debug build first")
else()
	set(colby_failed 0)

	foreach(colby_file IN LISTS colby_tidy_files)
		execute_process(
			COMMAND "${colby_clang_tidy}" -p "${colby_build}" "${colby_file}"
			RESULT_VARIABLE colby_result
			OUTPUT_VARIABLE colby_output
			ERROR_VARIABLE colby_error
		)

		if(NOT colby_result EQUAL 0)
			math(EXPR colby_failed "${colby_failed} + 1")
			message(STATUS "clang-tidy failed for ${colby_file}\n${colby_output}${colby_error}")
		endif()
	endforeach()

	if(NOT colby_failed EQUAL 0)
		message(FATAL_ERROR "clang-tidy reported ${colby_failed} file(s)")
	endif()
endif()
