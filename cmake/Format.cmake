# formats the c++ tree, or checks it when COLBY_FORMAT_WRITE is off.
# kept as a cmake script so the makefile does not depend on posix shell tools.

if(NOT DEFINED COLBY_ROOT)
	set(COLBY_ROOT ".")
endif()

get_filename_component(colby_root "${COLBY_ROOT}" ABSOLUTE)

file(
	GLOB_RECURSE colby_format_files
	LIST_DIRECTORIES false
	"${colby_root}/src/*.c"
	"${colby_root}/src/*.cpp"
	"${colby_root}/src/*.h"
	"${colby_root}/src/*.hpp"
	"${colby_root}/src/*.inl"
)

find_program(colby_clang_format clang-format)

if(NOT colby_clang_format)
	message(STATUS "clang-format is not installed; formatting step skipped")
elseif(NOT colby_format_files)
	message(STATUS "there are no c++ sources to format yet")
else()
	set(colby_failed 0)

	foreach(colby_file IN LISTS colby_format_files)
		if(COLBY_FORMAT_WRITE)
			execute_process(
				COMMAND "${colby_clang_format}" --style=file -i "${colby_file}"
				RESULT_VARIABLE colby_result
				OUTPUT_VARIABLE colby_output
				ERROR_VARIABLE colby_error
			)
		else()
			execute_process(
				COMMAND "${colby_clang_format}" --style=file --dry-run --Werror "${colby_file}"
				RESULT_VARIABLE colby_result
				OUTPUT_VARIABLE colby_output
				ERROR_VARIABLE colby_error
			)
		endif()

		if(NOT colby_result EQUAL 0)
			math(EXPR colby_failed "${colby_failed} + 1")
			message(STATUS "clang-format failed for ${colby_file}\n${colby_output}${colby_error}")
		endif()
	endforeach()

	if(NOT colby_failed EQUAL 0)
		message(FATAL_ERROR "clang-format reported ${colby_failed} file(s)")
	endif()
endif()
