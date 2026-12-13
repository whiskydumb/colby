include_guard(GLOBAL)

include(FetchContent)

# slangc is a build-time tool only. the pinned release archive is unpacked in
# the build tree, never vendored into git, and the small sanity run below makes
# a broken or partial download fail at configure time rather than at the first
# shader.
set(COLBY_SLANG_VERSION "2026.23.1")
set(COLBY_SLANG_ARCHIVE_HASH "SHA256=88957ecbd51e0c45f6eab1c884138dc8a8f77a7f6b8963c9f01931a12e2eca43")

if(NOT COLBY_SLANGC_EXECUTABLE)
	FetchContent_Declare(
		slang
		URL "https://github.com/shader-slang/slang/releases/download/v${COLBY_SLANG_VERSION}/slang-${COLBY_SLANG_VERSION}-windows-x86_64.zip"
		URL_HASH "${COLBY_SLANG_ARCHIVE_HASH}"
		DOWNLOAD_EXTRACT_TIMESTAMP TRUE
	)
	FetchContent_MakeAvailable(slang)

	find_program(
		COLBY_SLANGC_EXECUTABLE
		NAMES slangc slangc.exe
		PATHS "${slang_SOURCE_DIR}/bin"
		NO_DEFAULT_PATH
	)

	if(NOT COLBY_SLANGC_EXECUTABLE)
		message(FATAL_ERROR "slangc was not found in the pinned slang archive")
	endif()

	set(COLBY_SLANGC_EXECUTABLE "${COLBY_SLANGC_EXECUTABLE}" CACHE FILEPATH "pinned slang shader compiler" FORCE)
endif()

execute_process(
	COMMAND "${COLBY_SLANGC_EXECUTABLE}" -v
	RESULT_VARIABLE colby_slangc_result
	OUTPUT_VARIABLE colby_slangc_stdout
	ERROR_VARIABLE colby_slangc_stderr
	OUTPUT_STRIP_TRAILING_WHITESPACE
	ERROR_STRIP_TRAILING_WHITESPACE
)

if(NOT colby_slangc_result EQUAL 0)
	message(FATAL_ERROR "slangc -v failed (${colby_slangc_result}): ${colby_slangc_stderr}")
endif()

# slangc prints its version on stderr in the windows release binaries.
set(colby_slangc_version "${colby_slangc_stdout}${colby_slangc_stderr}")
if(NOT colby_slangc_version STREQUAL COLBY_SLANG_VERSION)
	message(FATAL_ERROR "slangc version mismatch: expected ${COLBY_SLANG_VERSION}, got ${colby_slangc_version}")
endif()

# compiles one .slang source to SPIR-V 1.5 next to the executables, in
# bin/shaders. entry points marked [shader("vertex")] / [shader("fragment")]
# are embedded in the same module; the pipeline selects them by name.
# @param target - the target whose build depends on the shader
# @param source - the .slang source path, relative to the current source dir
function(add_slang_shader target source)
	if(NOT TARGET "${target}")
		message(FATAL_ERROR "add_slang_shader called for unknown target: ${target}")
	endif()

	get_filename_component(colby_shader_source "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
	get_filename_component(colby_shader_name "${source}" NAME_WE)
	set(colby_shader_output_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders")
	set(colby_shader_output "${colby_shader_output_dir}/${colby_shader_name}.spv")
	set(colby_shader_depfile "${colby_shader_output}.d")
	set(colby_shader_target "${target}_shader_${colby_shader_name}")

	add_custom_command(
		OUTPUT "${colby_shader_output}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${colby_shader_output_dir}"
		COMMAND
			"${COLBY_SLANGC_EXECUTABLE}" "${colby_shader_source}"
			-target spirv
			-matrix-layout-column-major
			-capability spirv_1_5
			-depfile "${colby_shader_depfile}"
			-o "${colby_shader_output}"
		MAIN_DEPENDENCY "${colby_shader_source}"
		DEPENDS "${COLBY_SLANGC_EXECUTABLE}"
		DEPFILE "${colby_shader_depfile}"
		COMMENT "slang ${colby_shader_name}.spv"
		VERBATIM
	)

	add_custom_target("${colby_shader_target}" DEPENDS "${colby_shader_output}")
	add_dependencies("${target}" "${colby_shader_target}")
endfunction()
