include_guard(GLOBAL)

# applies the compiler contract shared by every colby target.
# @param target - the target to configure
function(colby_configure_target target)
	if(NOT TARGET "${target}")
		message(FATAL_ERROR "colby_configure_target called for unknown target: ${target}")
	endif()

	target_compile_features("${target}" PRIVATE cxx_std_23)

	set(colby_msvc_frontend OFF)
	if(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
		set(colby_msvc_frontend ON)
	endif()

	if(colby_msvc_frontend)
		target_compile_options("${target}" PRIVATE /W4 /permissive- /fp:precise /EHsc)

		if(COLBY_WARNINGS_AS_ERRORS)
			target_compile_options("${target}" PRIVATE /WX)
		endif()
	else()
		target_compile_options("${target}" PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)

		if(COLBY_WARNINGS_AS_ERRORS)
			target_compile_options("${target}" PRIVATE -Werror)
		endif()
	endif()

	# mingw's c++ runtime otherwise lives beside the compiler rather than in
	# windows, and ctest cannot load even a correct executable from another
	# shell. the ucrt itself remains dynamically linked.
	if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
		target_link_options("${target}" PRIVATE -static-libstdc++ -static-libgcc)
	endif()

	if(COLBY_ENABLE_ASAN)
		if(colby_msvc_frontend)
			target_compile_options("${target}" PRIVATE /fsanitize=address /Zi)
			target_link_options("${target}" PRIVATE /fsanitize=address)
		else()
			target_compile_options("${target}" PRIVATE -fsanitize=address -fno-omit-frame-pointer)
			target_link_options("${target}" PRIVATE -fsanitize=address)
		endif()
	endif()

	if(COLBY_ENABLE_UBSAN)
		if(colby_msvc_frontend)
			message(WARNING "UndefinedBehaviorSanitizer is not available through the MSVC frontend; option ignored")
		else()
			target_compile_options("${target}" PRIVATE -fsanitize=undefined -fno-omit-frame-pointer)
			target_link_options("${target}" PRIVATE -fsanitize=undefined)
		endif()
	endif()
endfunction()
