include_guard(GLOBAL)

# one doctest executable per crate, registered as one ctest test. crates copy
# this pattern rather than inventing their own test layout.
# @param target - the test executable target
# @param crate - the crate target it tests
function(colby_add_doctest target crate)
	add_executable("${target}" ${ARGN})
	target_link_libraries("${target}" PRIVATE "${crate}")
	target_include_directories("${target}" SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/third_party")
	colby_configure_target("${target}")
	add_test(NAME "${target}" COMMAND "${target}")
endfunction()
