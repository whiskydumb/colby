add_library(colby_audio STATIC audio.cpp)
add_library(colby::audio ALIAS colby_audio)

target_include_directories(colby_audio PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(
	colby_audio
	PUBLIC
		colby_core
)

colby_configure_target(colby_audio)
