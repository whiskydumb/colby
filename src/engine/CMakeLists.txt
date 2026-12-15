include(FetchContent)
include(Slang)

find_package(Vulkan REQUIRED)

set(VMA_ENABLE_INSTALL OFF CACHE BOOL "colby does not install vma")
FetchContent_Declare(
	vma
	URL "https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/v3.5.0.tar.gz"
	URL_HASH "SHA256=c5f3db848fca9cb9726b41f256cc3007773321fa92a86d1e0902e66474e8a9e3"
	DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(vma)

add_library(
	colby_engine
	SHARED
		engine.cpp
		gpu.cpp
		renderer.cpp
		mesh_capture.cpp
		brdf.cpp
		decal.cpp
		detail.cpp
		post.cpp
		scene.cpp
		shadow.cpp
		scene_capture.cpp
		shader.cpp
		vma.cpp
)
add_library(colby::engine ALIAS colby_engine)

target_include_directories(colby_engine PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_include_directories(colby_engine SYSTEM PRIVATE "${vma_SOURCE_DIR}/include")

target_link_libraries(
	colby_engine
	PUBLIC
		colby_core
		colby_bake
		Vulkan::Vulkan
	PRIVATE
		SDL3::SDL3
)

target_compile_definitions(
	colby_engine
	PRIVATE
		COLBY_ENGINE_BUILD
		COLBY_LOG_TARGET="colby_engine"
)

set_target_properties(colby_engine PROPERTIES PREFIX "")
colby_configure_target(colby_engine)

add_slang_shader(colby_engine shaders/triangle.slang)
add_slang_shader(colby_engine shaders/camera_cube.slang)
add_slang_shader(colby_engine shaders/mesh_scene.slang)
add_slang_shader(colby_engine shaders/post.slang)
add_slang_shader(colby_engine shaders/scene.slang)
add_slang_shader(colby_engine shaders/occlusion.slang)
add_slang_shader(colby_engine shaders/reflection.slang)
add_slang_shader(colby_engine shaders/haze.slang)
add_slang_shader(colby_engine shaders/focus.slang)
add_slang_shader(colby_engine shaders/cover.slang)
add_slang_shader(colby_engine shaders/sparks.slang)
add_slang_shader(colby_engine shaders/lines.slang)
add_slang_shader(colby_engine shaders/shadow.slang)

add_subdirectory(tests)
