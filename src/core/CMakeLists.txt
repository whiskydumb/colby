include(FetchContent)

# glm replaces glam. it is pinned rather than tracking a moving branch; as an
# interface dependency it contributes headers only.
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "use glm as headers only")
set(GLM_BUILD_TESTS OFF CACHE BOOL "do not build glm's tests")
set(GLM_BUILD_INSTALL OFF CACHE BOOL "do not install glm")
FetchContent_Declare(
	glm
	GIT_REPOSITORY "https://github.com/g-truc/glm.git"
	GIT_TAG "1.0.1"
	GIT_SHALLOW TRUE
	SOURCE_SUBDIR glm
)
FetchContent_MakeAvailable(glm)

if(TARGET glm-header-only)
	target_include_directories(glm-header-only SYSTEM INTERFACE "${glm_SOURCE_DIR}")
endif()

add_library(
	colby_core
	SHARED
		abi/anim.cpp
		abi/camera.cpp
		abi/character.cpp
		abi/console.cpp
		abi/cvar.cpp
		abi/debug.cpp
		abi/entity.cpp
		abi/input.cpp
		abi/ident.cpp
		abi/joint.cpp
		abi/material.cpp
		abi/mesh.cpp
		abi/mesh_file.cpp
		abi/names.cpp
		abi/navmesh.cpp
		abi/physics.cpp
		abi/pose.cpp
		abi/record.cpp
		abi/skeleton.cpp
		abi/strew.cpp
		abi/texture.cpp
		abi/world.cpp
		error.cpp
		half.cpp
		log.cpp
		path.cpp
		random.cpp
		time.cpp
)
add_library(colby::core ALIAS colby_core)

target_include_directories(colby_core PUBLIC "${CMAKE_SOURCE_DIR}/src")

target_link_libraries(
	colby_core
	PUBLIC
		glm::glm-header-only
)

target_compile_definitions(
	colby_core
	PRIVATE
		COLBY_CORE_BUILD
		COLBY_LOG_TARGET="colby_core"
)

# the rust layout exports colby_core.dll without a unix-style lib prefix, and
# the future module loader keeps that name on every windows toolchain.
set_target_properties(colby_core PROPERTIES PREFIX "")

colby_configure_target(colby_core)

add_subdirectory(tests)
