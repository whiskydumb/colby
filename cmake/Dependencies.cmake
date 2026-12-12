include_guard(GLOBAL)

include(FetchContent)

# the mingw cmake build used on windows can be linked without a default trust
# store. use git for windows' ca bundle when it is present rather than weakening
# tls verification; the archives remain pinned by sha256 either way.
if(WIN32 AND NOT DEFINED CMAKE_TLS_CAINFO)
	if(DEFINED ENV{CMAKE_TLS_CAINFO})
		set(CMAKE_TLS_CAINFO "$ENV{CMAKE_TLS_CAINFO}")
	elseif(EXISTS "C:/Program Files/Git/usr/ssl/certs/ca-bundle.crt")
		set(CMAKE_TLS_CAINFO "C:/Program Files/Git/usr/ssl/certs/ca-bundle.crt")
	endif()
endif()

# sdl is shared deliberately: colby_engine.dll and the host executable both
# call into it, and two statically linked copies would have independent
# subsystem state. one SDL3.dll keeps window, events and vulkan surface calls
# in the same implementation instance.
set(SDL_SHARED ON CACHE BOOL "build SDL3 as a shared library")
set(SDL_STATIC OFF CACHE BOOL "do not build a second SDL3 copy")
set(SDL_TEST_LIBRARY OFF CACHE BOOL "SDL's own test library is not part of colby")
set(SDL_TESTS OFF CACHE BOOL "SDL's own tests are not part of colby")
set(SDL_EXAMPLES OFF CACHE BOOL "SDL's examples are not part of colby")
set(SDL_INSTALL OFF CACHE BOOL "colby does not install its SDL build tree")
set(SDL_UNINSTALL OFF CACHE BOOL "colby does not generate SDL uninstall rules")

# colby draws through its own vulkan backend. the renderer/gio/camera/sensor
# helpers would be dead weight here; video, keyboard/mouse input, joystick,
# haptics, hidapi and audio stay enabled.
set(SDL_GPU OFF CACHE BOOL "colby uses its own vulkan backend, not SDL GPU")
set(SDL_RENDER OFF CACHE BOOL "colby uses its own vulkan backend, not SDL render")
set(SDL_CAMERA OFF CACHE BOOL "camera input is outside the engine's input scope")
set(SDL_DIALOG OFF CACHE BOOL "native dialogs are outside step 3")
set(SDL_TRAY OFF CACHE BOOL "tray integration is outside step 3")
set(SDL_SENSOR OFF CACHE BOOL "motion sensors are outside the engine's input scope")

FetchContent_Declare(
	sdl
	URL "https://github.com/libsdl-org/SDL/releases/download/release-3.4.22/SDL3-3.4.22.tar.gz"
	URL_HASH "SHA256=60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427"
	DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(sdl)
