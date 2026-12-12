#pragma once

// engine is shared for the same reason core is: the process has one gpu and
// future game modules must not carry a second device or a second vulkan loader
// across the module boundary.
#if defined(_WIN32) && defined(COLBY_ENGINE_BUILD)
	#define COLBY_ENGINE_API __declspec(dllexport)
#elif defined(_WIN32)
	#define COLBY_ENGINE_API __declspec(dllimport)
#else
	#define COLBY_ENGINE_API
#endif
