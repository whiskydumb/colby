#pragma once

// the core library is shared so that its logger and every other process-wide
// state exist exactly once for the host and the game module.
#if defined(_WIN32) && defined(COLBY_CORE_BUILD)
	#define COLBY_CORE_API __declspec(dllexport)
#elif defined(_WIN32)
	#define COLBY_CORE_API __declspec(dllimport)
#else
	#define COLBY_CORE_API
#endif
