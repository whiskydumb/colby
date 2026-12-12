#pragma once

#if defined(_WIN32) && defined(COLBY_CORE_BUILD)
	#define COLBY_CORE_API __declspec(dllexport)
#elif defined(_WIN32)
	#define COLBY_CORE_API __declspec(dllimport)
#else
	#define COLBY_CORE_API
#endif

namespace colby::core {

	/// returns zero while this crate is a port scaffold.
	[[nodiscard]] COLBY_CORE_API int scaffold_version();

} // namespace colby::core
