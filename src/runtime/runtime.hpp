#pragma once

// the minimal host loop for the native window backend.

#include "core/error.hpp"

#include <string>
#include <vector>

namespace colby::runtime {

	/// runs the window loop described by the command line.
	///
	/// step 3 knows only three arguments: `--frames N` for a bounded smoke run,
	/// `--resize-stress` for programmatic swapchain recreation coverage, and
	/// otherwise the window runs until close or Escape.
	///
	/// @param arguments - command line words without the executable name
	/// @return ok after a clean shutdown, or the first failure
	[[nodiscard]] core::Result<> run(const std::vector<std::string>& arguments);

} // namespace colby::runtime
