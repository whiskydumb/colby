#pragma once

// the minimal host loop for the native window backend.

#include "core/error.hpp"

#include <string>
#include <vector>

namespace colby::runtime {

	/// runs the window loop described by the command line.
	///
	/// `--frames N` is a bounded windowed smoke run, `--resize-stress`
	/// exercises swapchain recreation, `--mesh-diff` keeps the offline mesh
	/// control, `--scene-diff` keeps the offline pbr scene control, and `--steps N` runs the deterministic input digest
	/// without a window or GPU. otherwise the window runs until close or Escape.
	///
	/// @param arguments - command line words without the executable name
	/// @return ok after a clean shutdown, or the first failure
	[[nodiscard]] core::Result<> run(const std::vector<std::string>& arguments);

} // namespace colby::runtime
