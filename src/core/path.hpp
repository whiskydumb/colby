#pragma once

// path arithmetic that does not touch the filesystem.
//
// the asset compiler resolves what a source names before the file exists, and
// the launcher compares spellings of a project directory that may lead
// through a directory nobody ever made. canonicalize is the filesystem's
// answer; this one is the same on both platforms whether anything is there or
// not.

#include "core/api.hpp"

#include <filesystem>

namespace colby::core {

	/// resolves `.` and `..` without touching the filesystem.
	///
	/// a step up over nothing stays a step up: a tree named `../project` has
	/// to keep its shape when something is compared against it.
	///
	/// @param path - the path to fold
	/// @return the same path with every `.` dropped and every `..` taken
	/// against the name before it
	[[nodiscard]] COLBY_CORE_API std::filesystem::path lexical(const std::filesystem::path& path);

} // namespace colby::core
