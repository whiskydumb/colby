#pragma once

// small helpers with no better home.

#include "core/defer.hpp"
#include "core/half.hpp"
#include "core/path.hpp"

#include <utility>

namespace colby::core {

	/// replaces the value behind a mutable reference and returns the old one.
	///
	/// @param state - the slot to overwrite
	/// @param source - the value to move into it
	/// @return the value that was there before
	/// @ref COLBY_SCOPE_RESTORE uses the same exchange to remember what to put back.
	template <class T>
	[[nodiscard]] T exchange(T& state, T source) {
		return std::exchange(state, std::move(source));
	}

} // namespace colby::core
