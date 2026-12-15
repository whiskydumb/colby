#pragma once

// keeping the world's strewn copies in line with its strewing records.

#include "core/abi/world.hpp"

namespace colby::runtime::strew {

	inline constexpr std::string_view MASKED{"strew.mask"};
	inline constexpr std::string_view PREFIX{"strewn."};

	/// brings the world's strewn table in line with its strewing records.
	void sync(core::abi::World& world);

} // namespace colby::runtime::strew
