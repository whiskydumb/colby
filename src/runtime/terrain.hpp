#pragma once

// turning terrain descriptions into geometry, and unmaking it again.

#include "core/abi/world.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace colby::runtime::terrain {

	inline constexpr std::string_view PREFIX{"terrain."};

	/// what has been built, so that nothing is built twice.
	struct Ground {
		std::vector<std::optional<std::pair<core::abi::Terrain, core::abi::EntityId>>> built;
		std::uint64_t triangles = 0;
	};

	/// brings the world's geometry in line with its terrain records.
	void sync(core::abi::World& world, Ground& ground);

} // namespace colby::runtime::terrain
