#pragma once

// particles thrown from entities into one flat world pool.

#include "core/abi/world.hpp"

namespace colby::runtime::sparks {

	/// throws what is owed, then ages, moves and sweeps the pool.
	void step(core::abi::World& world);

} // namespace colby::runtime::sparks
