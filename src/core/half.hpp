#pragma once

// one value as the sixteen bits a half-precision format stores.
//
// two things write half-precision texels - the asset compiler filtering an
// environment offline, and the renderer baking the split-sum table of its own
// lobe at startup - and they are in crates that do not know about each other.
// clang-cl has no std::float16_t with the msvc stl here. it accepts _Float16
// syntactically, but emits float conversions through a compiler-rt helper the
// msvc link does not provide, so the bits are assembled by hand exactly as in
// the rust original.

#include "core/api.hpp"

#include <cstdint>

namespace colby::core {

	/// one value as the sixteen bits the format stores.
	///
	/// finite values are narrowed with round-to-nearest, ties to even. a value
	/// past what the format reaches, an infinity, or something that is not a
	/// number comes back as the largest finite value of its sign: a texel the
	/// gpu reads as not-a-number spreads over the picture.
	///
	/// @param value - the number to narrow
	/// @return its sixteen bits
	[[nodiscard]] COLBY_CORE_API std::uint16_t half(float value);

} // namespace colby::core
