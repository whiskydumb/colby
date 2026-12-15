#pragma once

// the small part of the lightmap unwrap contract mesh generation already needs.
//
// the charting, cutting and packing algorithm itself is deliberately not here:
// it belongs to the bake-step port. only the gutter geometry and the pure sheet
// projection helper are fixed now, because the built-in sphere's second texture
// set is defined in terms of them.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace colby::core::unwrap {

	/// how many texels at least stand between two charts on a sheet.
	inline constexpr std::uint32_t GUTTER = 2;

	/// how many texels a world unit of chart covers.
	inline constexpr float TEXELS = 5.0F;

	namespace detail {
		inline constexpr double WIDEST = 16384.0;
	}

	/// the side of the square sheet a stretch of ground so long is laid out on.
	[[nodiscard]] inline std::uint32_t square(float length) {
		const double sized = static_cast<double>(length) * static_cast<double>(TEXELS);
		const double held = std::isnan(sized) ? 0.0 : std::clamp(sized, 0.0, detail::WIDEST);
		return static_cast<std::uint32_t>(std::ceil(held)) + GUTTER;
	}

	namespace detail {

		/// how far in from the corner of its cell a chart starts: half the gutter.
		inline constexpr std::uint32_t MARGIN = GUTTER / 2;

	} // namespace detail

	/// where a point a share of the way across a sheet's content falls on the
	/// sheet: a texel in from the edge, and the rest of the sheet but the gutter
	/// spread over the share.
	///
	/// @param share - from nought at one edge of what is laid out to one at the other
	/// @param side - how many texels the sheet has that way, gutter and all
	/// @return the coordinate as a fraction of the sheet side
	[[nodiscard]] inline float onto(float share, std::uint32_t side) {
		const double content = static_cast<double>(side >= GUTTER ? side - GUTTER : 0U);
		const double along = static_cast<double>(share) * content;
		const double across = static_cast<double>(detail::MARGIN) + along;
		const double whole = static_cast<double>(side > 0 ? side : 1U);

		return static_cast<float>(across / whole);
	}

} // namespace colby::core::unwrap
