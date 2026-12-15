#pragma once

// which of a mesh's levels a frame draws for one thing: rust engine/detail.rs's
// device-free arithmetic, transcribed without a graphics api in it.

#include "core/math.hpp"
#include "engine/api.hpp"

#include <cstdint>
#include <span>

namespace colby::engine::detail_lod {

	/// an oriented box in the world: middle, three half-edges and its bounding ball slack.
	struct PlacedBox {
		core::Vec3 center{0.0F};
		core::Vec3 edges[3]{core::Vec3(0.0F), core::Vec3(0.0F), core::Vec3(0.0F)};
		float round = 0.0F;
	};

	/// what one frame asks every thing's level against.
	struct COLBY_ENGINE_API Eye {
		core::Vec3 eye{0.0F};
		/// pixels one unit covers one unit away.
		float pixels = 0.0F;
		/// pixels a level may be off; nought or less draws every mesh whole.
		float threshold = 1.0F;

		/// rust detail::Eye::new: the projection's y scale times half the clamped height.
		[[nodiscard]] static Eye create(const core::Vec3& eye, const core::Mat4& projection, std::uint32_t height,
										float threshold);

		/// how many of the levels fit, finest first; nought is the mesh itself.
		[[nodiscard]] std::size_t level(const PlacedBox& placed, float size, std::span<const float> errors) const;

		/// whether the bounding ball is under `size` pixels across, measured from the box's nearest point.
		[[nodiscard]] bool under(const PlacedBox& placed, float size) const;
	};

	/// how far the nearest point of an oriented box is from a point.
	[[nodiscard]] COLBY_ENGINE_API float distance(const PlacedBox& placed, const core::Vec3& from);

	/// rust scene's `u8::try_from(level).unwrap_or(u8::MAX)`.
	[[nodiscard]] constexpr std::uint8_t level_byte(std::size_t level) {
		return level > 255U ? 255U : static_cast<std::uint8_t>(level);
	}

} // namespace colby::engine::detail_lod
