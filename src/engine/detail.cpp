#include "engine/detail.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace colby::engine::detail_lod {

	Eye Eye::create(const core::Vec3& eye, const core::Mat4& projection, std::uint32_t height, float threshold) {
		const auto clamped = static_cast<float>(std::min(height, 65535U));
		return Eye{
			.eye = eye,
			.pixels = projection[1][1] * clamped * 0.5F,
			.threshold = threshold,
		};
	}

	std::size_t Eye::level(const PlacedBox& placed, float size, std::span<const float> errors) const {
		if (std::isnan(threshold) || threshold <= 0.0F || errors.empty()) {
			return 0;
		}
		const float away = threshold * distance(placed, eye);
		std::size_t count = 0;
		for (const float error : errors) {
			if (!(error * size * pixels <= away)) {
				break;
			}
			++count;
		}
		return count;
	}

	bool Eye::under(const PlacedBox& placed, float size) const {
		const float squared = core::detail::glam_length_squared(placed.edges[0]) +
							  core::detail::glam_length_squared(placed.edges[1]) +
							  core::detail::glam_length_squared(placed.edges[2]);
		const float across = std::sqrt(squared) * 2.0F;
		const float wide = across * pixels;
		const float middle = core::detail::glam_distance(placed.center, eye);
		if (wide >= size * middle) {
			return false;
		}
		if (wide < size * (middle - (across * 0.5F))) {
			return true;
		}
		return wide < size * distance(placed, eye);
	}

	float distance(const PlacedBox& placed, const core::Vec3& from) {
		const core::Vec3 off = from - placed.center;
		core::Vec3 nearest = placed.center;
		for (const core::Vec3& edge : placed.edges) {
			const float length = core::detail::glam_length_squared(edge);
			if (length > FLT_MIN) {
				const float share = core::detail::rust_clamp(core::detail::glam_dot(off, edge) / length, -1.0F, 1.0F);
				nearest += edge * share;
			}
		}
		return core::detail::glam_distance(from, nearest);
	}

} // namespace colby::engine::detail_lod
