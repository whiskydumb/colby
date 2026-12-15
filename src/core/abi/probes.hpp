#pragma once

// what a bake kept of the light arriving at points of the air: one regular
// grid of six-sided probes and the flat picture layout it compiles to.

#include "core/abi/handles.hpp"
#include "core/math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace colby::core::abi {

	/// how many faces a probe keeps, in cube-face order `+x -x +y -y +z -z`.
	inline constexpr std::size_t PROBE_FACES = 6;

	/// where a world's probes stand: a box cut into cells of one size, with one
	/// probe at the middle of each cell.
	struct ProbeGrid {
		Vec3 from{0.0F};
		float step = 0.0F;
		std::array<std::uint32_t, 3> counts{0, 0, 0};

		[[nodiscard]] static constexpr ProbeGrid none() {
			return {};
		}

		/// whether it holds a probe at all, with a step that means something.
		[[nodiscard]] bool is_some() const {
			return std::isfinite(step) && step > 0.0F && counts[0] > 0 && counts[1] > 0 && counts[2] > 0;
		}

		/// the box's corner with the most of every axis.
		[[nodiscard]] Vec3 to() const {
			return from +
				   Vec3(static_cast<float>(counts[0]), static_cast<float>(counts[1]), static_cast<float>(counts[2])) *
					   step;
		}

		/// how many texels across and down the flat probe picture is, or nothing on overflow.
		[[nodiscard]] std::optional<std::array<std::uint32_t, 2>> picture() const {
			const std::uint64_t width = static_cast<std::uint64_t>(counts[0]) * 6U;
			const std::uint64_t height = static_cast<std::uint64_t>(counts[1]) * counts[2];
			if (width > UINT32_MAX || height > UINT32_MAX) {
				return std::nullopt;
			}
			return std::array<std::uint32_t, 2>{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
		}

		/// which texel keeps one face of one probe: faces side by side, z rows inside y layers.
		[[nodiscard]] std::array<std::uint32_t, 2> texel(std::array<std::uint32_t, 3> at, std::uint32_t face) const {
			const auto saturating_add = [](std::uint32_t one, std::uint32_t two) {
				return UINT32_MAX - one < two ? UINT32_MAX : one + two;
			};
			const auto saturating_multiply = [](std::uint32_t one, std::uint32_t two) {
				return one != 0 && two > UINT32_MAX / one ? UINT32_MAX : one * two;
			};
			return {saturating_add(saturating_multiply(face, counts[0]), at[0]),
					saturating_add(saturating_multiply(at[1], counts[2]), at[2])};
		}

		[[nodiscard]] bool operator==(const ProbeGrid&) const = default;
	};

	/// a world's probes: the picture their light is kept in, and where they stand.
	struct Probes {
		TextureId picture = TextureId::NONE;
		ProbeGrid grid{};

		[[nodiscard]] static Probes none() {
			return {};
		}

		/// whether there are probes to read: a picture named and a real grid.
		[[nodiscard]] bool is_some() const {
			return picture.is_some() && grid.is_some();
		}

		[[nodiscard]] bool operator==(const Probes&) const = default;
	};

} // namespace colby::core::abi
