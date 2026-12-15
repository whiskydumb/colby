#pragma once

// where each still thing's light goes on one picture: the bake atlas's pure
// placement half. ray tracing and texel writing are deliberately not here.

#include "core/abi/mesh.hpp"
#include "core/error.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace colby::bake {

	/// the widest and tallest a lightmap is, in texels.
	inline constexpr std::uint32_t MAX_SIDE = 8192;

	/// where one thing's light is on the picture, in whole texels.
	struct Rect {
		std::uint32_t left = 0;
		std::uint32_t top = 0;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		[[nodiscard]] bool operator==(const Rect&) const = default;
	};

	/// why a still thing has no place on the picture.
	enum class Placeless : std::uint8_t {
		Unlit,
		NoSheet,
		Oversized,
	};

	/// one corner of one triangle, as placement arithmetic needs it.
	struct AtlasCorner {
		core::Vec3 position;
		core::Vec2 uv2;
	};

	/// one still thing, as the triangles it became.
	struct AtlasPiece {
		bool unlit = false;
		std::array<std::uint32_t, 2> sheet{0, 0};
		std::uint32_t first = 0;
		std::uint32_t count = 0;
	};

	/// what atlas placement sees: copied triangles in world space.
	struct AtlasScene {
		std::vector<AtlasCorner> corners;
		std::vector<std::array<std::uint32_t, 3>> triangles;
		std::vector<AtlasPiece> pieces;
	};

	/// where each cell goes on the sheet, and how big the sheet is.
	[[nodiscard]] std::pair<std::vector<std::array<std::uint32_t, 2>>, std::array<std::uint32_t, 2>>
	packed(const std::vector<std::array<std::uint32_t, 2>>& cells);

	/// a place on one picture for every piece that has one.
	struct Atlas {
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::vector<std::optional<Rect>> places;
		std::vector<std::pair<std::uint32_t, Placeless>> placeless;

		/// places every still thing that can have one, or reports why the picture cannot hold them.
		[[nodiscard]] static core::Result<Atlas> of(const AtlasScene& scene, float texels);
		[[nodiscard]] std::optional<Rect> place(std::uint32_t piece) const;
	};

} // namespace colby::bake
