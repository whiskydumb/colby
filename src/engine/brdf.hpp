#pragma once

// the split-sum table of the renderer's own specular lobe, baked once in
// double precision exactly as rust/engine/brdf.rs bakes it: sixty-four texels
// of `n.v` across and roughness down, endpoints included, each texel the two
// half-precision numbers `f0 * scale + bias` is made of. the mesh pass reads
// it for the ambient share of every material, so the bits have to be the same
// bits, and the arithmetic below keeps the original's ordering and fused
// multiply-adds to make sure they are.

#include "engine/api.hpp"

#include <cstdint>
#include <vector>

namespace colby::engine {

	/// how many texels the table is on a side. matched by `SPLIT_SIDE` in
	/// scene.slang, and the two have to agree.
	inline constexpr std::uint32_t BRDF_SIDE = 64;

	/// how many samples one texel of the table is integrated from.
	inline constexpr std::uint32_t BRDF_SAMPLES = 128;

	/// the baked table: `SIDE` squared texels of two little-endian half
	/// floats each, row by row, roughness down and `n.v` across.
	[[nodiscard]] COLBY_ENGINE_API const std::vector<std::uint8_t>& brdf_table();

} // namespace colby::engine
