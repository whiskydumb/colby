#pragma once

// device-free decal arithmetic: the frame record, the atlas skyline packing
// and the exact CPU image the gpu atlas is uploaded from.

#include "core/abi/decal.hpp"
#include "core/abi/entity.hpp"
#include "core/abi/material.hpp"
#include "core/abi/texture.hpp"
#include "core/math.hpp"
#include "engine/api.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace colby::engine::decal {

	inline constexpr std::uint32_t MAX_DECALS = 32;
	inline constexpr float DEFAULT_DECALS = 32.0F;
	inline constexpr std::uint32_t LEVELS = 5;
	inline constexpr std::uint32_t CELL = 1U << LEVELS;
	inline constexpr std::uint32_t MAX_SIDE = 8192;
	inline constexpr std::uint32_t MAX_PICTURE = 1024;
	inline constexpr std::uint32_t MIN_PICTURE = 64;
	inline constexpr float FLAT = 1.0e-6F;
	inline constexpr std::array<float, 4> NO_PICTURE{0.0F, 0.0F, 0.0F, 0.0F};

	using Key = std::pair<std::uint32_t, std::uint32_t>;

	/// one decal a frame carries, read off the simplified harness world once.
	struct Chosen {
		std::size_t entity = 0;
		core::abi::Decal decal = core::abi::Decal::NONE;
		core::abi::Transform at = core::abi::Transform::IDENTITY;
		core::abi::Material material = core::abi::Material::DEFAULT;
		core::Vec3 tint{0.0F};
		float distance = 0.0F;

		[[nodiscard]] std::array<std::optional<core::abi::TextureId>, 2> pictures() const;
	};

	/// one decal, as the shader reads it: seven vectors, 112 bytes.
	struct COLBY_ENGINE_API Paint {
		std::array<std::array<float, 4>, 3> rows{};
		std::array<float, 4> color{};
		std::array<float, 4> normal{};
		std::array<float, 4> tint{};
		std::array<float, 4> surface{};

		static const Paint NOTHING;

		[[nodiscard]] static std::optional<Paint> of(const Chosen& chosen, const std::array<float, 4>& color,
													 const std::array<float, 4>& normal);
	};
	static_assert(sizeof(Paint) == 112);

	/// where every picture landed before anything is written.
	struct Packed {
		std::pair<std::uint32_t, std::uint32_t> size{};
		std::vector<std::array<std::uint32_t, 4>> spots;
	};

	/// a complete atlas image, tight rgba8 rows, one entry per mip level.
	struct AtlasImage {
		std::pair<std::uint32_t, std::uint32_t> size{};
		std::vector<Key> keys;
		std::vector<std::array<std::uint32_t, 4>> spots;
		std::vector<std::uint32_t> firsts;
		std::vector<std::vector<std::uint8_t>> levels;
	};

	[[nodiscard]] COLBY_ENGINE_API std::uint32_t room(float asked);
	[[nodiscard]] COLBY_ENGINE_API std::optional<float> reach(const core::abi::Transform& at);
	[[nodiscard]] COLBY_ENGINE_API std::optional<Key> key(const core::abi::Textures& textures,
														  core::abi::TextureId picture);
	[[nodiscard]] COLBY_ENGINE_API std::array<std::optional<core::abi::TextureId>, 2>
	thrown(const core::abi::Material& material);
	[[nodiscard]] constexpr std::uint32_t units(std::uint32_t texels) {
		const std::uint32_t padded = texels > UINT32_MAX - CELL ? UINT32_MAX : texels + CELL;
		return (padded / CELL) + (padded % CELL != 0U ? 1U : 0U);
	}
	[[nodiscard]] COLBY_ENGINE_API std::pair<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>>
	shrunk(const core::abi::TextureData& data, std::uint32_t cap);
	[[nodiscard]] COLBY_ENGINE_API std::optional<Packed>
	pack(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes);
	[[nodiscard]] COLBY_ENGINE_API std::array<float, 4> inset(const std::array<std::uint32_t, 4>& spot,
															  const std::pair<std::uint32_t, std::uint32_t>& size);

	/// lays out and writes the atlas on the cpu, in the same order rust's
	/// queue writes land in. missing registry entries occupy a texel but write nothing.
	[[nodiscard]] COLBY_ENGINE_API std::optional<AtlasImage> laid_out(const core::abi::Textures& textures,
																	  const std::vector<Key>& wanted);

} // namespace colby::engine::decal
