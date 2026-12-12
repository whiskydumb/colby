#include "core/abi/texture.hpp"

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>

namespace colby::core::abi {

	TEST_CASE("texel_layouts_have_the_format_bytes_flags_and_codes") {
		CHECK_EQ(texel_bytes(Texel::Rgba8Srgb), 4U);
		CHECK_EQ(texel_bytes(Texel::Rgba8Unorm), 4U);
		CHECK_EQ(texel_bytes(Texel::Rgba16Float), 8U);
		CHECK(texel_is_color(Texel::Rgba8Srgb));
		CHECK_FALSE(texel_is_color(Texel::Rgba8Unorm));
		CHECK_FALSE(texel_is_color(Texel::Rgba16Float));

		for (const Texel texel : {Texel::Rgba8Srgb, Texel::Rgba8Unorm, Texel::Rgba16Float}) {
			CHECK(texel_from_code(texel_code(texel)) == std::optional<Texel>(texel));
		}
		CHECK_FALSE(texel_from_code(3).has_value());
		CHECK_FALSE(texel_from_code(UINT32_MAX).has_value());
	}

	TEST_CASE("texture_mip_math_matches_the_full_chain_contract") {
		CHECK_EQ(TextureData::full_chain(1, 1), 1U);
		CHECK_EQ(TextureData::full_chain(2, 1), 2U);
		CHECK_EQ(TextureData::full_chain(256, 256), 9U);
		CHECK_EQ(TextureData::full_chain(8, 2), 4U);

		TextureData held;
		held.width = 8;
		held.height = 2;
		CHECK(held.level_size(0) == std::pair<std::uint32_t, std::uint32_t>{8U, 2U});
		CHECK(held.level_size(1) == std::pair<std::uint32_t, std::uint32_t>{4U, 1U});
		CHECK(held.level_size(2) == std::pair<std::uint32_t, std::uint32_t>{2U, 1U});
		CHECK(held.level_size(3) == std::pair<std::uint32_t, std::uint32_t>{1U, 1U});
		CHECK_EQ(held.level_bytes(0), 64U);
		CHECK_EQ(held.level_bytes(1), 16U);
		CHECK_EQ(held.level_bytes(3), 4U);

		held.faces = CUBE_FACES;
		CHECK(held.is_cube());
		CHECK_EQ(held.level_bytes(0), 64U * CUBE_FACES);
		held.texel = Texel::Rgba16Float;
		CHECK_EQ(held.level_bytes(0), 128U * CUBE_FACES);
	}

	TEST_CASE("texture_consistency_checks_dimensions_faces_and_every_level") {
		TextureData held;
		held.width = 2;
		held.height = 2;
		held.levels = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9}, {10, 11, 12, 13}};
		CHECK_FALSE(held.is_consistent());

		held.levels = {std::vector<std::uint8_t>(16)};
		CHECK(held.is_consistent());
		CHECK_EQ(held.bytes(), 16U);
		held.levels = {std::vector<std::uint8_t>(16), std::vector<std::uint8_t>(4)};
		CHECK(held.is_consistent());
		CHECK_EQ(held.bytes(), 20U);
		held.levels.clear();
		CHECK_FALSE(held.is_consistent());
		held.levels = {std::vector<std::uint8_t>(16), std::vector<std::uint8_t>(4)};

		held.width = 0;
		CHECK_FALSE(held.is_consistent());
		held.width = 2;
		held.faces = 3;
		CHECK_FALSE(held.is_consistent());
		held.faces = CUBE_FACES;
		held.height = 4;
		CHECK_FALSE(held.is_consistent());
		held.height = 2;
		held.levels = {std::vector<std::uint8_t>(96), std::vector<std::uint8_t>(24)};
		CHECK(held.is_consistent());
	}

	TEST_CASE("the_builtin_textures_are_exactly_their_specified_texels") {
		const TextureData white = TextureData::white();
		CHECK_EQ(white.width, 1U);
		CHECK_EQ(white.height, 1U);
		CHECK_EQ(white.faces, 1U);
		CHECK(white.texel == Texel::Rgba8Srgb);
		REQUIRE_EQ(white.levels.size(), 1U);
		CHECK(white.levels[0] == std::vector<std::uint8_t>{0xFFU, 0xFFU, 0xFFU, 0xFFU});
		CHECK(white.is_consistent());

		const TextureData normal = TextureData::flat_normal();
		CHECK(normal.texel == Texel::Rgba8Unorm);
		REQUIRE_EQ(normal.levels.size(), 1U);
		REQUIRE_EQ(normal.levels[0].size(), 4U);
		CHECK_EQ(normal.levels[0][0], 0x80U);
		CHECK_EQ(normal.levels[0][1], 0x80U);
		CHECK_EQ(normal.levels[0][2], 0xFFU);
		CHECK_EQ(normal.levels[0][3], 0xFFU);
		CHECK(normal.is_consistent());

		const TextureData environment = TextureData::white_cube();
		CHECK_EQ(environment.width, 1U);
		CHECK_EQ(environment.height, 1U);
		CHECK_EQ(environment.faces, CUBE_FACES);
		CHECK(environment.texel == Texel::Rgba16Float);
		REQUIRE_EQ(environment.levels.size(), 1U);
		REQUIRE_EQ(environment.levels[0].size(), 48U);
		for (std::size_t index = 0; index < environment.levels[0].size(); index += 2) {
			CHECK_EQ(environment.levels[0][index], 0x00U);
			CHECK_EQ(environment.levels[0][index + 1], 0x3CU);
		}
		CHECK(environment.is_consistent());
	}

	TEST_CASE("texture_registry_seeds_white_and_flat_normal") {
		const Textures textures;
		CHECK_EQ(textures.size(), 3U);
		CHECK_FALSE(textures.is_empty());
		CHECK(textures.find(WHITE_NAME) == TextureId::DEFAULT);
		CHECK(textures.find(FLAT_NORMAL_NAME) == TextureId::FLAT_NORMAL);
		CHECK(textures.find("missing") == TextureId::NONE);

		REQUIRE(textures.get(TextureId::NONE) != nullptr);
		CHECK(textures.get(TextureId::NONE)->value() == TextureData::white());
		REQUIRE(textures.get(TextureId::FLAT_NORMAL) != nullptr);
		CHECK(textures.get(TextureId::FLAT_NORMAL)->value() == TextureData::flat_normal());

		Textures changed;
		TextureData brick;
		brick.width = 2;
		brick.height = 2;
		brick.levels = {std::vector<std::uint8_t>(16), std::vector<std::uint8_t>(4)};
		const TextureId first = changed.insert("brick", brick);
		const TextureId second = changed.insert("brick", brick);
		CHECK(first == second);
		CHECK_EQ(changed.size(), 4U);

		const Id identity = Id::from_bits(987654);
		CHECK(changed.adopt("brick", identity) == first);
		CHECK(changed.adopt("stone", identity) == first);
		CHECK(changed.find_by_id(identity) == first);
		CHECK(changed.find("stone") == first);
		CHECK(changed.adopt("never_loaded", Id::from_bits(42)) == TextureId::NONE);
	}

} // namespace colby::core::abi
