#include "core/abi/material.hpp"

#include <doctest/doctest.h>

#include <ostream>
#include <string_view>

namespace colby::core::abi {

	TEST_CASE("wrap_words_codes_and_indices_round_trip") {
		CHECK_EQ(WRAP_WORDS.size(), 2U);
		CHECK(wrap_at(0) == Wrap::Repeat);
		CHECK(wrap_at(1) == Wrap::Clamp);
		CHECK_FALSE(wrap_at(2).has_value());
		CHECK_EQ(wrap_index(Wrap::Repeat), 0U);
		CHECK_EQ(wrap_index(Wrap::Clamp), 1U);
		CHECK_EQ(wrap_word(Wrap::Repeat), std::string_view("repeat"));
		CHECK_EQ(wrap_word(Wrap::Clamp), std::string_view("clamp"));
		CHECK_EQ(wrap_code(Wrap::Repeat), 0U);
		CHECK_EQ(wrap_code(Wrap::Clamp), 1U);
	}

	TEST_CASE("blend_modes_use_one_order_for_words_rows_and_codes") {
		CHECK_EQ(BLEND_COUNT, 3U);
		CHECK_EQ(BLEND_WORDS.size(), BLEND_COUNT);
		for (const Blend blend : {Blend::Opaque, Blend::Mask, Blend::Alpha}) {
			CHECK_EQ(blend_index(blend), blend_code(blend));
			CHECK_EQ(blend_row(blend), static_cast<std::size_t>(blend_code(blend)));
			CHECK(blend_from_code(blend_code(blend)) == std::optional<Blend>(blend));
		}
		CHECK_EQ(blend_word(Blend::Opaque), std::string_view("opaque"));
		CHECK_EQ(blend_word(Blend::Mask), std::string_view("mask"));
		CHECK_EQ(blend_word(Blend::Alpha), std::string_view("alpha"));
		CHECK_FALSE(blend_at(3).has_value());
		CHECK_FALSE(blend_from_code(UINT32_MAX).has_value());
	}

	TEST_CASE("material_constants_have_the_documented_surface_values") {
		CHECK_EQ(MASK_CUTOFF, 0.5F);
		CHECK_EQ(DEFAULT_ROUGHNESS, 0.8F);
		CHECK_EQ(MIN_ROUGHNESS, 0.045F);

		CHECK(Material::DEFAULT.base_color == Vec3(1.0F));
		CHECK_EQ(Material::DEFAULT.metallic, 0.0F);
		CHECK_EQ(Material::DEFAULT.roughness, DEFAULT_ROUGHNESS);
		CHECK(Material::DEFAULT.albedo == TextureId::NONE);
		CHECK(Material::DEFAULT.normal == TextureId::FLAT_NORMAL);
		CHECK(Material::DEFAULT.finish == TextureId::NONE);
		CHECK(Material::DEFAULT.occlusion == TextureId::NONE);
		CHECK_EQ(Material::DEFAULT.occlusion_strength, 1.0F);
		CHECK_FALSE(Material::DEFAULT.occlusion_uv2);
		CHECK(Material::DEFAULT.glow == TextureId::NONE);
		CHECK_FALSE(Material::DEFAULT.glow_uv2);
		CHECK(Material::DEFAULT.emissive == Vec3(0.0F));
		CHECK_EQ(Material::DEFAULT.emissive_strength, 1.0F);
		CHECK(Material::DEFAULT.uv_scale == Vec2(1.0F));
		CHECK(Material::DEFAULT.uv_offset == Vec2(0.0F));
		CHECK_EQ(Material::DEFAULT.uv_rotation, 0.0F);
		CHECK(Material::DEFAULT.wrap == Wrap::Repeat);
		CHECK(Material::DEFAULT.blend == Blend::Opaque);
		CHECK_EQ(Material::DEFAULT.opacity, 1.0F);
		CHECK_FALSE(Material::DEFAULT.unlit);

		CHECK(Material::WATER.base_color == Vec3(0.16F, 0.38F, 0.45F));
		CHECK_EQ(Material::WATER.roughness, 0.08F);
		CHECK(Material::WATER.blend == Blend::Alpha);
		CHECK_EQ(Material::WATER.opacity, 0.55F);
		CHECK(Material::WATER.normal == TextureId::FLAT_NORMAL);
	}

	TEST_CASE("material_builders_are_usable_in_constant_expressions") {
		constexpr Material held = Material::textured(TextureId(4))
									  .bumped(TextureId{})
									  .finished(1.0F, 0.2F)
									  .tiled(2.0F)
									  .clamped()
									  .masked()
									  .translucent(0.5F);
		static_assert(held.albedo == TextureId(4));
		static_assert(held.normal == TextureId(2));
		static_assert(held.metallic == 1.0F);
		static_assert(held.roughness == 0.2F);
		static_assert(held.uv_scale == Vec2(2.0F));
		static_assert(held.wrap == Wrap::Clamp);
		static_assert(held.blend == Blend::Alpha);
		static_assert(held.opacity == 0.5F);
	}

	TEST_CASE("material_builders_change_only_their_documented_fields") {
		const Material colored = Material::colored(Vec3(0.25F, 0.5F, 0.75F));
		CHECK(colored.base_color == Vec3(0.25F, 0.5F, 0.75F));
		CHECK(colored.normal == TextureId::FLAT_NORMAL);
		CHECK(colored.blend == Blend::Opaque);

		const Material textured = Material::textured(TextureId(9));
		CHECK(textured.albedo == TextureId(9));
		CHECK(textured.base_color == Vec3(1.0F));

		const Material bumped_none = textured.bumped(TextureId::NONE);
		CHECK(bumped_none.normal == TextureId::FLAT_NORMAL);
		const Material bumped_map = textured.bumped(TextureId(4));
		CHECK(bumped_map.normal == TextureId(4));

		const Material finished = colored.finished(1.0F, 0.2F);
		CHECK_EQ(finished.metallic, 1.0F);
		CHECK_EQ(finished.roughness, 0.2F);
		CHECK(finished.base_color == colored.base_color);

		const Material tiled = colored.tiled(4.0F);
		CHECK(tiled.uv_scale == Vec2(4.0F));
		const Material clamped = tiled.clamped();
		CHECK(clamped.wrap == Wrap::Clamp);
		CHECK(clamped.uv_scale == Vec2(4.0F));

		const Material masked = colored.masked();
		CHECK(masked.blend == Blend::Mask);
		CHECK_EQ(masked.opacity, 1.0F);
		const Material translucent = colored.translucent(0.3F);
		CHECK(translucent.blend == Blend::Alpha);
		CHECK_EQ(translucent.opacity, 0.3F);
	}

	TEST_CASE("material_field_table_covers_the_whole_record_and_round_trips") {
		CHECK_EQ(MATERIAL_FIELDS.size(), 20U);
		CHECK_EQ(std::string_view(MATERIAL_FIELDS[0].name), std::string_view("base_color"));
		CHECK_EQ(std::string_view(MATERIAL_FIELDS[19].name), std::string_view("unlit"));
		CHECK_EQ(std::string_view(MATERIAL_FIELDS[16].name), std::string_view("wrap"));
		CHECK_EQ(std::string_view(MATERIAL_FIELDS[17].name), std::string_view("blend"));

		Material material = Material::DEFAULT;
		REQUIRE(MATERIAL_FIELDS[0].set(material, Value::Color(Vec3(0.2F, 0.3F, 0.4F))));
		CHECK(material.base_color == Vec3(0.2F, 0.3F, 0.4F));
		REQUIRE(MATERIAL_FIELDS[16].set(material, Value::Word(1)));
		CHECK(material.wrap == Wrap::Clamp);
		REQUIRE(MATERIAL_FIELDS[17].set(material, Value::Word(2)));
		CHECK(material.blend == Blend::Alpha);
		CHECK_FALSE(MATERIAL_FIELDS[17].set(material, Value::Word(3)));

		const Value wrap = MATERIAL_FIELDS[16].get(material);
		const auto* word = std::get_if<detail::WordHeld>(&wrap.storage());
		REQUIRE(word != nullptr);
		CHECK_EQ(word->value, 1U);
	}

	TEST_CASE("material_registry_seeds_default_and_water_and_bumps_revisions") {
		const Materials materials;
		CHECK_EQ(materials.size(), 3U);
		CHECK_FALSE(materials.is_empty());
		CHECK(materials.find(DEFAULT_NAME) == MaterialId::DEFAULT);
		CHECK(materials.find(WATER_NAME) == MaterialId(2));
		CHECK(materials.find("missing") == MaterialId::NONE);

		REQUIRE(materials.get(MaterialId::NONE) != nullptr);
		CHECK(*materials.get(MaterialId::NONE) == Material::DEFAULT);
		REQUIRE(materials.get(MaterialId::DEFAULT) != nullptr);
		CHECK(*materials.get(MaterialId::DEFAULT) == Material::DEFAULT);
		REQUIRE(materials.get(MaterialId(2)) != nullptr);
		CHECK(*materials.get(MaterialId(2)) == Material::WATER);
		CHECK_EQ(materials.name(MaterialId::DEFAULT), std::string_view("default"));
		CHECK_EQ(materials.name(MaterialId::NONE), std::string_view(""));
		CHECK_EQ(materials.name(MaterialId(99)), std::string_view(""));

		Materials changed;
		const MaterialEntry* before = changed.entry(MaterialId::DEFAULT);
		REQUIRE(before != nullptr);
		const std::uint32_t revision = before->revision();
		Material* edit = changed.get_mut(MaterialId::DEFAULT);
		REQUIRE(edit != nullptr);
		edit->roughness = 0.4F;
		const MaterialEntry* after = changed.entry(MaterialId::DEFAULT);
		REQUIRE(after != nullptr);
		CHECK_EQ(after->revision(), revision + 1U);
		CHECK_EQ(changed.get(MaterialId::DEFAULT)->roughness, 0.4F);

		const MaterialId brick = changed.insert("brick", Material::colored(Vec3(0.5F, 0.2F, 0.1F)));
		CHECK(brick.is_some());
		CHECK(changed.find("brick") == brick);

		const Id identity = Id::from_bits(24680);
		CHECK(changed.adopt("brick", identity) == brick);
		CHECK(changed.adopt("stone", identity) == brick);
		CHECK(changed.find_by_id(identity) == brick);
		CHECK(changed.find("stone") == brick);
		CHECK(changed.adopt("never_loaded", Id::from_bits(42)) == MaterialId::NONE);
	}

} // namespace colby::core::abi
