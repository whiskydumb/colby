#pragma once

// materials: what a surface is made of, and the host's registry of them.
//
// a material names a texture by handle rather than owning one, so reloading an
// image reaches every material using it without any of them being told.

#include "core/abi/field.hpp"
#include "core/abi/handles.hpp"
#include "core/abi/registry.hpp"
#include "core/api.hpp"
#include "core/math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace colby::core::abi {

	/// the name the always-present default material is registered under.
	inline constexpr std::string_view DEFAULT_NAME{"default"};

	/// the name the always-present water material is registered under.
	inline constexpr std::string_view WATER_NAME{"water"};

	/// what a sampler does past the edge of a texture.
	enum class Wrap : std::uint32_t {
		/// the texture tiles, which is what a floor wants.
		Repeat = 0,

		/// the last row and column go on forever, which is what a decal or an atlas wants.
		Clamp = 1,
	};

	/// the word each one is written as, in declaration order.
	inline constexpr std::array<std::string_view, 2> WRAP_WORDS{"repeat", "clamp"};

	/// the one at a place in WRAP_WORDS, if there is one.
	[[nodiscard]] constexpr std::optional<Wrap> wrap_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return Wrap::Repeat;
		case 1:
			return Wrap::Clamp;
		default:
			return std::nullopt;
		}
	}

	/// where this one is in WRAP_WORDS.
	[[nodiscard]] constexpr std::uint32_t wrap_index(Wrap wrap) {
		return static_cast<std::uint32_t>(wrap);
	}

	/// the word this one is written as.
	[[nodiscard]] constexpr std::string_view wrap_word(Wrap wrap) {
		return WRAP_WORDS[static_cast<std::size_t>(wrap_index(wrap))];
	}

	/// the number the renderer indexes its sampler table with.
	[[nodiscard]] constexpr std::uint32_t wrap_code(Wrap wrap) {
		return static_cast<std::uint32_t>(wrap);
	}

	/// how a surface's alpha is read.
	enum class Blend : std::uint32_t {
		/// the alpha is not read at all and the surface is solid.
		Opaque = 0,

		/// a texel whose alpha is below half is not drawn; every other texel is solid.
		Mask = 1,

		/// the alpha says how much of what is behind the surface still shows through.
		Alpha = 2,
	};

	/// how many pipeline rows there are.
	inline constexpr std::size_t BLEND_COUNT = 3;

	/// the word each mode is written as, in declaration order.
	inline constexpr std::array<std::string_view, 3> BLEND_WORDS{"opaque", "mask", "alpha"};

	/// the mode at a place in BLEND_WORDS, if there is one.
	[[nodiscard]] constexpr std::optional<Blend> blend_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return Blend::Opaque;
		case 1:
			return Blend::Mask;
		case 2:
			return Blend::Alpha;
		default:
			return std::nullopt;
		}
	}

	/// where this mode is in BLEND_WORDS: deliberately the same number as its code.
	[[nodiscard]] constexpr std::uint32_t blend_index(Blend blend) {
		return static_cast<std::uint32_t>(blend);
	}

	/// the word this mode is written as.
	[[nodiscard]] constexpr std::string_view blend_word(Blend blend) {
		return BLEND_WORDS[static_cast<std::size_t>(blend_index(blend))];
	}

	/// the row of the renderer's pipeline table this mode is built into.
	[[nodiscard]] constexpr std::size_t blend_row(Blend blend) {
		switch (blend) {
		case Blend::Opaque:
			return 0;
		case Blend::Mask:
			return 1;
		case Blend::Alpha:
			return 2;
		}
		return 0;
	}

	/// the number a file writes this mode down as.
	[[nodiscard]] constexpr std::uint32_t blend_code(Blend blend) {
		return static_cast<std::uint32_t>(blend);
	}

	/// the mode a file wrote down, or nothing if this build does not know it.
	[[nodiscard]] constexpr std::optional<Blend> blend_from_code(std::uint32_t code) {
		return blend_at(code);
	}

	/// how much alpha a texel needs before Blend::Mask draws it at all.
	inline constexpr float MASK_CUTOFF = 0.5F;

	/// how rough an unspecified surface is.
	inline constexpr float DEFAULT_ROUGHNESS = 0.8F;

	/// the smoothest a surface is drawn, whatever its roughness says.
	inline constexpr float MIN_ROUGHNESS = 0.045F;

	namespace detail {

		/// the flat-normal registry slot as constexpr data. the public handle constant
		/// cannot be constexpr in c++ because it is a static member of its own type.
		[[nodiscard]] constexpr TextureId flat_normal_texture() {
			return TextureId(2);
		}

	} // namespace detail

	/// what a surface is made of: plain data with public fields.
	struct Material {
		/// linear rgb, multiplied with the albedo texture and with the entity's own color.
		Vec3 base_color{1.0F};

		/// nought for a dielectric, one for a metal.
		float metallic = 0.0F;

		/// nought is as smooth as a surface is drawn, one is chalk.
		float roughness = DEFAULT_ROUGHNESS;

		/// the color picture, or none for a flat color.
		TextureId albedo{};

		/// the normal map, or none for a flat surface.
		TextureId normal = detail::flat_normal_texture();

		/// how metal in blue and how rough in green, or none for the two numbers alone.
		TextureId finish{};

		/// how much light from everywhere reaches each point, in red, or none.
		TextureId occlusion{};

		/// how much of the occlusion picture is applied, nought to one.
		float occlusion_strength = 1.0F;

		/// whether the occlusion is read from the second set of coordinates.
		bool occlusion_uv2 = false;

		/// where the surface gives off light, or none for everywhere.
		TextureId glow{};

		/// whether the glow is read from the second set of coordinates.
		bool glow_uv2 = false;

		/// the light the surface gives off, linear rgb, before emissive_strength.
		Vec3 emissive{0.0F};

		/// how bright emissive is, as a plain multiplier.
		float emissive_strength = 1.0F;

		/// how many times the textures repeat across the mesh's own nought to one.
		Vec2 uv_scale{1.0F};

		/// where the pictures on the first set of coordinates start.
		Vec2 uv_offset{0.0F};

		/// how far the pictures are turned, in radians, between the scale and the offset.
		float uv_rotation = 0.0F;

		/// what happens past the edge of every one of its pictures.
		Wrap wrap = Wrap::Repeat;

		/// how the albedo's alpha is read.
		Blend blend = Blend::Opaque;

		/// how much of this surface there is, from nothing to all of it.
		float opacity = 1.0F;

		/// whether the surface is drawn as its own color alone.
		bool unlit = false;

		/// a plain white dielectric.
		static const Material DEFAULT;

		/// what a fluid is drawn as: blue-green, smooth, and half see-through.
		static const Material WATER;

		/// a material in a color, with nothing else set.
		[[nodiscard]] static constexpr Material colored(const Vec3& base_color) {
			Material held{};
			held.base_color = base_color;
			return held;
		}

		/// a material sampling a texture, tinted white.
		[[nodiscard]] static constexpr Material textured(TextureId albedo) {
			Material held{};
			held.albedo = albedo;
			return held;
		}

		/// the same material, with a normal map over it.
		[[nodiscard]] constexpr Material bumped(TextureId normal) const {
			Material held = *this;
			held.normal = normal.is_some() ? normal : detail::flat_normal_texture();
			return held;
		}

		/// the same material, with its metallic and roughness set.
		[[nodiscard]] constexpr Material finished(float metallic, float roughness) const {
			Material held = *this;
			held.metallic = metallic;
			held.roughness = roughness;
			return held;
		}

		/// the same material, with its texture repeated.
		[[nodiscard]] constexpr Material tiled(float times) const {
			Material held = *this;
			held.uv_scale = Vec2(times);
			return held;
		}

		/// the same material, with its textures held at their edges.
		[[nodiscard]] constexpr Material clamped() const {
			Material held = *this;
			held.wrap = Wrap::Clamp;
			return held;
		}

		/// the same material, with the holes in its picture left as holes.
		[[nodiscard]] constexpr Material masked() const {
			Material held = *this;
			held.blend = Blend::Mask;
			return held;
		}

		/// the same material, with what is behind it showing through.
		[[nodiscard]] constexpr Material translucent(float opacity) const {
			Material held = *this;
			held.blend = Blend::Alpha;
			held.opacity = opacity;
			return held;
		}

		[[nodiscard]] bool operator==(const Material&) const = default;
	};

	inline const Material Material::DEFAULT{};

	inline const Material Material::WATER = [] {
		Material held = Material::DEFAULT;
		held.base_color = Vec3(0.16F, 0.38F, 0.45F);
		held.roughness = 0.08F;
		held.blend = Blend::Alpha;
		held.opacity = 0.55F;
		return held;
	}();

	/// the whole record, for an inspector, a reader and a writer.
	inline const std::array<Field<Material>, 20> MATERIAL_FIELDS{{
		COLBY_ABI_FIELD(Material, base_color, Kind::Color(), "base_color", "the surface's own color, linear RGB"),
		COLBY_ABI_FIELD(Material, metallic, Kind::Float(), "metallic", "nought for a dielectric, one for a metal"),
		COLBY_ABI_FIELD(Material, roughness, Kind::Float(), "roughness",
						"nought is as smooth as a surface is drawn, one is chalk"),
		COLBY_ABI_FIELD(Material, albedo, Kind::Texture(), "albedo", "the color picture, or none for a flat color"),
		COLBY_ABI_FIELD(Material, normal, Kind::Texture(), "normal", "the normal map, or none for a flat surface"),
		COLBY_ABI_FIELD(Material, finish, Kind::Texture(), "finish",
						"how metal in blue and how rough in green, or none for the two numbers alone"),
		COLBY_ABI_FIELD(Material, occlusion, Kind::Texture(), "occlusion",
						"how much light from everywhere reaches each point, in red, or none"),
		COLBY_ABI_FIELD(Material, occlusion_strength, Kind::Float(), "occlusion_strength",
						"how much of the occlusion picture is applied, nought to one"),
		COLBY_ABI_FIELD(Material, occlusion_uv2, Kind::Bool(), "occlusion_uv2",
						"whether the occlusion is read from the second set of coordinates"),
		COLBY_ABI_FIELD(Material, glow, Kind::Texture(), "glow",
						"where the surface gives off light, or none for everywhere"),
		COLBY_ABI_FIELD(Material, glow_uv2, Kind::Bool(), "glow_uv2",
						"whether the glow is read from the second set of coordinates"),
		COLBY_ABI_FIELD(Material, emissive, Kind::Color(), "emissive", "the light the surface gives off, linear RGB"),
		COLBY_ABI_FIELD(Material, emissive_strength, Kind::Float(), "emissive_strength",
						"how bright the light it gives off is, as a multiplier"),
		COLBY_ABI_FIELD(Material, uv_scale, Kind::Vec2(), "uv_scale",
						"how many times the textures repeat across the mesh's own nought to one"),
		COLBY_ABI_FIELD(Material, uv_offset, Kind::Vec2(), "uv_offset",
						"where the pictures on the first set of coordinates start"),
		COLBY_ABI_FIELD(Material, uv_rotation, Kind::Float(), "uv_rotation",
						"how far the pictures on the first set of coordinates are turned, in radians"),
		COLBY_ABI_WORD_FIELD(Material, wrap, WRAP_WORDS, wrap_at, wrap_index, "wrap",
							 "what happens past the edge of every picture"),
		COLBY_ABI_WORD_FIELD(Material, blend, BLEND_WORDS, blend_at, blend_index, "blend",
							 "how the albedo's alpha is read"),
		COLBY_ABI_FIELD(Material, opacity, Kind::Float(), "opacity",
						"how much of the surface there is; alpha mode only"),
		COLBY_ABI_FIELD(Material, unlit, Kind::Bool(), "unlit", "drawn as its own color alone, with no light on it"),
	}};

	/// one entry of the material registry.
	using MaterialEntry = Entry<Material>;

	/// every material the renderer knows, addressed by MaterialId.
	class Materials {
	public:
		using const_iterator = Registry<Material>::const_iterator;

		/// a registry holding the null material and the default one.
		COLBY_CORE_API Materials();

		/// looks a material up by name.
		[[nodiscard]] COLBY_CORE_API MaterialId find(std::string_view name) const;

		/// registers a material under a name, replacing whatever was there.
		COLBY_CORE_API MaterialId insert(std::string_view name, Material material);

		/// one material, by handle.
		[[nodiscard]] COLBY_CORE_API const Material* get(MaterialId id) const;

		/// one material, by handle, to change.
		[[nodiscard]] COLBY_CORE_API Material* get_mut(MaterialId id);

		/// one entry, by handle, with its revision.
		[[nodiscard]] COLBY_CORE_API const MaterialEntry* entry(MaterialId id) const;

		/// what one is called, or the empty string for a handle nothing answers to.
		[[nodiscard]] COLBY_CORE_API std::string_view name(MaterialId id) const;

		/// which of these an identity belongs to, or nothing.
		[[nodiscard]] COLBY_CORE_API MaterialId find_by_id(Id id) const;

		/// files a name against an identity, moving an entry that already has it.
		COLBY_CORE_API MaterialId adopt(std::string_view name, Id id);

		/// how many materials there are, counting the null one.
		[[nodiscard]] std::size_t size() const {
			return entries_.size();
		}

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return entries_.is_empty();
		}

		/// every material, in slot order.
		[[nodiscard]] const_iterator begin() const {
			return entries_.begin();
		}

		/// the end of the materials.
		[[nodiscard]] const_iterator end() const {
			return entries_.end();
		}

	private:
		Registry<Material> entries_;
	};

} // namespace colby::core::abi
