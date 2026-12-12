#pragma once

// what an entity shines, when it shines anything.
//
// a light has no position or direction of its own: both are the entity's. a
// cone points down the entity's own -z. the sun is deliberately not here.

#include "core/abi/field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>

namespace colby::core::abi {

	/// what shape a light throws.
	enum class LightKind : std::uint32_t {
		/// nothing: the entity carries no light at all.
		None = 0,

		/// a point, throwing light in every direction.
		Point = 1,

		/// a cone, throwing light down the entity's own -z.
		Spot = 2,
	};

	inline constexpr std::array LIGHT_KIND_WORDS{std::string_view("none"), std::string_view("point"),
												 std::string_view("spot")};

	[[nodiscard]] constexpr Words light_kind_words() {
		return Words{LIGHT_KIND_WORDS.data(), LIGHT_KIND_WORDS.size()};
	}

	/// the kind at a place in the words, if there is one.
	[[nodiscard]] constexpr std::optional<LightKind> light_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return LightKind::None;
		case 1:
			return LightKind::Point;
		case 2:
			return LightKind::Spot;
		default:
			return std::nullopt;
		}
	}

	/// where this kind is in the words.
	[[nodiscard]] constexpr std::uint32_t light_kind_index(LightKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	/// whether a light of this kind throws anything.
	[[nodiscard]] constexpr bool light_kind_lit(LightKind kind) {
		return kind != LightKind::None;
	}

	/// the widest a cone may open, in radians.
	inline constexpr float MAX_CONE = 1.5514252F;

	/// the narrowest a cone's edge may be past its bright middle, in radians.
	inline constexpr float MIN_SPREAD = 0.001F;

	/// one entity's light: what shape, what color, how bright, how far.
	struct Light {
		/// what shape it throws, or LightKind::None.
		LightKind kind = LightKind::None;

		/// its color, linear rgb.
		Vec3 color = Vec3(1.0F);

		/// how bright, as a plain multiplier on the color.
		float intensity = 1.0F;

		/// how far its contribution reaches, in world units.
		float range = 10.0F;

		/// the half-angle of a cone's bright middle, in radians.
		float inner = 0.0F;

		/// the half-angle of a cone's edge, in radians.
		float outer = std::numbers::pi_v<float> / 4.0F;

		/// whether what it lights throws a shadow.
		bool shadow = true;

		/// no light at all, carrying the numbers a useful light starts with.
		static const Light NONE;

		/// a point of a color, reaching so far.
		[[nodiscard]] static constexpr Light point(Vec3 color, float intensity, float range) {
			Light held = NONE;
			held.kind = LightKind::Point;
			held.color = color;
			held.intensity = intensity;
			held.range = range;
			return held;
		}

		/// a cone of a color, reaching so far and opening so wide.
		[[nodiscard]] static constexpr Light spot(Vec3 color, float intensity, float range, float inner, float outer) {
			Light held{};
			held.kind = LightKind::Spot;
			held.color = color;
			held.intensity = intensity;
			held.range = range;
			held.inner = inner;
			held.outer = outer;
			held.shadow = true;
			return held;
		}

		/// whether this throws anything at all.
		[[nodiscard]] bool is_lit() const {
			return light_kind_lit(kind) && range > 0.0F && intensity > 0.0F &&
				   std::max({color.x, color.y, color.z}) > 0.0F;
		}

		/// the two cone angles, put in order and held inside what a cone may be.
		[[nodiscard]] std::pair<float, float> cone() const {
			const float held_inner = std::clamp(inner, 0.0F, MAX_CONE);
			const float held_outer = std::clamp(outer, held_inner + MIN_SPREAD, MAX_CONE + MIN_SPREAD);
			return {held_inner, held_outer};
		}

		[[nodiscard]] bool operator==(const Light&) const = default;
	};

	inline const Light Light::NONE{};

	/// a light's fields, for an inspector, a reader and a writer.
	inline const Field<Light> LIGHT_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Light, kind, light_kind_words(), light_kind_at, light_kind_index, "kind",
							 "what shape of light it throws, or none"),
		COLBY_ABI_FIELD(Light, color, Kind::Color(), "color", "the color it throws"),
		COLBY_ABI_FIELD(Light, intensity, Kind::Float(), "intensity", "how bright, as a multiplier on the color"),
		COLBY_ABI_FIELD(Light, range, Kind::Float(), "range", "how far its contribution reaches"),
		COLBY_ABI_FIELD(Light, inner, Kind::Float(), "inner", "the half-angle of a cone's bright middle, in radians"),
		COLBY_ABI_FIELD(Light, outer, Kind::Float(), "outer", "the half-angle of a cone's edge, in radians"),
		COLBY_ABI_FIELD(Light, shadow, Kind::Bool(), "shadow", "whether what it lights throws a shadow"),
	};

} // namespace colby::core::abi
