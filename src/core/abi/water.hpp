#pragma once

// what a body is filled with, when it is filled with anything.
//
// one record with a kind, exactly as Light is one record with a kind. water
// is a body rather than a record beside it: the body already owns the shape,
// the transform, the file spelling and the overlap machinery.

#include "core/abi/field.hpp"
#include "core/math.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace colby::core::abi {

	/// how dense a fluid is unless it says otherwise, in mass per cubic unit.
	inline constexpr float WATER_DENSITY = 2.0F;

	/// how hard a fluid resists being moved through, unless it says otherwise.
	inline constexpr float WATER_LINEAR_DRAG = 0.3F;

	/// how hard a fluid stops a bob, unless it says otherwise.
	inline constexpr float WATER_DAMP = 8.5F;

	/// how hard a fluid resists being turned in, unless it says otherwise.
	inline constexpr float WATER_ANGULAR_DRAG = 0.05F;

	/// what kind of fluid a body holds.
	enum class WaterKind : std::uint32_t {
		/// nothing: the body is not water at all.
		None = 0,
		/// the whole of the body's shape, filled to the top.
		Volume = 1,
	};

	inline constexpr std::array WATER_KIND_WORDS{
		std::string_view("none"),
		std::string_view("volume"),
	};

	/// the spellings a water kind may take, in declaration order.
	[[nodiscard]] constexpr Words water_kind_words() {
		return Words{WATER_KIND_WORDS.data(), WATER_KIND_WORDS.size()};
	}

	/// the kind at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<WaterKind> water_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return WaterKind::None;
		case 1:
			return WaterKind::Volume;
		default:
			return std::nullopt;
		}
	}

	/// where this kind is in the word list.
	[[nodiscard]] constexpr std::uint32_t water_kind_index(WaterKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	/// the word this kind is written as.
	[[nodiscard]] constexpr std::string_view water_kind_word(WaterKind kind) {
		return WATER_KIND_WORDS[water_kind_index(kind)];
	}

	/// whether a body of this kind holds any fluid at all.
	[[nodiscard]] constexpr bool water_kind_is_wet(WaterKind kind) {
		return kind != WaterKind::None;
	}

	/// one body's fluid: what kind, how dense, how thick, and which way it runs.
	struct Water {
		WaterKind kind = WaterKind::None;
		float density = WATER_DENSITY;
		float damp = WATER_DAMP;
		float linear_drag = WATER_LINEAR_DRAG;
		float angular_drag = WATER_ANGULAR_DRAG;
		Vec3 flow = Vec3(0.0F);

		/// no fluid at all: an ordinary body, with the fluid numbers still in
		/// place so turning the kind on floats something.
		static const Water NONE;

		/// whether this body holds any fluid at all.
		[[nodiscard]] constexpr bool is_wet() const {
			return water_kind_is_wet(kind);
		}

		/// the three defaults, filled.
		[[nodiscard]] static constexpr Water pool() {
			Water held;
			held.kind = WaterKind::Volume;
			return held;
		}

		/// a fluid of a density, otherwise the defaults.
		[[nodiscard]] static constexpr Water of(float density) {
			Water held = pool();
			held.density = density;
			return held;
		}

		/// how fast a point is moving through this fluid.
		[[nodiscard]] Vec3 against(const Vec3& velocity) const {
			return velocity - flow;
		}

		[[nodiscard]] bool operator==(const Water&) const = default;
	};

	inline const Water Water::NONE{};

	/// a water record's fields, for an inspector, a reader and a writer.
	inline const Field<Water> WATER_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Water, kind, water_kind_words(), water_kind_at, water_kind_index, "kind",
							 "what fills the body, or none"),
		COLBY_ABI_FIELD(Water, density, Kind::Float(), "density", "how heavy the fluid is, in mass per cubic unit"),
		COLBY_ABI_FIELD(Water, damp, Kind::Float(), "damp", "how hard it stops something bobbing"),
		COLBY_ABI_FIELD(Water, linear_drag, Kind::Float(), "linear_drag", "how hard it resists being moved through"),
		COLBY_ABI_FIELD(Water, angular_drag, Kind::Float(), "angular_drag", "how hard it resists being turned in"),
		COLBY_ABI_FIELD(Water, flow, Kind::Vec3(), "flow", "which way the fluid runs, in units a second"),
	};

} // namespace colby::core::abi
