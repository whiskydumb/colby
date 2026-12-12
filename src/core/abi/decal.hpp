#pragma once

// what an entity paints on whatever stands inside it.
//
// the box is the entity's transform and the picture its material; this record
// is only the kind, the angle fade and the stacking order.

#include "core/abi/field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace colby::core::abi {

	/// what shape a decal paints into.
	enum class DecalKind : std::uint32_t {
		None = 0,
		Box = 1,
	};

	inline constexpr std::array DECAL_KIND_WORDS{std::string_view("none"), std::string_view("box")};

	[[nodiscard]] constexpr Words decal_kind_words() {
		return Words{DECAL_KIND_WORDS.data(), DECAL_KIND_WORDS.size()};
	}

	[[nodiscard]] constexpr std::optional<DecalKind> decal_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return DecalKind::None;
		case 1:
			return DecalKind::Box;
		default:
			return std::nullopt;
		}
	}

	[[nodiscard]] constexpr std::uint32_t decal_kind_index(DecalKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	[[nodiscard]] constexpr bool decal_kind_paints(DecalKind kind) {
		return kind != DecalKind::None;
	}

	/// the most a fade is read as: just short of one.
	inline constexpr float MAX_FADE = 0.999F;

	/// how much a decal fades on a turned surface until somebody says otherwise.
	inline constexpr float DEFAULT_FADE = 0.5F;

	/// one entity's decal: what kind, how it fades, and where it goes in a pile.
	struct Decal {
		DecalKind kind = DecalKind::None;
		float fade = DEFAULT_FADE;
		std::int32_t order = 0;

		/// no decal at all.
		static const Decal NONE;

		/// a box, with every other number at what a decal starts with.
		static const Decal BOX;

		/// whether this paints anything at all.
		[[nodiscard]] bool paints() const {
			return decal_kind_paints(kind);
		}

		/// the fade, held inside what the smooth step can take.
		[[nodiscard]] float fading() const {
			if (std::isnan(fade)) {
				return 0.0F;
			}
			return std::clamp(fade, 0.0F, MAX_FADE);
		}

		[[nodiscard]] bool operator==(const Decal&) const = default;
	};

	inline const Decal Decal::NONE{};
	inline const Decal Decal::BOX = [] {
		Decal held;
		held.kind = DecalKind::Box;
		return held;
	}();

	namespace detail {

		[[nodiscard]] inline Field<Decal> decal_order_field() {
			return Field<Decal>{
				"order",
				"which of two overlapping decals is on top: the higher",
				Kind::Int(),
				[](const Decal& decal) -> Value { return Value::Int(static_cast<std::int64_t>(decal.order)); },
				[](Decal& decal, Value value) -> bool {
					const auto* held = std::get_if<std::int64_t>(&value.storage());
					if (held == nullptr || *held < INT32_MIN || *held > INT32_MAX) {
						return false;
					}
					decal.order = static_cast<std::int32_t>(*held);
					return true;
				},
			};
		}

	} // namespace detail

	/// a decal's fields, for an inspector, a reader and a writer.
	inline const Field<Decal> DECAL_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Decal, kind, decal_kind_words(), decal_kind_at, decal_kind_index, "kind",
							 "what shape it paints into, or none"),
		COLBY_ABI_FIELD(Decal, fade, Kind::Float(), "fade",
						"how much it fades on a surface turned away from it; nought paints every face"),
		detail::decal_order_field(),
	};

} // namespace colby::core::abi
