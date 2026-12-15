#pragma once

// strewing rules and the painted mask that says where copies may stand.
//
// the record and mask are complete here; Piece/Patch/Laid are plain data here
// too, while Key/Layout/Strewn live in strew_layout.hpp because they need a
// complete entity Transform.

#include "core/abi/record.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <vector>

namespace colby::core::abi {

	struct Transform;

	inline constexpr float PATCH = 8.0F;
	inline constexpr std::size_t MOST = 262144;
	inline constexpr float DENSITY = 1.0F;
	inline constexpr float SLOPE = 90.0F;
	inline constexpr float BAND = 10000.0F;
	inline constexpr float FADE = 0.25F;
	inline constexpr float MAX_TILT = 90.0F;
	inline constexpr std::size_t MOST_CELLS = 1U << 14U;
	inline constexpr float CELL = 1.0F;
	inline constexpr std::uint8_t OPEN = UINT8_MAX;

	/// how the copies are strewn, and whether they are at all.
	struct Strewing {
		std::uint32_t strews = 0;
		std::int32_t seed = 0;
		float density = DENSITY;
		float slope = SLOPE;
		std::array<float, 2> band{-BAND, BAND};
		std::array<float, 2> size{1.0F, 1.0F};
		std::array<float, 2> sink{0.0F, 0.0F};
		std::uint32_t turns = 1;
		float align = 0.0F;
		float tilt = 0.0F;
		float shade = 0.0F;
		float reach = 0.0F;
		float fade = FADE;
		std::uint32_t shadows = 1;
		std::uint32_t solid = 0;

		static const Strewing NONE;

		[[nodiscard]] bool does_strew() const {
			return strews != 0;
		}
		[[nodiscard]] bool does_turn() const {
			return turns != 0;
		}
		[[nodiscard]] bool throws_shadows() const {
			return shadows != 0;
		}
		[[nodiscard]] bool is_solid() const {
			return solid != 0;
		}

		/// the same rule with every number where laying out can use it.
		[[nodiscard]] Strewing sane() const {
			const auto finite_or = [](float value, float fallback) {
				return std::isfinite(value) ? value : fallback;
			};
			const auto pair = [&](const std::array<float, 2>& held, const std::array<float, 2>& fallback) {
				const float low = finite_or(held[0], fallback[0]);
				const float high = finite_or(held[1], fallback[1]);
				return low <= high ? std::array{low, high} : std::array{high, low};
			};

			Strewing out = *this;
			out.density = std::max(finite_or(density, DENSITY), 0.0F);
			out.slope = std::clamp(finite_or(slope, SLOPE), 0.0F, SLOPE);
			out.band = pair(band, NONE.band);
			out.size = pair(size, NONE.size);
			out.size[0] = std::max(out.size[0], 0.0F);
			out.size[1] = std::max(out.size[1], 0.0F);
			out.sink = pair(sink, NONE.sink);
			out.align = std::clamp(finite_or(align, 0.0F), 0.0F, 1.0F);
			out.tilt = std::clamp(finite_or(tilt, 0.0F), 0.0F, MAX_TILT);
			out.shade = std::clamp(finite_or(shade, 0.0F), 0.0F, 1.0F);
			out.reach = std::max(finite_or(reach, 0.0F), 0.0F);
			out.fade = std::clamp(finite_or(fade, FADE), 0.0F, 1.0F);
			return out;
		}

		/// whether two rules would lay the same copies, compared bit for bit.
		[[nodiscard]] bool same(const Strewing& other) const {
			return std::memcmp(this, &other, sizeof(Strewing)) == 0;
		}

		[[nodiscard]] bool operator==(const Strewing&) const = default;
	};

	inline const Strewing Strewing::NONE{};
	static_assert(sizeof(Strewing) == 18 * 4);

	inline constexpr Row STREWING_ROWS[]{
		COLBY_ABI_ROW_BOOL(Strewing, strews,
						   "its mesh strewn over the ground it hangs off rather than drawn where it stands"),
		COLBY_ABI_ROW_INT(Strewing, seed, "what the copies are laid out from"),
		COLBY_ABI_ROW_FLOAT(Strewing, density, "how many copies stand on a square unit of ground, seen from above"),
		COLBY_ABI_ROW_FLOAT(Strewing, slope, "the steepest ground a copy stands on, in degrees"),
		COLBY_ABI_ROW_VEC2(Strewing, band, "the lowest and highest ground a copy stands on, in the ground's own space"),
		COLBY_ABI_ROW_VEC2(Strewing, size,
						   "the smallest and largest a copy is, as a share of how the entity holds one"),
		COLBY_ABI_ROW_VEC2(Strewing, sink, "the least and most a copy is sunk into the ground, along its own up"),
		COLBY_ABI_ROW_BOOL(Strewing, turns, "each copy turned at random about its own up"),
		COLBY_ABI_ROW_FLOAT(Strewing, align,
							"how far a copy leans with the ground: nought upright, one along its face"),
		COLBY_ABI_ROW_FLOAT(Strewing, tilt, "the most a copy leans at random, in degrees"),
		COLBY_ABI_ROW_FLOAT(Strewing, shade, "how much darker a copy may be: nought all alike, one down to black"),
		COLBY_ABI_ROW_FLOAT(Strewing, reach, "how far from the eye a copy is drawn, nought for any"),
		COLBY_ABI_ROW_FLOAT(Strewing, fade, "what share of the reach, at its far end, the copies thin out over"),
		COLBY_ABI_ROW_BOOL(Strewing, shadows, "the copies throw shadows"),
		COLBY_ABI_ROW_BOOL(Strewing, solid, "things collide with the copies: one body of every copy's coarsest level"),
	};

	inline const Record<Strewing> STREWING{
		"strewing",
		"whether the entity's mesh is strewn over the ground it hangs off, and by what rule",
		std::span<const Row>(STREWING_ROWS),
		Strewing::NONE,
	};

	/// one copy, as it was laid, all in the ground's own space.
	struct Piece {
		std::array<float, 3> at{};
		/// x, y, z, w, the order rust writes a quaternion array in.
		std::array<float, 4> turn{0.0F, 0.0F, 0.0F, 1.0F};
		float size = 0.0F;
		float shade = 0.0F;

		/// how this copy holds what it is a copy of.
		[[nodiscard]] COLBY_CORE_API Transform transform(const Vec3& held) const;

		[[nodiscard]] bool operator==(const Piece&) const = default;
	};

	static_assert(sizeof(Piece) == 36);

	/// a run of copies standing on one square of the ground, and the box they fill.
	struct Patch {
		std::uint32_t first = 0;
		std::uint32_t count = 0;
		std::array<float, 3> low{};
		std::array<float, 3> high{};
		float largest = 0.0F;

		/// where its copies are among all of them.
		[[nodiscard]] std::pair<std::size_t, std::size_t> run() const {
			const auto at = static_cast<std::size_t>(first);
			return {at, at + static_cast<std::size_t>(count)};
		}

		[[nodiscard]] bool operator==(const Patch&) const = default;
	};

	/// everything one rule laid over one ground.
	struct Laid {
		std::vector<Piece> pieces;
		std::vector<Patch> patches;
		std::uint64_t drawn = 0;
		std::uint64_t masked = 0;
		bool thinned = false;
		std::uint64_t digest = 0;

		[[nodiscard]] bool operator==(const Laid&) const = default;
	};

	namespace detail {

		[[nodiscard]] inline std::optional<std::size_t> cells_in(const std::array<std::uint32_t, 2>& counts) {
			const auto wide = static_cast<std::size_t>(counts[0]);
			const auto deep = static_cast<std::size_t>(counts[1]);
			if (wide == 0 || deep == 0 || wide > SIZE_MAX / deep) {
				return std::nullopt;
			}
			return wide * deep;
		}

		[[nodiscard]] inline std::optional<std::uint32_t> cells_across(float from, float to, float step) {
			const float cells = std::ceil((to - from) / step);
			if (!std::isfinite(cells) || cells > 65536.0F) {
				return std::nullopt;
			}
			return std::max(static_cast<std::uint32_t>(std::max(cells, 1.0F)), 1U);
		}

		[[nodiscard]] inline float floored_span(std::uint32_t count) {
			return static_cast<float>(count);
		}

		[[nodiscard]] inline float along(float from, float step, float cells) {
			return from + step * cells;
		}

		[[nodiscard]] inline float between(float from, float to, float share) {
			return from + (to - from) * share;
		}

		[[nodiscard]] inline std::size_t floored_index(float along) {
			const float floored = std::floor(along);
			if (!std::isfinite(floored)) {
				return 0;
			}
			return static_cast<std::size_t>(std::clamp(floored, 0.0F, 65536.0F));
		}

		[[nodiscard]] inline std::tuple<std::size_t, std::size_t, float> cell_at(float along, std::uint32_t count) {
			if (!std::isfinite(along)) {
				return {0, 0, 0.0F};
			}
			const float last = floored_span(count == 0 ? 0 : count - 1U);
			const float floored = std::floor(along);
			const auto low = static_cast<std::size_t>(std::clamp(floored, 0.0F, last));
			const auto high = static_cast<std::size_t>(std::clamp(floored + 1.0F, 0.0F, last));
			return {low, high, std::clamp(along - floored, 0.0F, 1.0F)};
		}

		[[nodiscard]] inline std::uint8_t stepped(std::uint8_t cell, float by) {
			const float value = static_cast<float>(cell) - by;
			if (!std::isfinite(value)) {
				return OPEN;
			}
			return static_cast<std::uint8_t>(std::clamp(std::round(std::clamp(value, 0.0F, static_cast<float>(OPEN))),
														0.0F, static_cast<float>(OPEN)));
		}

		[[nodiscard]] inline std::uint64_t fnv1a(std::span<const std::uint8_t> bytes) {
			std::uint64_t held = 0xCBF29CE484222325ULL;
			for (const std::uint8_t byte : bytes) {
				held = (held ^ byte) * 0x0100000001B3ULL;
			}
			return held;
		}

	} // namespace detail

	/// what share of a strewing's copies may stand where over a ground.
	class Mask {
	public:
		/// a mask covering a ground, with nothing painted away yet.
		[[nodiscard]] static std::optional<Mask> over(Vec3 low, Vec3 high) {
			if (!std::isfinite(low.x) || !std::isfinite(low.y) || !std::isfinite(low.z) || !std::isfinite(high.x) ||
				!std::isfinite(high.y) || !std::isfinite(high.z)) {
				return std::nullopt;
			}

			const std::array from{std::min(low.x, high.x), std::min(low.z, high.z)};
			const std::array to{std::max(low.x, high.x), std::max(low.z, high.z)};
			float step = CELL;
			for (int iteration = 0; iteration < 64; ++iteration) {
				const auto east = detail::cells_across(from[0], to[0], step);
				const auto south = detail::cells_across(from[1], to[1], step);
				if (!east || !south) {
					return std::nullopt;
				}
				const std::array counts{*east, *south};
				const auto many = detail::cells_in(counts);
				if (many && *many <= MOST_CELLS) {
					return create(from, step, counts, std::vector<std::uint8_t>(*many, OPEN));
				}
				step *= 2.0F;
			}
			return std::nullopt;
		}

		/// a mask read back from somewhere that wrote one down.
		[[nodiscard]] static std::optional<Mask> create(std::array<float, 2> from, float step,
														std::array<std::uint32_t, 2> counts,
														std::vector<std::uint8_t> cells) {
			const auto many = detail::cells_in(counts);
			if (!many || !std::isfinite(from[0]) || !std::isfinite(from[1]) || std::isnan(step) || step <= 0.0F ||
				*many > MOST_CELLS || cells.size() != *many) {
				return std::nullopt;
			}
			Mask mask(from, step, counts, std::move(cells));
			mask.restamp();
			return mask;
		}

		[[nodiscard]] const std::array<float, 2>& from() const {
			return from_;
		}
		[[nodiscard]] float step() const {
			return step_;
		}
		[[nodiscard]] const std::array<std::uint32_t, 2>& counts() const {
			return counts_;
		}
		[[nodiscard]] const std::vector<std::uint8_t>& cells() const {
			return cells_;
		}
		[[nodiscard]] std::uint64_t digest() const {
			return digest_;
		}

		/// what share of the field has been painted away.
		[[nodiscard]] float painted() const {
			const std::size_t open = cells_.size() * static_cast<std::size_t>(OPEN);
			std::size_t held = 0;
			for (const std::uint8_t cell : cells_) {
				held += cell;
			}
			return open == 0 ? 0.0F : 1.0F - static_cast<float>(held) / static_cast<float>(open);
		}

		/// what share of a rule's copies stands at a place on the ground.
		[[nodiscard]] float at(float east, float south) const {
			const auto reach = reach_corner();
			if (east < from_[0] || east > reach[0] || south < from_[1] || south > reach[1]) {
				return 1.0F;
			}

			const auto [left, right, along_x] = detail::cell_at((east - from_[0]) / step_ - 0.5F, counts_[0]);
			const auto [near, far, along_z] = detail::cell_at((south - from_[1]) / step_ - 0.5F, counts_[1]);
			const auto corner = [&](std::size_t x, std::size_t z) {
				const std::size_t index = z * counts_[0] + x;
				return index < cells_.size() ? cells_[index] : OPEN;
			};
			const auto row = [&](std::size_t z) {
				return detail::between(static_cast<float>(corner(left, z)), static_cast<float>(corner(right, z)),
									   along_x);
			};
			return detail::between(row(near), row(far), along_z) / static_cast<float>(OPEN);
		}

		/// paints a round patch of it.
		bool paint(Vec2 at, float radius, float strength) {
			if (!std::isfinite(at.x) || !std::isfinite(at.y) || std::isnan(radius) || radius <= 0.0F ||
				!std::isfinite(strength)) {
				return false;
			}

			bool moved = false;
			const auto low = cell_of(at - Vec2(radius));
			const auto high = cell_of(at + Vec2(radius));
			for (std::size_t row = low.second; row <= high.second; ++row) {
				for (std::size_t column = low.first; column <= high.first; ++column) {
					moved = dab(column, row, at, radius, strength) || moved;
				}
			}
			if (moved) {
				restamp();
			}
			return moved;
		}

		/// puts every cell back to OPEN.
		bool clear() {
			const bool moved = std::ranges::any_of(cells_, [](std::uint8_t cell) { return cell != OPEN; });
			if (moved) {
				std::ranges::fill(cells_, OPEN);
				restamp();
			}
			return moved;
		}

		/// the same mask over a wider grid, when a ground has grown past this one.
		[[nodiscard]] std::optional<Mask> fitted(Vec3 low, Vec3 high) const {
			if (!std::isfinite(low.x) || !std::isfinite(low.y) || !std::isfinite(low.z) || !std::isfinite(high.x) ||
				!std::isfinite(high.y) || !std::isfinite(high.z)) {
				return std::nullopt;
			}
			const auto reach = reach_corner();
			const float wanted_low_x = std::min(low.x, high.x);
			const float wanted_low_z = std::min(low.z, high.z);
			const float wanted_high_x = std::max(low.x, high.x);
			const float wanted_high_z = std::max(low.z, high.z);
			if (wanted_low_x >= from_[0] && wanted_low_z >= from_[1] && wanted_high_x <= reach[0] &&
				wanted_high_z <= reach[1]) {
				return std::nullopt;
			}

			auto grown = over(Vec3(std::min(wanted_low_x, from_[0]), 0.0F, std::min(wanted_low_z, from_[1])),
							  Vec3(std::max(wanted_high_x, reach[0]), 0.0F, std::max(wanted_high_z, reach[1])));
			if (!grown) {
				return std::nullopt;
			}

			for (std::size_t place = 0; place < grown->cells_.size(); ++place) {
				const std::size_t column = place % grown->counts_[0];
				const std::size_t row = place / grown->counts_[0];
				const Vec2 middle(grown->from_[0] + grown->step_ * (static_cast<float>(column) + 0.5F),
								  grown->from_[1] + grown->step_ * (static_cast<float>(row) + 0.5F));
				if (middle.x < from_[0] || middle.x > reach[0] || middle.y < from_[1] || middle.y > reach[1]) {
					continue;
				}
				const auto taken = cell_of(middle);
				const std::size_t index = taken.second * counts_[0] + taken.first;
				if (index < cells_.size()) {
					grown->cells_[place] = cells_[index];
				}
			}
			grown->restamp();
			return grown;
		}

	private:
		Mask(std::array<float, 2> from, float step, std::array<std::uint32_t, 2> counts,
			 std::vector<std::uint8_t> cells)
			: from_(from), step_(step), counts_(counts), cells_(std::move(cells)) { }

		[[nodiscard]] std::array<float, 2> reach_corner() const {
			return {detail::along(from_[0], step_, static_cast<float>(counts_[0])),
					detail::along(from_[1], step_, static_cast<float>(counts_[1]))};
		}

		[[nodiscard]] std::pair<std::size_t, std::size_t> cell_of(Vec2 at) const {
			const auto held = [&](float along_axis, float from, std::uint32_t count) {
				const auto last = static_cast<std::size_t>(count == 0 ? 0 : count - 1U);
				return std::min(detail::floored_index((along_axis - from) / step_), last);
			};
			return {held(at.x, from_[0], counts_[0]), held(at.y, from_[1], counts_[1])};
		}

		bool dab(std::size_t column, std::size_t row, Vec2 at, float radius, float strength) {
			const Vec2 middle(from_[0] + step_ * (static_cast<float>(column) + 0.5F),
							  from_[1] + step_ * (static_cast<float>(row) + 0.5F));
			const float reach = glm::length(middle - at) / radius;
			if (reach > 1.0F) {
				return false;
			}
			const std::size_t index = row * counts_[0] + column;
			if (index >= cells_.size()) {
				return false;
			}
			const float into = 1.0F - reach * reach;
			const std::uint8_t painted = detail::stepped(cells_[index], strength * into * static_cast<float>(OPEN));
			const bool moved = painted != cells_[index];
			cells_[index] = painted;
			return moved;
		}

		void restamp() {
			std::vector<std::uint8_t> bytes;
			bytes.reserve(20 + cells_.size());
			const auto put32 = [&](std::uint32_t word) {
				for (int shift = 0; shift < 32; shift += 8) {
					bytes.push_back(static_cast<std::uint8_t>((word >> shift) & 0xFFU));
				}
			};
			put32(std::bit_cast<std::uint32_t>(from_[0]));
			put32(std::bit_cast<std::uint32_t>(from_[1]));
			put32(std::bit_cast<std::uint32_t>(step_));
			put32(counts_[0]);
			put32(counts_[1]);
			bytes.insert(bytes.end(), cells_.begin(), cells_.end());
			const std::uint64_t stamped = detail::fnv1a(bytes);
			digest_ = stamped == 0 ? 1 : stamped;
		}

		std::array<float, 2> from_{};
		float step_ = CELL;
		std::array<std::uint32_t, 2> counts_{};
		std::vector<std::uint8_t> cells_;
		std::uint64_t digest_ = 0;
	};

} // namespace colby::core::abi
