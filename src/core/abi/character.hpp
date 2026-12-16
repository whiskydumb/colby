#pragma once

// collide and slide: moving a box through a world without going through it.
//
// this is the geometry half of a character controller: clip motion against
// what it meets, slide along it, climb a lip short enough, and answer whether
// there is ground underneath. it deliberately does not integrate gravity,
// friction, input or camera taste.

#include "core/abi/entity.hpp"
#include "core/abi/net.hpp"
#include "core/abi/physics.hpp"
#include "core/api.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

namespace colby::core::abi {

	struct World;

	/// how tall a lip a box climbs unless it is told otherwise.
	inline constexpr float STEP = 0.35F;

	/// the steepest ground a box stands on unless it is told otherwise.
	/// this is rust f32::consts::FRAC_1_SQRT_2 exactly.
	inline constexpr float GROUND = 0.7071067811865476F;

	/// the most steps one command may be said to cover.
	inline constexpr std::uint16_t MAX_CATCH_UP = 12;

	/// how long a wrong guess takes to stop showing, in seconds.
	inline constexpr float DECAY = 0.1F;

	/// what to move, and what it is allowed to do on the way.
	struct Motion {
		/// where the box's middle is now.
		Vec3 position = Vec3(0.0F);
		/// how fast it is going, in units a second. world space.
		Vec3 velocity = Vec3(0.0F);
		/// the box's half-extents.
		Vec3 extents = Vec3(0.0F);
		/// how long this move lasts, in seconds.
		float dt = 0.0F;
		/// how tall a lip the box may climb without leaving the ground.
		float step = STEP;
		/// the steepest surface the box will call ground, as a cosine from straight up.
		float ground = GROUND;
		/// which layers the box is on, and which it collides with.
		Layers layers = Layers::ALL;

		// public because this is a repr(c) trace-side record: every non-static
		// data member needs one access level for the type to be standard-layout.
		// the trailing underscores mark what only the builders should write.
		std::array<BodyId, MAX_IGNORED> ignore_{};
		std::uint32_t ignored_count_ = 0;

		/// a move, with the usual limits. named `create` rather than rust's `new`,
		/// which is a c++ keyword.
		[[nodiscard]] static Motion create(const Vec3& position, const Vec3& velocity, const Vec3& extents, float dt) {
			Motion held;
			held.position = position;
			held.velocity = velocity;
			held.extents = extents;
			held.dt = dt;
			return held;
		}

		/// the same move, climbing a different lip.
		[[nodiscard]] Motion stepping(float height) const {
			Motion held = *this;
			held.step = height;
			return held;
		}

		/// the same move, standing on a different limit.
		[[nodiscard]] Motion standing(float cosine) const {
			Motion held = *this;
			held.ground = cosine;
			return held;
		}

		/// the same move, on other layers.
		[[nodiscard]] Motion layered(Layers layers) const {
			Motion held = *this;
			held.layers = layers;
			return held;
		}

		/// the same move, blind to one more body. extras past MAX_IGNORED are
		/// dropped rather than overflowing the fixed array.
		[[nodiscard]] Motion ignoring(BodyId body) const {
			Motion held = *this;
			const std::size_t count = static_cast<std::size_t>(held.ignored_count_);
			if (count < MAX_IGNORED) {
				held.ignore_[count] = body;
				if (held.ignored_count_ != std::numeric_limits<std::uint32_t>::max()) {
					++held.ignored_count_;
				}
			}
			return held;
		}

		/// the bodies this move is blind to.
		[[nodiscard]] std::span<const BodyId> ignored() const {
			const std::size_t count = std::min<std::size_t>(ignored_count_, MAX_IGNORED);
			return {ignore_.data(), count};
		}

		[[nodiscard]] bool operator==(const Motion&) const = default;
	};

	/// what actually happened.
	struct Moved {
		/// where the box's middle ended up.
		Vec3 position = Vec3(0.0F);
		/// how fast it is going now, with every surface slid along taken out.
		Vec3 velocity = Vec3(0.0F);
		/// whether there is something under it flat enough to stand on.
		bool grounded = false;
		/// the normal of that ground, or zero.
		Vec3 ground_normal = Vec3(0.0F);
		/// what it is standing on, or none.
		BodyId ground_body;
		/// how many surfaces the move slid along.
		std::uint32_t slides = 0;
		/// whether it climbed a lip on the way.
		bool stepped = false;

		/// a move that went nowhere and hit nothing.
		[[nodiscard]] static Moved none(const Motion& motion) {
			return Moved{
				.position = motion.position,
				.velocity = motion.velocity,
				.grounded = false,
				.ground_normal = Vec3(0.0F),
				.ground_body = BodyId::NONE,
				.slides = 0,
				.stepped = false,
			};
		}

		/// the transform a box at this position would have.
		[[nodiscard]] Transform transform() const {
			return Transform::at(position);
		}

		[[nodiscard]] bool operator==(const Moved&) const = default;
	};

	namespace detail {

		/// a vector with everything pointing into a surface taken out of it.
		/// this is the module-private rust helper, exposed to the port's tests
		/// through detail rather than as public api.
		[[nodiscard]] inline Vec3 clip(const Vec3& vector, const Vec3& normal) {
			const float into = colby::core::detail::glam_dot(vector, normal);
			if (into >= 0.0F) {
				return vector;
			}
			return vector - normal * into;
		}

		/// the span one command covers, with rust's saturating subtraction,
		/// fallible u16 conversion and inclusive clamp transcribed literally.
		[[nodiscard]] constexpr std::uint16_t catch_up_span(std::uint64_t step, std::uint64_t previous) {
			const std::uint64_t difference = step > previous ? step - previous : 0U;
			const std::uint16_t converted = difference > std::numeric_limits<std::uint16_t>::max() ?
												MAX_CATCH_UP :
												static_cast<std::uint16_t>(difference);
			return std::clamp(converted, std::uint16_t{1}, MAX_CATCH_UP);
		}

	} // namespace detail

	/// moves a box through the world, sliding along whatever is in the way.
	[[nodiscard]] COLBY_CORE_API Moved move_and_slide(const World& world, const Motion& motion);

	/// runs a run of commands over a world, threading the state between them.
	template <class Wish>
	[[nodiscard]] Moved replay(const World& world, const Motion& start, std::uint64_t since,
							   std::span<const net::Command> commands, Wish wish) {
		Motion motion = start;
		std::optional<Moved> before;
		std::uint64_t previous = since;

		for (const net::Command& command : commands) {
			const std::uint16_t span = detail::catch_up_span(command.step, previous);
			motion.dt = start.dt * static_cast<float>(span);

			if (before.has_value()) {
				motion.velocity = before->velocity;
			}

			wish(command, before.has_value() ? &*before : nullptr, motion);

			const Moved moved = move_and_slide(world, motion);
			motion.position = moved.position;
			before = moved;
			previous = std::max(previous, command.step);
		}

		return before.value_or(Moved::none(start));
	}

	/// the difference between what was drawn and what turned out to be true, fading.
	struct Drift {
		/// nothing to correct.
		static const Drift NONE;

		/// notes that what was drawn and what is now believed are not the same place.
		void correct(const Vec3& drawn, const Vec3& predicted) {
			const Vec3 error = drawn - predicted;
			error_ = {error.x, error.y, error.z};
			left_ = DECAY;
		}

		/// lets some of it go.
		void advance(float dt) {
			left_ = colby::core::detail::rust_max(left_ - dt, 0.0F);
		}

		/// how far from the prediction to draw, right now.
		[[nodiscard]] Vec3 offset() const {
			if (DECAY <= 0.0F) {
				return Vec3(0.0F);
			}
			return Vec3(error_[0], error_[1], error_[2]) * (left_ / DECAY);
		}

		/// whether a correction is still fading.
		[[nodiscard]] bool showing() const {
			return left_ > 0.0F;
		}

		[[nodiscard]] bool operator==(const Drift&) const = default;

	private:
		std::array<float, 3> error_{};
		float left_ = 0.0F;
	};

	inline constexpr Drift Drift::NONE{};

	static_assert(std::is_standard_layout_v<Motion> && std::is_trivially_copyable_v<Motion>);
	static_assert(std::is_standard_layout_v<Moved> && std::is_trivially_copyable_v<Moved>);
	static_assert(std::is_standard_layout_v<Drift> && std::is_trivially_copyable_v<Drift>);
	static_assert(sizeof(Motion) == 124 && sizeof(Moved) == 56, "the repr(c) character records keep rust's layout");
	static_assert(sizeof(Drift) == 16, "a drift is three floats and a clock");

} // namespace colby::core::abi
