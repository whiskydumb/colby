#pragma once

// numbers that look random and are not.
//
// twelve lines of shift and multiply, seeded by hand, because the simulated
// link and the particles both want randomness to be repeatable. a probability
// crosses as a threshold rather than as a fraction: the caller writes 0.02,
// threshold turns it into a share of the draw space once, and every draw
// after that is one integer comparison. unit, signed and circle deliberately
// use only shifts, division by powers of two and a square root, so every
// machine answers them alike.

#include "core/api.hpp"
#include "core/math.hpp"

#include <cstdint>

namespace colby::core {

	/// the size of the space a draw is judged against.
	///
	/// two to the thirty-second, so a probability is resolved to about one
	/// part in four thousand million and a certainty is exact rather than
	/// nearly exact.
	inline constexpr std::uint64_t CERTAIN = 1ULL << 32U;

	/// whether a share of the space falls below a threshold.
	///
	/// @param share - a draw, from Random::share
	/// @param threshold - from threshold()
	[[nodiscard]] constexpr bool happens(std::uint64_t share, std::uint64_t threshold) {
		return share < threshold;
	}

	/// a generator that always says the same thing when it is seeded the same way.
	///
	/// @note: rust deliberately made the generator non-Copy because an
	/// accidental implicit copy would hand the same stream out twice. c++
	/// copies are explicit at the call boundary, so the ordinary copy
	/// constructor is the mechanical analogue of rust's explicit Clone.
	class Random {
	public:
		/// a generator started from a seed.
		///
		/// @param seed - anything at all; nil becomes the fixed nonzero seed
		constexpr explicit Random(std::uint64_t seed): state_(seed == 0 ? AWAKE : seed) { }

		/// the next sixty-four bits.
		///
		/// @note: a handful of draws from fixed seeds is written down in the
		/// tests. changing a shift or the multiplier is a failing test rather
		/// than a silently different generator whose runs all look equally
		/// plausible.
		constexpr std::uint64_t draw() {
			state_ ^= state_ >> 12U;
			state_ ^= state_ << 25U;
			state_ ^= state_ >> 27U;
			return state_ * SCRAMBLE;
		}

		/// a draw somewhere below a bound.
		///
		/// the whole draw is multiplied by the bound and the top of the
		/// product taken, rather than a remainder: the multiply that scrambles
		/// this register does not reach its lowest bits, and the top of a wide
		/// product reads the well-mixed end a probability reads.
		///
		/// @param bound - one past the largest answer; nil answers nil
		[[nodiscard]] COLBY_CORE_API std::uint64_t below(std::uint64_t bound);

		/// a draw reduced to the space a probability is measured in.
		///
		/// @return somewhere from nil up to but not including CERTAIN
		constexpr std::uint64_t share() {
			return draw() >> WIDTH;
		}

		/// whether this draw fell below a threshold.
		///
		/// @param threshold - what threshold() made of a probability
		constexpr bool chance(std::uint64_t threshold) {
			return happens(share(), threshold);
		}

		/// a number from nought up to but not including one, from the top
		/// twenty-four bits of a draw, which a float holds exactly.
		constexpr float unit() {
			const std::uint64_t top = draw() >> 40U;
			return static_cast<float>(top) / 16'777'216.0F;
		}

		/// a number from minus one up to but not including one, from the same
		/// twenty-four bits: each step is two to the minus twenty-three.
		constexpr float signed_unit() {
			const std::uint64_t top = draw() >> 40U;
			return static_cast<float>(top) / 8'388'608.0F - 1.0F;
		}

		/// a point on the unit circle, chosen without a sine: points are drawn
		/// in the square about the middle until one falls inside the circle and
		/// outside a small one round the middle, and that one is divided by
		/// its length.
		///
		/// @note: how many draws it takes depends on the draws and on nothing
		/// else, so a stream that asks for a circle is the same stream on every
		/// machine. the sixty-fourth miss in a row answers a turn by nothing.
		[[nodiscard]] COLBY_CORE_API Vec2 circle();

	private:
		static constexpr std::uint64_t AWAKE = 0x9E37'79B9'7F4A'7C15ULL;
		static constexpr std::uint64_t SCRAMBLE = 0x2545'F491'4F6C'DD1DULL;
		static constexpr std::uint32_t WIDTH = 32;

		std::uint64_t state_;
	};

	/// the share of the draw space a probability covers.
	///
	/// nil and one are both exact: nothing is below nil, and everything is
	/// below CERTAIN because a draw only ever has thirty-two bits in it.
	///
	/// @param probability - nil through one; anything outside is clamped
	[[nodiscard]] COLBY_CORE_API std::uint64_t threshold(float probability);

} // namespace colby::core
