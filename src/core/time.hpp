#pragma once

// the pace the simulation runs at.
//
// the engine simulates at a fixed rate and draws whenever it can. Clock keeps
// those apart: real time goes in through tick, whole steps come out through
// step, and whatever is left over is interpolation - how far the frame about
// to be drawn sits between the last two simulated states.

#include "core/api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>

namespace colby::core {

	/// how long one simulation step is, unless somebody says otherwise.
	///
	/// sixty a second. one billion divided by sixty is not an integer, so this
	/// is the nearest nanosecond and the simulation gains a third of a
	/// nanosecond a step against the wall clock.
	inline constexpr std::chrono::nanoseconds STEP{16'666'667};

	/// the same step, in seconds, which is what a game reads as World::dt.
	///
	/// written as a literal rather than derived from STEP because it has to be
	/// exactly the number the old variable-timestep screenshots were taken
	/// with. the two agree bit for bit; there is a test that says so.
	inline constexpr float STEP_SECONDS = 1.0F / 60.0F;

	/// how many steps of arrears one frame is allowed to carry.
	inline constexpr std::uint32_t MAX_ARREARS_STEPS = 4;

	/// the fastest simulated time is allowed to run against real time.
	inline constexpr float MAX_SPEED = 16.0F;

	/// how long a simulation step is, in the two forms anybody wants it in.
	///
	/// one value rather than a number passed around, because the three fields
	/// have to agree and there is exactly one arithmetic that makes them
	/// agree. a rate is built from a whole number of hertz or it is the
	/// default; there is no third way to make one.
	class Rate {
	public:
		/// the fastest. a thousand is where a step is a round million
		/// nanoseconds and asking for more stops meaning anything on a clock
		/// this process can read.
		static constexpr std::uint16_t MAX_HZ = 1000;

		/// the slowest rate that can be asked for. zero would be a division by it.
		static constexpr std::uint16_t MIN_HZ = 1;

		/// a rate of sixty hertz, unless from_hz made another.
		constexpr Rate() = default;

		/// the rate that runs this many steps a second.
		///
		/// the step is rounded to the nearest nanosecond rather than
		/// truncated, which is what makes sixty come out at exactly STEP.
		///
		/// @param hz - steps a second, clamped into MIN_HZ through MAX_HZ
		/// @return the rate, with its three fields in agreement
		[[nodiscard]] static constexpr Rate from_hz(std::uint16_t hz) {
			hz = std::clamp(hz, MIN_HZ, MAX_HZ);
			const std::uint64_t divisor = hz;
			constexpr std::uint64_t nanos_a_second = 1'000'000'000;

			return Rate{
				hz,
				std::chrono::nanoseconds{(nanos_a_second + divisor / 2) / divisor},
				1.0F / static_cast<float>(hz),
			};
		}

		/// how many steps a second this is.
		[[nodiscard]] constexpr std::uint16_t hz() const {
			return hz_;
		}

		/// how long one step is.
		[[nodiscard]] constexpr std::chrono::nanoseconds step() const {
			return step_;
		}

		/// the same, in seconds, which is what the host writes into World::dt.
		[[nodiscard]] constexpr float seconds() const {
			return seconds_;
		}

		/// the most real time one frame may owe the simulation.
		///
		/// anything past this is dropped rather than queued, which is the
		/// difference between stalling for a moment and spending the rest of
		/// the process catching up.
		[[nodiscard]] constexpr std::chrono::nanoseconds arrears() const {
			return step_ * MAX_ARREARS_STEPS;
		}

		[[nodiscard]] constexpr bool operator==(const Rate&) const = default;

	private:
		constexpr Rate(std::uint16_t hz, std::chrono::nanoseconds step, float seconds)
			: hz_(hz), step_(step), seconds_(seconds) { }

		std::uint16_t hz_ = 60;
		std::chrono::nanoseconds step_ = STEP;
		float seconds_ = STEP_SECONDS;
	};

	/// sixty a second: the rate everything in this engine was tuned at.
	///
	/// rust spells this Rate::DEFAULT. c++ cannot initialize a static object
	/// of a class inside that class's own incomplete definition, so the
	/// constant is scoped to colby::core instead; Rate{} is the same value.
	inline constexpr Rate RATE_DEFAULT{};

	/// whether the simulation is keeping up with real time.
	enum class Pace : std::uint8_t {
		/// real time is being kept.
		Keeping,

		/// this frame owed more than Rate::arrears and the excess was dropped.
		FellBehind,

		/// still behind, and already reported.
		Behind,

		/// caught up again after falling behind.
		CaughtUp,
	};

	/// real time in, whole simulation steps out.
	///
	/// the accumulator is a duration rather than an f32 of seconds so that
	/// simulated time is exact: nanoseconds are integers, and a float
	/// accumulated sixty times a second stops being able to represent the
	/// increment long before anyone stops playing.
	class Clock {
	public:
		/// a clock that starts now, with nothing owed.
		COLBY_CORE_API Clock();

		/// forgets the real time since the previous tick, keeping the accumulator.
		COLBY_CORE_API void reset();

		/// sets how fast simulated time runs against real time.
		///
		/// zero pauses: real time goes on being measured and accounted for, and
		/// none of it turns into steps. anything that is not a number is taken
		/// as one, because the value comes from a console and a console takes
		/// what it is typed.
		///
		/// @param speed - the scale, clamped into 0.0 through MAX_SPEED
		void set_speed(float speed) {
			speed_ = std::isfinite(speed) ? std::clamp(speed, 0.0F, MAX_SPEED) : 1.0F;
		}

		/// how fast simulated time is running against real time.
		[[nodiscard]] constexpr float speed() const {
			return speed_;
		}

		/// sets how long a step is from here on.
		///
		/// nothing is converted: the accumulator holds real time that has
		/// arrived and not been simulated, and simulated holds elapsed time
		/// rather than a step count. neither means anything different after
		/// the rate moves.
		void set_rate(Rate rate) {
			rate_ = rate;
		}

		/// how long a step is on this clock.
		[[nodiscard]] constexpr Rate rate() const {
			return rate_;
		}

		/// adds simulated time that nobody spent.
		///
		/// deliberately not subject to the arrears clamp: this is not time the
		/// process fell behind by, it is time somebody asked for.
		COLBY_CORE_API void owe(std::chrono::nanoseconds time);

		/// adds the real time since the previous call.
		///
		/// @return whether the simulation is keeping up
		COLBY_CORE_API Pace tick();

		/// the same, with the elapsed time supplied rather than measured.
		///
		/// @param delta - how much real time to account for
		/// @return whether the simulation is keeping up
		COLBY_CORE_API Pace tick_with(std::chrono::nanoseconds delta);

		/// takes one whole step out of the accumulator, if there is one in it.
		///
		/// @return the simulated time after that step, in seconds, or nothing
		/// when the accumulator is short of a whole step
		COLBY_CORE_API std::optional<float> step();

		/// how long the last frame took, in real time, unscaled.
		[[nodiscard]] constexpr std::chrono::nanoseconds frame() const {
			return frame_;
		}

		/// how far the frame about to be drawn sits past the last simulated state.
		[[nodiscard]] COLBY_CORE_API float interpolation() const;

		/// how many frames have fallen behind since the clock started.
		[[nodiscard]] constexpr std::uint64_t stalls() const {
			return stalls_;
		}

		/// time the simulation has run, in seconds.
		[[nodiscard]] COLBY_CORE_API float simulated() const;

	private:
		std::chrono::steady_clock::time_point previous_;
		std::chrono::nanoseconds accumulator_{};
		Rate rate_{};
		std::chrono::nanoseconds simulated_{};
		float speed_ = 1.0F;
		std::uint64_t stalls_ = 0;
		bool behind_ = false;
		std::chrono::nanoseconds frame_{};
	};

} // namespace colby::core
