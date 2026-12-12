#include "core/time.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace colby::core {

	namespace {

		using Duration = std::chrono::nanoseconds;

		float seconds_of(Duration duration) {
			constexpr std::int64_t nanos_a_second = 1'000'000'000;
			const std::int64_t whole = duration.count() / nanos_a_second;
			const std::int64_t nanos = duration.count() % nanos_a_second;

			return static_cast<float>(whole) + (static_cast<float>(nanos) / 1'000'000'000.0F);
		}

		/// drives a clock with supplied time and counts what it does.
		std::uint32_t frame(Clock& clock, Duration delta) {
			clock.tick_with(delta);

			std::uint32_t ran = 0;
			while (clock.step().has_value()) {
				++ran;
			}

			return ran;
		}

		/// takes every whole step a clock is already holding, without ticking it.
		std::uint32_t drained(Clock& clock) {
			std::uint32_t ran = 0;
			while (clock.step().has_value()) {
				++ran;
			}

			return ran;
		}

	} // namespace

	TEST_CASE("sixty_hertz_is_the_default_rate_bit_for_bit") {
		const Rate built = Rate::from_hz(60);

		CHECK(built.step() == RATE_DEFAULT.step());
		CHECK_EQ(std::bit_cast<std::uint32_t>(built.seconds()), std::bit_cast<std::uint32_t>(RATE_DEFAULT.seconds()));
		CHECK_EQ(built.hz(), 60);
	}

	TEST_CASE("a_rate_agrees_with_itself_in_both_forms") {
		for (const std::uint16_t hz : {1, 20, 30, 50, 60, 64, 120, 128, 240, 1000}) {
			const Rate rate = Rate::from_hz(hz);
			const float apart = std::abs(seconds_of(rate.step()) - rate.seconds());
			const float allowed = std::fma(rate.seconds(), std::numeric_limits<float>::epsilon(), 1.0e-9F);

			CHECK(apart <= allowed);
		}
	}

	TEST_CASE("a_rate_outside_the_range_is_pulled_back_into_it") {
		CHECK_EQ(Rate::from_hz(0).hz(), Rate::MIN_HZ);
		CHECK_EQ(Rate::from_hz(std::numeric_limits<std::uint16_t>::max()).hz(), Rate::MAX_HZ);
	}

	TEST_CASE("a_faster_rate_runs_more_steps_for_the_same_real_time") {
		Clock slow;
		Clock fast;
		slow.set_rate(Rate::from_hz(125));
		fast.set_rate(Rate::from_hz(250));

		std::uint32_t slow_ran = 0;
		std::uint32_t fast_ran = 0;
		for (int index = 0; index < 250; ++index) {
			slow_ran += frame(slow, std::chrono::milliseconds(4));
			fast_ran += frame(fast, std::chrono::milliseconds(4));
		}

		CHECK_EQ(slow_ran, 125);
		CHECK_EQ(fast_ran, 250);
	}

	TEST_CASE("the_blend_between_two_steps_is_a_fraction_of_the_step_it_is_between") {
		Clock clock;
		const Rate fast = Rate::from_hz(240);
		clock.set_rate(fast);

		clock.tick_with(fast.step() / 2);

		CHECK(std::abs(clock.interpolation() - 0.5F) < 1.0e-3F);
	}

	TEST_CASE("what_a_stalled_frame_may_owe_is_measured_against_the_rate_being_run") {
		Clock clock;
		const Rate fast = Rate::from_hz(240);
		clock.set_rate(fast);

		const Pace pace = clock.tick_with(fast.step() * 8);

		CHECK(pace == Pace::FellBehind);
		CHECK_EQ(clock.stalls(), 1);
		CHECK_EQ(drained(clock), MAX_ARREARS_STEPS);
	}

	TEST_CASE("the_arrears_window_follows_the_rate") {
		const Rate slow = Rate::from_hz(30);
		const Rate fast = Rate::from_hz(120);

		CHECK(slow.arrears() == slow.step() * MAX_ARREARS_STEPS);
		CHECK(fast.arrears() < slow.arrears());
	}

	TEST_CASE("changing_the_rate_neither_loses_nor_duplicates_what_is_owed") {
		Clock clock;

		clock.tick_with(STEP * 3 / 4);
		CHECK_FALSE(clock.step().has_value());

		clock.set_rate(Rate::from_hz(120));
		CHECK(clock.step().has_value());
		CHECK_FALSE(clock.step().has_value());
		CHECK(clock.interpolation() > 0.0F);
	}

	TEST_CASE("simulated_time_carries_across_a_rate_change") {
		Clock clock;

		for (int index = 0; index < 60; ++index) {
			frame(clock, STEP);
		}

		const float before = clock.simulated();
		clock.set_rate(Rate::from_hz(240));

		CHECK_EQ(std::bit_cast<std::uint32_t>(clock.simulated()), std::bit_cast<std::uint32_t>(before));

		for (int index = 0; index < 240; ++index) {
			frame(clock, Rate::from_hz(240).step());
		}

		CHECK(std::abs(clock.simulated() - 2.0F) < 1.0e-3F);
	}

	TEST_CASE("the_step_is_the_same_length_in_both_forms") {
		CHECK_EQ(std::bit_cast<std::uint32_t>(seconds_of(STEP)), std::bit_cast<std::uint32_t>(STEP_SECONDS));
	}

	TEST_CASE("a_frame_of_one_step_runs_exactly_one_step") {
		Clock clock;

		CHECK_EQ(frame(clock, STEP), 1);
		CHECK(clock.interpolation() < 1.0e-6F);
	}

	TEST_CASE("a_frame_shorter_than_a_step_runs_nothing_and_shows_up_as_interpolation") {
		Clock clock;

		CHECK_EQ(frame(clock, STEP / 4), 0);
		CHECK(std::abs(clock.interpolation() - 0.25F) < 1.0e-3F);
		CHECK(clock.simulated() < std::numeric_limits<float>::epsilon());
	}

	TEST_CASE("short_frames_add_up_to_a_step_rather_than_being_lost") {
		Clock clock;
		std::uint32_t ran = 0;

		for (int index = 0; index < 3; ++index) {
			ran += frame(clock, std::chrono::milliseconds(8));
		}

		CHECK_EQ(ran, 1);
		CHECK(clock.interpolation() > 0.0F);
	}

	TEST_CASE("a_long_frame_catches_up_in_one_go") {
		Clock clock;

		CHECK_EQ(frame(clock, STEP * 3), 3);
	}

	TEST_CASE("a_stalled_frame_drops_the_arrears_instead_of_queuing_them") {
		Clock clock;
		const std::uint32_t ran = frame(clock, std::chrono::seconds(10));

		CHECK(ran <= MAX_ARREARS_STEPS + 1);
		CHECK_EQ(clock.stalls(), 1);
		CHECK(clock.simulated() < 0.2F);
	}

	TEST_CASE("a_stall_is_reported_once_going_in_and_once_coming_out") {
		Clock clock;

		CHECK(clock.tick_with(STEP) == Pace::Keeping);
		CHECK(clock.tick_with(std::chrono::seconds(2)) == Pace::FellBehind);
		CHECK(clock.tick_with(std::chrono::seconds(2)) == Pace::Behind);
		CHECK(clock.tick_with(STEP) == Pace::CaughtUp);
		CHECK(clock.tick_with(STEP) == Pace::Keeping);
	}

	TEST_CASE("a_stall_never_leaves_more_than_a_frames_worth_of_arrears") {
		Clock clock;
		clock.tick_with(std::chrono::seconds(30));

		std::uint32_t ran = 0;
		while (clock.step().has_value()) {
			++ran;
		}

		CHECK(ran <= MAX_ARREARS_STEPS + 1);
		CHECK(clock.interpolation() >= 0.0F);
		CHECK(clock.interpolation() <= 1.0F);
	}

	TEST_CASE("interpolation_stays_inside_its_range_however_the_frames_land") {
		Clock clock;

		for (const std::uint32_t length : {1, 3, 7, 16, 17, 33, 200, 1}) {
			frame(clock, std::chrono::milliseconds(length));

			CHECK(clock.interpolation() >= 0.0F);
			CHECK(clock.interpolation() <= 1.0F);
		}
	}

	TEST_CASE("the_moment_being_drawn_keeps_pace_with_real_time_whatever_the_frames_do") {
		Clock clock;
		Duration real = Duration::zero();

		for (const std::uint64_t length : {4, 4, 4, 16, 16, 40, 7, 3, 3, 33, 16, 16, 9}) {
			const Duration delta = std::chrono::milliseconds(length);
			real += delta;
			frame(clock, delta);

			const float drawn = std::fma(STEP_SECONDS, clock.interpolation(), clock.simulated());

			CHECK(std::abs(drawn - seconds_of(real)) < 1.0e-4F);
		}
	}

	TEST_CASE("a_paused_clock_measures_time_without_simulating_it") {
		Clock clock;
		clock.set_speed(0.0F);

		CHECK_EQ(frame(clock, STEP * 10), 0);
		CHECK(clock.interpolation() < std::numeric_limits<float>::epsilon());
	}

	TEST_CASE("a_scaled_clock_runs_that_many_steps") {
		Clock half;
		half.set_speed(0.5F);

		Clock double_speed;
		double_speed.set_speed(2.0F);

		CHECK_EQ(frame(half, STEP * 4), 2);
		CHECK_EQ(frame(double_speed, STEP * 4), 8);
	}

	TEST_CASE("a_speed_is_taken_as_typed_or_not_at_all") {
		Clock clock;

		clock.set_speed(-3.0F);
		CHECK(clock.speed() < std::numeric_limits<float>::epsilon());

		clock.set_speed(1.0e9F);
		CHECK(std::abs(clock.speed() - MAX_SPEED) < std::numeric_limits<float>::epsilon());

		clock.set_speed(std::numeric_limits<float>::quiet_NaN());
		CHECK(std::abs(clock.speed() - 1.0F) < std::numeric_limits<float>::epsilon());
	}

	TEST_CASE("an_owed_step_runs_without_any_time_passing") {
		Clock clock;
		clock.set_speed(0.0F);
		clock.tick_with(STEP * 10);

		clock.owe(STEP * 3);

		CHECK_EQ(drained(clock), 3);
	}

	TEST_CASE("simulated_time_does_not_drift_over_a_long_run") {
		Clock clock;
		for (int index = 0; index < 10'000; ++index) {
			frame(clock, STEP);
		}

		const float expected = seconds_of(STEP * 10'000);

		CHECK(std::abs(clock.simulated() - expected) < 1.0e-4F);
	}

	TEST_CASE("resetting_forgets_the_stall_without_forgetting_the_remainder") {
		Clock clock;
		clock.tick_with(STEP / 2);
		clock.reset();

		CHECK(std::abs(clock.interpolation() - 0.5F) < 1.0e-3F);
	}

} // namespace colby::core
