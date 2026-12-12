#include "core/random.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <unordered_set>

namespace colby::core {

	namespace {

		/// how many draws the counting tests take: enough that a share is
		/// steady to about a part in a thousand, and small enough to be instant.
		constexpr std::uint32_t MANY = 100'000;

		/// what share of MANY draws fell below the threshold for wanted.
		double measure(std::uint64_t seed, float wanted) {
			Random random(seed);
			const std::uint64_t cut = threshold(wanted);
			std::uint32_t below = 0;

			for (std::uint32_t index = 0; index < MANY; ++index) {
				below += random.chance(cut) ? 1U : 0U;
			}

			return static_cast<double>(below) / static_cast<double>(MANY);
		}

	} // namespace

	TEST_CASE("the_same_seed_says_the_same_thing") {
		Random one(12345);
		Random two(12345);

		for (int index = 0; index < 1000; ++index) {
			CHECK_EQ(one.draw(), two.draw());
		}
	}

	TEST_CASE("a_different_seed_says_something_else") {
		Random one(1);
		Random two(2);
		int same = 0;

		for (int index = 0; index < 1000; ++index) {
			if (one.draw() == two.draw()) {
				++same;
			}
		}

		CHECK_EQ(same, 0);
	}

	TEST_CASE("a_seed_of_nil_is_replaced_rather_than_repeating_one_number_forever") {
		Random zero(0);
		const std::uint64_t first = zero.draw();
		const std::uint64_t second = zero.draw();

		CHECK_NE(first, second);
		// the rust child module also reads the private state here. c++ keeps
		// it private; the fixed-stream test below pins both the replacement
		// seed and a nonzero seed by the exact numbers they produce.
	}

	TEST_CASE("the_stream_from_a_fixed_seed_is_the_stream_it_has_always_been") {
		Random random(1);
		std::array<std::uint64_t, 6> first{};
		for (std::uint64_t& drawn : first) {
			drawn = random.draw();
		}

		CHECK_EQ(first, std::array{
							0x47E4'CE4B'896C'DD1DULL,
							0xABCF'A6A8'E079'651DULL,
							0xB9D1'0D8F'EB73'1F57ULL,
							0x4DB4'18A0'BB1B'019DULL,
							0x0E61'99B0'4D5A'A600ULL,
							0xC867'4BCB'42E3'AAD9ULL,
						});

		Random awake(0);
		std::array<std::uint64_t, 3> second{};
		for (std::uint64_t& drawn : second) {
			drawn = awake.draw();
		}

		CHECK_EQ(second, std::array{0x0D83'B3E2'9A21'487AULL, 0x54C4'4C79'F1FE'9D67ULL, 0xA845'F342'007A'0E78ULL});

		CHECK_EQ(Random(1).share(), 0x47E4'CE4BULL);
	}

	TEST_CASE("a_small_seed_does_not_hand_back_a_small_first_number") {
		for (std::uint64_t seed = 1; seed <= 16; ++seed) {
			const std::uint64_t first = Random(seed).draw();
			const int bits = std::popcount(first);

			CHECK(bits >= 16);
			CHECK(bits <= 48);
		}
	}

	TEST_CASE("both_ends_of_the_comparison_a_probability_turns_into_are_exact") {
		CHECK_FALSE(happens(0, 0));
		CHECK(happens(0, 1));
		CHECK(happens(CERTAIN - 1, CERTAIN));
		CHECK_FALSE(happens(CERTAIN - 1, CERTAIN - 1));
	}

	TEST_CASE("a_draw_is_reduced_into_the_space_a_probability_is_measured_in") {
		Random random(31);

		for (std::uint32_t index = 0; index < MANY; ++index) {
			CHECK(random.share() < CERTAIN);
		}
	}

	TEST_CASE("the_register_does_not_settle_on_a_number") {
		Random random(99);
		std::unordered_set<std::uint64_t> seen;

		for (int index = 0; index < 10'000; ++index) {
			seen.insert(random.draw());
		}

		CHECK_EQ(seen.size(), 10'000);
	}

	TEST_CASE("a_probability_of_nil_never_happens_and_one_always_does") {
		Random random(4);
		const std::uint64_t never = threshold(0.0F);
		const std::uint64_t always = threshold(1.0F);

		CHECK_EQ(never, 0);
		CHECK_EQ(always, CERTAIN);

		for (std::uint32_t index = 0; index < MANY; ++index) {
			CHECK_FALSE(random.chance(never));
			CHECK(random.chance(always));
		}
	}

	TEST_CASE("a_probability_outside_nil_through_one_is_clamped") {
		CHECK_EQ(threshold(-5.0F), 0);
		CHECK_EQ(threshold(5.0F), CERTAIN);
		CHECK_EQ(threshold(std::numeric_limits<float>::quiet_NaN()), 0);
	}

	TEST_CASE("a_share_of_the_draws_falls_below_the_share_that_was_asked_for") {
		for (std::uint64_t seed = 1; seed <= 8; ++seed) {
			for (const float wanted : {0.1F, 0.25F, 0.5F, 0.75F, 0.9F}) {
				const double share = measure(seed * 7919, wanted);
				const double off = std::abs(share - static_cast<double>(wanted));

				CHECK(off < 0.01);
			}
		}
	}

	TEST_CASE("a_draw_below_a_bound_stays_below_it_and_reaches_both_ends") {
		Random random(11);
		bool low = false;
		bool high = false;

		for (std::uint32_t index = 0; index < MANY; ++index) {
			const std::uint64_t drawn = random.below(7);

			CHECK(drawn < 7);
			low |= drawn == 0;
			high |= drawn == 6;
		}

		CHECK(low);
		CHECK(high);
	}

	TEST_CASE("a_bound_of_nil_answers_nil") {
		Random random(3);

		for (std::uint32_t index = 0; index < MANY; ++index) {
			CHECK_EQ(random.below(0), 0);
		}
	}

	TEST_CASE("a_draw_below_a_bound_reads_the_same_end_of_the_stream_as_a_probability_does") {
		Random random(41);
		std::uint32_t heads = 0;
		std::uint32_t runs = 0;
		std::uint64_t last = 2;

		for (std::uint32_t index = 0; index < MANY; ++index) {
			const std::uint64_t flip = random.below(2);

			heads += static_cast<std::uint32_t>(flip);
			runs += flip != last ? 1U : 0U;
			last = flip;
		}

		const double share = static_cast<double>(heads) / static_cast<double>(MANY);
		const double changes = static_cast<double>(runs) / static_cast<double>(MANY);

		CHECK(std::abs(share - 0.5) < 0.01);
		CHECK(std::abs(changes - 0.5) < 0.01);
	}

	TEST_CASE("a_draw_below_a_bound_is_spread_evenly_across_it") {
		Random random(2024);
		std::array<std::uint32_t, 10> counts{};

		for (std::uint32_t index = 0; index < MANY; ++index) {
			const auto drawn = static_cast<std::size_t>(random.below(10));
			++counts.at(drawn);
		}

		for (const std::uint32_t count : counts) {
			const double share = static_cast<double>(count) / static_cast<double>(MANY);
			CHECK(std::abs(share - 0.1) < 0.01);
		}
	}

} // namespace colby::core
