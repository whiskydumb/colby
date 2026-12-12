#include "core/half.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace colby::core {

	namespace {

		/// the sixteen bits read back as a number, written out rather than
		/// taken from the same conversion being tested.
		float widened(std::uint16_t bits) {
			const float sign = (bits & 0x8000U) == 0 ? 1.0F : -1.0F;
			const int exponent = static_cast<int>((static_cast<std::uint32_t>(bits) >> 10U) & 0x1FU);
			const auto mantissa = static_cast<float>(bits & 0x03FFU);

			if (exponent == 0) {
				return std::ldexp(sign * mantissa, -24);
			}

			return std::ldexp(sign * (1.0F + (mantissa / 1024.0F)), exponent - 15);
		}

	} // namespace

	TEST_CASE("half_precision_round_trips_the_values_that_fit_in_it") {
		for (const float value : {0.0F, 1.0F, 0.5F, 2.0F, 0.25F, 1024.0F, 65504.0F, -1.0F, -0.5F}) {
			CHECK(std::abs(widened(half(value)) - value) <= std::abs(value) * 1.0e-3F);
		}
	}

	TEST_CASE("a_value_past_what_the_format_reaches_clips_rather_than_becoming_an_infinity") {
		CHECK_EQ(half(1.0e30F), 0x7BFF);
		CHECK_EQ(half(-1.0e30F), 0xFBFF);
		CHECK_EQ(half(std::numeric_limits<float>::infinity()), 0x7BFF);
		CHECK_EQ(half(std::numeric_limits<float>::quiet_NaN()), 0x7BFF);
	}

	TEST_CASE("a_value_too_small_for_a_full_mantissa_is_stored_with_a_shorter_one") {
		CHECK_EQ(half(6.1035156e-5F), 0x0400);
		CHECK_EQ(half(3.0517578e-5F), 0x0200);
		CHECK_EQ(half(5.9604645e-8F), 0x0001);
		CHECK_EQ(half(1.0e-10F), 0x0000);
	}

} // namespace colby::core
