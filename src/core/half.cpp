#include "core/half.hpp"

#include <algorithm>
#include <bit>

namespace colby::core {

	namespace {

		constexpr std::uint16_t LARGEST_HALF = 0x7BFF;
		constexpr std::uint32_t HIDDEN_BIT = 0x0080'0000U;
		constexpr std::uint32_t MANTISSA_MASK = 0x007F'FFFFU;

		/// a twenty-three bit mantissa rounded down to ten, ties to even.
		constexpr std::uint32_t rounded(std::uint32_t mantissa) {
			const std::uint32_t kept = mantissa >> 13U;
			const std::uint32_t dropped = mantissa & 0x1FFFU;

			if (dropped > 0x1000U || (dropped == 0x1000U && (kept & 1U) == 1U)) {
				return kept + 1;
			}

			return kept;
		}

	} // namespace

	std::uint16_t half(float value) {
		// @note: clang-cl accepts _Float16 syntactically here, but the float
		// conversion is emitted as a call to compiler-rt's __truncsfhf2 and the
		// msvc link does not provide it. this is therefore the hand-assembled
		// encoder from the rust original rather than a thin wrapper.
		const auto bits = std::bit_cast<std::uint32_t>(value);
		const std::uint16_t sign = static_cast<std::uint16_t>(bits >> 31U) << 15U;
		const int exponent = static_cast<int>((bits >> 23U) & 0xFFU) - 127;
		const std::uint32_t mantissa = bits & MANTISSA_MASK;

		// a value that is not a number at all, or one past what the format
		// reaches, both come back as the largest finite value of their sign.
		if (exponent > 15) {
			return sign | LARGEST_HALF;
		}

		// below what the format holds with a full mantissa, the value is
		// stored with a smaller one and an exponent of nought.
		if (exponent < -14) {
			const auto shift = static_cast<std::uint32_t>(-14 - exponent);

			if (shift > 24) {
				return sign;
			}

			const std::uint32_t widened = (mantissa | HIDDEN_BIT) >> shift;
			return sign | static_cast<std::uint16_t>(rounded(widened) & 0x03FFU);
		}

		const std::uint32_t stored = static_cast<std::uint32_t>(exponent + 15) << 10U;
		const std::uint32_t narrow = rounded(mantissa);

		// rounding the mantissa up can carry into the exponent, and adding the
		// two together is what makes that carry land where it should.
		return sign | static_cast<std::uint16_t>(std::min(stored + narrow, static_cast<std::uint32_t>(LARGEST_HALF)));
	}

} // namespace colby::core
