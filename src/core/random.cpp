#include "core/random.hpp"

#include <algorithm>
#include <cmath>

namespace colby::core {

	namespace {

		constexpr std::uint64_t HALF_WORD = 32U;
		constexpr std::uint64_t WORD_MASK = 0xFFFF'FFFFULL;
		constexpr double SPACE = 4'294'967'296.0;

		/// the high half of a 64 by 64 bit product, without relying on the
		/// non-standard __int128 extension.
		constexpr std::uint64_t multiply_high(std::uint64_t one, std::uint64_t other) {
			const std::uint64_t one_low = one & WORD_MASK;
			const std::uint64_t one_high = one >> HALF_WORD;
			const std::uint64_t other_low = other & WORD_MASK;
			const std::uint64_t other_high = other >> HALF_WORD;

			const std::uint64_t low = one_low * other_low;
			const std::uint64_t middle_one = one_high * other_low;
			const std::uint64_t middle_two = one_low * other_high;
			const std::uint64_t high = one_high * other_high;
			const std::uint64_t carried = (low >> HALF_WORD) + (middle_one & WORD_MASK) + (middle_two & WORD_MASK);

			return high + (middle_one >> HALF_WORD) + (middle_two >> HALF_WORD) + (carried >> HALF_WORD);
		}

	} // namespace

	std::uint64_t Random::below(std::uint64_t bound) {
		return multiply_high(draw(), bound);
	}

	Vec2 Random::circle() {
		for (int attempt = 0; attempt < 64; ++attempt) {
			const Vec2 place{signed_unit(), signed_unit()};
			const float squared = (place.x * place.x) + (place.y * place.y);

			if (squared > 1.0e-4F && squared <= 1.0F) {
				return place / std::sqrt(squared);
			}
		}

		return {1.0F, 0.0F};
	}

	std::uint64_t threshold(float probability) {
		// @note: nothing can observe this, and it is kept because of what it
		// says. a share that is not a number is nothing because somebody
		// decided it here, not because a cast happened to behave that way.
		if (std::isnan(probability)) {
			return 0;
		}

		const double share = static_cast<double>(std::clamp(probability, 0.0F, 1.0F));
		return static_cast<std::uint64_t>(share * SPACE);
	}

} // namespace colby::core
