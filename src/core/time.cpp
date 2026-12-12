#include "core/time.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace colby::core {

	namespace {

		using Duration = std::chrono::nanoseconds;

		constexpr std::int64_t NANOS_A_SECOND = 1'000'000'000;

		// a 128-bit unsigned integer in four limbs. rust's duration conversion
		// does this arithmetic in u128 so that the rounding decision is exact;
		// neither clang-cl nor gcc exposes __int128 as standard c++ under the
		// warnings this tree uses.
		struct UInt128 {
			std::array<std::uint32_t, 4> limbs{};

			[[nodiscard]] static UInt128 from(std::uint64_t value) {
				UInt128 out;
				out.limbs.at(0) = static_cast<std::uint32_t>(value);
				out.limbs.at(1) = static_cast<std::uint32_t>(value >> 32U);
				return out;
			}

			[[nodiscard]] UInt128 shifted_left(unsigned bits) const {
				UInt128 out;
				const unsigned whole = bits / 32U;
				const unsigned part = bits % 32U;

				for (std::size_t index = 0; index < limbs.size(); ++index) {
					const std::size_t at = index + whole;
					if (at >= limbs.size()) {
						continue;
					}

					out.limbs.at(at) |= limbs.at(index) << part;
					if (part != 0 && at + 1 < limbs.size()) {
						out.limbs.at(at + 1) |= limbs.at(index) >> (32U - part);
					}
				}

				return out;
			}

			[[nodiscard]] UInt128 shifted_right(unsigned bits) const {
				UInt128 out;
				const unsigned whole = bits / 32U;
				const unsigned part = bits % 32U;

				for (std::size_t index = 0; index < limbs.size(); ++index) {
					const std::size_t source = index + whole;
					if (source >= limbs.size()) {
						continue;
					}

					out.limbs.at(index) = limbs.at(source) >> part;
					if (part != 0 && source + 1 < limbs.size()) {
						out.limbs.at(index) |= limbs.at(source + 1) << (32U - part);
					}
				}

				return out;
			}

			[[nodiscard]] UInt128 times(std::uint32_t multiplier) const {
				UInt128 out;
				std::uint64_t carry = 0;

				for (std::size_t index = 0; index < limbs.size(); ++index) {
					const std::uint64_t product = (static_cast<std::uint64_t>(limbs.at(index)) * multiplier) + carry;
					out.limbs.at(index) = static_cast<std::uint32_t>(product);
					carry = product >> 32U;
				}

				return out;
			}

			[[nodiscard]] bool bit(unsigned index) const {
				return (limbs.at(index / 32U) & (1U << (index % 32U))) != 0;
			}

			[[nodiscard]] bool any_below(unsigned count) const {
				for (std::size_t index = 0; index < limbs.size(); ++index) {
					const auto at = static_cast<unsigned>(index * 32U);
					if (at >= count) {
						break;
					}

					const unsigned width = std::min(32U, count - at);
					const std::uint32_t mask = width == 32U ? UINT32_MAX : (1U << width) - 1U;
					if ((limbs.at(index) & mask) != 0) {
						return true;
					}
				}

				return false;
			}
		};

		/// the nanos part of product / 2^offset, rounded to nearest with ties
		/// to even, read directly from the exact integer product.
		std::uint32_t rounded_quotient(const UInt128& product, unsigned offset) {
			const UInt128 shifted = product.shifted_right(offset);
			std::uint32_t quotient = shifted.limbs.at(0);
			const bool half = product.bit(offset - 1);
			const bool lower = product.any_below(offset - 1);

			if (half && (lower || (quotient & 1U) != 0)) {
				++quotient;
			}

			return quotient;
		}

		/// seconds as an exact count of nanoseconds, using the same ties-to-even
		/// conversion as rust's Duration::from_secs_f64. only finite nonnegative
		/// values occur here: the speed is clamped before this is called.
		Duration duration_from_seconds(double seconds) {
			if (!(seconds > 0.0)) {
				return Duration::zero();
			}

			constexpr std::uint64_t mantissa_mask = (1ULL << 52U) - 1U;
			constexpr std::uint64_t hidden_bit = 1ULL << 52U;
			constexpr int exponent_bias = 1023;
			constexpr unsigned nanos_factor = 1'000'000'000;

			const auto bits = std::bit_cast<std::uint64_t>(seconds);
			const int exponent = static_cast<int>((bits >> 52U) & 0x7FFU) - exponent_bias;

			if (exponent < -31) {
				return Duration::zero();
			}

			const std::uint64_t mantissa = (bits & mantissa_mask) | hidden_bit;
			std::uint64_t whole = 0;
			std::uint32_t nanos = 0;

			if (exponent < 0) {
				const auto shift = static_cast<unsigned>(44 + exponent);
				const UInt128 product = UInt128::from(mantissa).shifted_left(shift).times(nanos_factor);
				nanos = rounded_quotient(product, 96U);

				if (nanos == nanos_factor) {
					whole = 1;
					nanos = 0;
				}
			} else if (exponent < 52) {
				whole = mantissa >> (52U - static_cast<unsigned>(exponent));
				const std::uint64_t fraction = (mantissa << static_cast<unsigned>(exponent)) & mantissa_mask;
				const UInt128 product = UInt128::from(fraction).times(nanos_factor);
				nanos = rounded_quotient(product, 52U);

				if (nanos == nanos_factor) {
					++whole;
					nanos = 0;
				}
			} else {
				// far outside anything a frame can owe; saturate rather than
				// pretend a double this coarse still has nanoseconds in it.
				return Duration::max();
			}

			constexpr auto largest = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
			const std::uint64_t max_whole = largest / nanos_factor;
			if (whole > max_whole) {
				return Duration::max();
			}

			const std::uint64_t total = (whole * nanos_factor) + nanos;
			return Duration{static_cast<std::int64_t>(std::min(total, largest))};
		}

		double as_seconds_f64(Duration duration) {
			const std::int64_t count = duration.count();
			const std::int64_t whole = count / NANOS_A_SECOND;
			const std::int64_t nanos = count % NANOS_A_SECOND;

			return static_cast<double>(whole) + (static_cast<double>(nanos) / 1'000'000'000.0);
		}

		float as_seconds_f32(Duration duration) {
			const std::int64_t count = duration.count();
			const std::int64_t whole = count / NANOS_A_SECOND;
			const std::int64_t nanos = count % NANOS_A_SECOND;

			return static_cast<float>(whole) + (static_cast<float>(nanos) / 1'000'000'000.0F);
		}

		float as_float_nanos(Duration duration) {
			const std::int64_t count = duration.count();
			const std::int64_t whole = count / NANOS_A_SECOND;
			const std::int64_t nanos = count % NANOS_A_SECOND;

			return (static_cast<float>(whole) * 1'000'000'000.0F) + static_cast<float>(nanos);
		}

		Duration scaled(Duration duration, float speed) {
			return duration_from_seconds(as_seconds_f64(duration) * static_cast<double>(speed));
		}

		Duration saturating_add(Duration one, Duration other) {
			constexpr std::int64_t largest = std::numeric_limits<std::int64_t>::max();
			if (one.count() > largest - other.count()) {
				return Duration::max();
			}

			return one + other;
		}

	} // namespace

	Clock::Clock(): previous_(std::chrono::steady_clock::now()) { }

	void Clock::reset() {
		previous_ = std::chrono::steady_clock::now();
	}

	void Clock::owe(std::chrono::nanoseconds time) {
		accumulator_ = saturating_add(accumulator_, time);
	}

	Pace Clock::tick() {
		const auto now = std::chrono::steady_clock::now();
		const auto measured = now - previous_;
		previous_ = now;

		const auto delta =
			measured < Duration::zero() ? Duration::zero() : std::chrono::duration_cast<Duration>(measured);
		return tick_with(delta);
	}

	Pace Clock::tick_with(std::chrono::nanoseconds delta) {
		frame_ = delta;

		// the stall is judged on the real delta, before scaling: falling behind
		// is a property of the process, not of how fast the game was asked to
		// run. scaling afterwards keeps sim.speed 8 from being capped at the
		// arrears clamp and quietly running at four.
		const Duration arrears = rate_.arrears();
		const bool over = delta > arrears;
		accumulator_ = saturating_add(accumulator_, scaled(std::min(delta, arrears), speed_));

		if (over) {
			stalls_ = stalls_ == std::numeric_limits<std::uint64_t>::max() ? stalls_ : stalls_ + 1;
		}

		Pace pace = Pace::Keeping;
		if (!behind_ && !over) {
			pace = Pace::Keeping;
		} else if (!behind_) {
			pace = Pace::FellBehind;
		} else if (over) {
			pace = Pace::Behind;
		} else {
			pace = Pace::CaughtUp;
		}

		behind_ = over;
		return pace;
	}

	std::optional<float> Clock::step() {
		const Duration step = rate_.step();

		if (accumulator_ < step) {
			return std::nullopt;
		}

		accumulator_ -= step;
		simulated_ = saturating_add(simulated_, step);
		return as_seconds_f32(simulated_);
	}

	float Clock::interpolation() const {
		const float ratio = as_float_nanos(accumulator_) / as_float_nanos(rate_.step());
		return std::clamp(ratio, 0.0F, 1.0F);
	}

	float Clock::simulated() const {
		return as_seconds_f32(simulated_);
	}

} // namespace colby::core
