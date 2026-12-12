#include "core/abi/ident.hpp"

#include <array>

namespace colby::core::abi {

	namespace {

		constexpr std::array<char, 32> ALPHABET{
			'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
			'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '2', '3', '4', '5', '6', '7',
		};
		constexpr std::uint64_t RADIX = 32;

	} // namespace

	std::optional<Id> Id::parse(std::string_view written) {
		if (!written.starts_with(SCHEME)) {
			return std::nullopt;
		}

		const std::string_view body = written.substr(SCHEME.size());
		if (body.size() != ID_DIGITS) {
			return std::nullopt;
		}

		std::uint64_t held = 0;
		for (const char byte : body) {
			std::size_t digit = ALPHABET.size();
			for (std::size_t index = 0; index < ALPHABET.size(); ++index) {
				if (ALPHABET.at(index) == byte) {
					digit = index;
					break;
				}
			}
			if (digit == ALPHABET.size()) {
				return std::nullopt;
			}

			constexpr std::uint64_t BEFORE_LAST = (UINT64_MAX - (RADIX - 1U)) / RADIX;
			if (held > BEFORE_LAST) {
				return std::nullopt;
			}
			held = (held * RADIX) + digit;
		}

		if (held == 0 || held > MASK) {
			return std::nullopt;
		}

		Id id;
		id.bits_ = held;
		return id;
	}

	std::string Id::to_string() const {
		std::string out;
		out.reserve(SCHEME.size() + ID_DIGITS);
		out += SCHEME;

		for (std::size_t written = 0; written < ID_DIGITS; ++written) {
			const std::size_t place = ID_DIGITS - written - 1U;
			const auto shifted = static_cast<unsigned int>((bits_ >> (place * 5U)) % RADIX);
			out.push_back(ALPHABET.at(shifted));
		}

		return out;
	}

} // namespace colby::core::abi
