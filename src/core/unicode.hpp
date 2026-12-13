#pragma once

// small utf-8/unicode helpers shared by the input and console ports.
//
// rust's &str is always valid utf-8. these helpers keep malformed input safe
// rather than validating it first: a malformed byte is treated as one opaque
// byte and copied through unchanged.

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace colby::core::unicode {

	struct Decoded {
		char32_t value = 0;
		std::size_t size = 1;
		bool valid = false;
	};

	/// decodes the first utf-8 codepoint in `text`.
	///
	/// continuation and overlong sequences are not accepted. the return is
	/// always at least one byte wide, so a loop over malformed input advances.
	[[nodiscard]] constexpr Decoded decode(std::string_view text) {
		if (text.empty()) {
			return {};
		}

		const auto first = static_cast<std::uint8_t>(text.front());
		if (first < 0x80U) {
			return {.value = first, .size = 1, .valid = true};
		}

		std::size_t size = 0;
		char32_t value = 0;
		char32_t lowest = 0;
		if ((first & 0xE0U) == 0xC0U) {
			size = 2;
			value = first & 0x1FU;
			lowest = 0x80U;
		} else if ((first & 0xF0U) == 0xE0U) {
			size = 3;
			value = first & 0x0FU;
			lowest = 0x800U;
		} else if ((first & 0xF8U) == 0xF0U) {
			size = 4;
			value = first & 0x07U;
			lowest = 0x10000U;
		} else {
			return {.value = first, .size = 1, .valid = false};
		}

		if (text.size() < size) {
			return {.value = first, .size = 1, .valid = false};
		}

		for (std::size_t at = 1; at < size; ++at) {
			const auto next = static_cast<std::uint8_t>(text[at]);
			if ((next & 0xC0U) != 0x80U) {
				return {.value = first, .size = 1, .valid = false};
			}
			value = (value << 6U) | (next & 0x3FU);
		}

		if (value < lowest || value > 0x10FFFFU || (value >= 0xD800U && value <= 0xDFFFU)) {
			return {.value = first, .size = 1, .valid = false};
		}

		return {.value = value, .size = size, .valid = true};
	}

	/// whether `value` is in unicode's control category Cc.
	[[nodiscard]] constexpr bool is_control(char32_t value) {
		return value <= 0x1FU || (value >= 0x7FU && value <= 0x9FU);
	}

	/// whether `value` has unicode's White_Space property, matching rust's
	/// char::is_whitespace for every codepoint the console grammar can name.
	[[nodiscard]] constexpr bool is_whitespace(char32_t value) {
		return (value >= 0x09U && value <= 0x0DU) || value == 0x20U || value == 0x85U || value == 0xA0U ||
			   value == 0x1680U || (value >= 0x2000U && value <= 0x200AU) || value == 0x2028U || value == 0x2029U ||
			   value == 0x202FU || value == 0x205FU || value == 0x3000U;
	}

	/// ascii-only lowercase, exactly what rust's to_ascii_lowercase means.
	[[nodiscard]] constexpr char ascii_lower(char byte) {
		return byte >= 'A' && byte <= 'Z' ? static_cast<char>(byte + ('a' - 'A')) : byte;
	}

	/// trims unicode whitespace at both ends, matching str::trim for valid
	/// utf-8 and treating malformed bytes as ordinary non-whitespace bytes.
	[[nodiscard]] inline std::string_view trim(std::string_view text) {
		std::size_t first = 0;
		std::size_t end = text.size();
		bool saw_text = false;
		std::size_t at = 0;
		while (at < text.size()) {
			const Decoded decoded = decode(text.substr(at));
			if (!is_whitespace(decoded.value)) {
				if (!saw_text) {
					first = at;
					saw_text = true;
				}
				end = at + decoded.size;
			}
			at += decoded.size;
		}
		return saw_text ? text.substr(first, end - first) : std::string_view();
	}

} // namespace colby::core::unicode
