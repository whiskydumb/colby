#pragma once

// rust-compatible whole/floating number text helpers. parsing is deliberately
// not strtof/strtoll directly: rust rejects surrounding whitespace and hex
// float notation, while display for f32 never uses exponent notation.

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace colby::core::number {

	/// parses a whole number with rust's FromStr grammar for i64.
	[[nodiscard]] inline std::optional<std::int64_t> parse_i64(std::string_view text) {
		if (text.empty()) {
			return std::nullopt;
		}

		std::string_view digits = text;
		bool negative = false;
		if (digits.front() == '+' || digits.front() == '-') {
			negative = digits.front() == '-';
			digits.remove_prefix(1);
		}
		if (digits.empty()) {
			return std::nullopt;
		}
		for (char byte : digits) {
			if (byte < '0' || byte > '9') {
				return std::nullopt;
			}
		}

		std::int64_t out = 0;
		const std::string copy(negative ? text : digits);
		const char* first = copy.data();
		const char* last = first + copy.size();
		const auto parsed = std::from_chars(first, last, out);
		if (parsed.ec != std::errc() || parsed.ptr != last) {
			return std::nullopt;
		}
		return out;
	}

	/// whether text is a finite decimal float in rust's FromStr shape. the
	/// actual conversion can use strtof once the shape has been validated.
	[[nodiscard]] inline bool decimal_shape(std::string_view text) {
		if (text.empty()) {
			return false;
		}
		if (text.front() == '+' || text.front() == '-') {
			text.remove_prefix(1);
		}

		std::size_t mantissa_digits = 0;
		while (!text.empty() && text.front() >= '0' && text.front() <= '9') {
			text.remove_prefix(1);
			++mantissa_digits;
		}
		if (!text.empty() && text.front() == '.') {
			text.remove_prefix(1);
			while (!text.empty() && text.front() >= '0' && text.front() <= '9') {
				text.remove_prefix(1);
				++mantissa_digits;
			}
		}
		if (mantissa_digits == 0) {
			return false;
		}

		if (!text.empty() && (text.front() == 'e' || text.front() == 'E')) {
			text.remove_prefix(1);
			if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
				text.remove_prefix(1);
			}
			std::size_t exponent_digits = 0;
			while (!text.empty() && text.front() >= '0' && text.front() <= '9') {
				text.remove_prefix(1);
				++exponent_digits;
			}
			if (exponent_digits == 0) {
				return false;
			}
		}

		return text.empty();
	}

	/// parses a finite f32 with rust's decimal grammar. nan and infinity spellings
	/// are intentionally refused here, as cvar values and command arguments are.
	[[nodiscard]] inline std::optional<float> parse_f32(std::string_view text) {
		if (!decimal_shape(text)) {
			return std::nullopt;
		}

		const std::string copy(text);
		char* end = nullptr;
		const float out = std::strtof(copy.c_str(), &end);
		if (end != copy.c_str() + copy.size() || !std::isfinite(out)) {
			return std::nullopt;
		}
		return out;
	}

	/// expands std::to_chars' shortest scientific form into rust Display's
	/// fixed decimal notation without changing the significant digits.
	[[nodiscard]] inline std::string expand_exponent(std::string_view text) {
		const std::size_t exponent_at = text.find_first_of("eE");
		if (exponent_at == std::string_view::npos) {
			return std::string(text);
		}

		std::string mantissa(text.substr(0, exponent_at));
		const int exponent = std::atoi(std::string(text.substr(exponent_at + 1)).c_str());

		std::string sign;
		if (!mantissa.empty() && mantissa.front() == '-') {
			sign = "-";
			mantissa.erase(0, 1);
		}

		const std::size_t point = mantissa.find('.');
		const int before_point =
			point == std::string::npos ? static_cast<int>(mantissa.size()) : static_cast<int>(point);
		if (point != std::string::npos) {
			mantissa.erase(point, 1);
		}

		const int position = before_point + exponent;
		std::string out = sign;
		if (position <= 0) {
			out += "0.";
			out.append(static_cast<std::size_t>(-position), '0');
			out += mantissa;
		} else if (position >= static_cast<int>(mantissa.size())) {
			out += mantissa;
			out.append(static_cast<std::size_t>(position - static_cast<int>(mantissa.size())), '0');
		} else {
			out.append(mantissa.substr(0, static_cast<std::size_t>(position)));
			out += '.';
			out.append(mantissa.substr(static_cast<std::size_t>(position)));
		}
		return out;
	}

	/// formats f32 as rust's Display does: shortest round-trip digits, fixed
	/// notation even at magnitudes where C++ would choose scientific notation.
	[[nodiscard]] inline std::string format_f32(float value) {
		if (std::isnan(value)) {
			return "NaN";
		}
		if (std::isinf(value)) {
			return std::signbit(value) ? "-inf" : "inf";
		}

		char bytes[64] = {};
		const auto written = std::to_chars(bytes, bytes + sizeof(bytes), value);
		if (written.ec != std::errc()) {
			return {};
		}
		return expand_exponent(std::string_view(bytes, static_cast<std::size_t>(written.ptr - bytes)));
	}

} // namespace colby::core::number
