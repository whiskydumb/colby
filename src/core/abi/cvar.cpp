#include "core/abi/cvar.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>

namespace colby::core::abi::cvar {

	const char* Value::type_name() const {
		switch (held_.index()) {
		case 0:
			return "a boolean";
		case 1:
			return "a whole number";
		case 2:
			return "a number";
		default:
			return "text";
		}
	}

	bool Value::set_text(std::string_view text) {
		if (auto* held = std::get_if<bool>(&held_)) {
			if (text == "true" || text == "1" || text == "on" || text == "yes") {
				*held = true;
				return true;
			}
			if (text == "false" || text == "0" || text == "off" || text == "no") {
				*held = false;
				return true;
			}
			return false;
		}

		if (auto* held = std::get_if<std::int64_t>(&held_)) {
			std::int64_t parsed = 0;
			const char* first = text.data();
			const char* last = first + text.size();
			const auto result = std::from_chars(first, last, parsed);
			if (result.ec != std::errc() || result.ptr != last) {
				return false;
			}
			*held = parsed;
			return true;
		}

		if (auto* held = std::get_if<float>(&held_)) {
			// strtof is used rather than from_chars because some windows c++
			// runtimes still lack floating-point from_chars. the end pointer
			// is checked so a suffix is a refusal rather than a truncation.
			const std::string copy(text);
			char* end = nullptr;
			const float parsed = std::strtof(copy.c_str(), &end);
			if (end != copy.c_str() + copy.size() || !std::isfinite(parsed)) {
				return false;
			}
			*held = parsed;
			return true;
		}

		std::get<std::string>(held_) = text;
		return true;
	}

	std::string Value::text() const {
		if (const auto* held = std::get_if<bool>(&held_)) {
			return *held ? "true" : "false";
		}
		if (const auto* held = std::get_if<std::int64_t>(&held_)) {
			return std::to_string(*held);
		}
		if (const auto* held = std::get_if<float>(&held_)) {
			return std::to_string(*held);
		}
		return std::get<std::string>(held_);
	}

	std::string Value::quoted() const {
		std::string written = text();
		const bool needs_quotes = written.empty() || written.find_first_of(" \t;\"") != std::string::npos;
		if (!needs_quotes) {
			return written;
		}

		std::erase(written, '"');
		return "\"" + written + "\"";
	}

} // namespace colby::core::abi::cvar
