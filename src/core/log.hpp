#pragma once

// process-wide structured logging.
//
// the rust crate uses tracing's global dispatcher for the same reason this
// library is a dll: host and game module must share one log. this is the
// small owned equivalent - levels, a target, key=value fields, a bounded copy
// for consoles, and a filter read from the same environment variable.

#include "core/api.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace colby::core {

	class Error;

	/// the environment variable that overrides the default log filter.
	inline constexpr const char* FILTER_ENV = "COLBY_LOG";

	/// the filter used when FILTER_ENV is unset or unparsable.
	inline constexpr std::string_view DEFAULT_FILTER = "info,colby=debug";

	/// how many lines are kept for anything that wants to show them.
	inline constexpr std::size_t KEPT_LINES = 512;

	/// how loud a line is.
	enum class Level : std::uint8_t {
		trace,
		debug,
		info,
		warn,
		error,
	};

	/// one line of log, for something that is not a terminal.
	struct Line {
		/// how loud it was.
		Level level = Level::info;

		/// which module said it.
		std::string target;

		/// what it said, with its fields after it.
		std::string message;
	};

	/// one structured field, already flattened to the text the terminal shows.
	struct Field {
		std::string_view key;
		std::string value;
	};

	namespace detail {

		/// a string as rust's Debug formatting writes one, closely enough for log fields.
		[[nodiscard]] inline std::string quoted(std::string_view text) {
			std::string out;
			out.reserve(text.size() + 2);
			out.push_back('"');

			for (const char byte : text) {
				switch (byte) {
				case '\\':
					out += "\\\\";
					break;
				case '"':
					out += "\\\"";
					break;
				case '\n':
					out += "\\n";
					break;
				case '\r':
					out += "\\r";
					break;
				case '\t':
					out += "\\t";
					break;
				default:
					out.push_back(byte);
					break;
				}
			}

			out.push_back('"');
			return out;
		}

		/// formats a field value with the shape tracing's Debug visitor produced.
		template <class T>
		[[nodiscard]] std::string field_value(const T& value) {
			using Value = std::remove_cvref_t<T>;

			if constexpr (std::convertible_to<T, std::string_view>) {
				return quoted(std::string_view(value));
			} else if constexpr (std::is_enum_v<Value>) {
				return std::format("{}", static_cast<std::underlying_type_t<Value>>(value));
			} else {
				return std::format("{}", value);
			}
		}

		/// whether this event passes the process filter.
		COLBY_CORE_API bool enabled(Level level, std::string_view target);

		/// writes one already flattened event.
		COLBY_CORE_API void write_event(Level level, std::string_view target, const std::source_location& location,
										std::string message, std::span<const Field> fields);

		/// flattens the fields and writes one event. called through the macros
		/// below so the arguments are not evaluated at all when the event is
		/// filtered out.
		template <class... Fields>
		void write(Level level, std::string_view target, const std::source_location& location, std::string message,
				   Fields&&... fields) {
			if constexpr (sizeof...(Fields) == 0) {
				write_event(level, target, location, std::move(message), {});
			} else {
				const std::array flattened{std::forward<Fields>(fields)...};
				write_event(level, target, location, std::move(message), flattened);
			}
		}

	} // namespace detail

	/// builds one structured field. strings are quoted the way rust's Debug
	/// formatter quoted them; numbers and bools keep their plain text.
	template <class T>
	[[nodiscard]] Field field(std::string_view key, const T& value) {
		return {key, detail::field_value(value)};
	}

	/// how many lines have ever been logged.
	[[nodiscard]] COLBY_CORE_API std::uint64_t logged();

	/// copies the lines kept so far, replacing whatever was in `into`.
	///
	/// a copy rather than a lock the caller holds: a console that held the lock
	/// while it drew would deadlock the moment something it drew logged
	/// anything. @ref logged for how to avoid making the copy every frame.
	///
	/// @param into - the buffer to fill, reused between calls
	COLBY_CORE_API void copy_lines(std::vector<Line>& into);

	/// installs terminal output for the process log.
	///
	/// call this once, from the host, before anything else logs. a second call
	/// is an error rather than a silent no-op, because the second subscriber in
	/// the rust implementation would swallow every line.
	///
	/// @return ok when this process now has terminal output installed
	[[nodiscard]] COLBY_CORE_API std::expected<void, Error> init();

} // namespace colby::core

#ifdef COLBY_LOG_TARGET
	#define COLBY_DETAIL_LOG_TARGET COLBY_LOG_TARGET
#else
	#define COLBY_DETAIL_LOG_TARGET "colby"
#endif

#define COLBY_DETAIL_LOG(level, message, ...)                                                                      \
	do {                                                                                                           \
		constexpr auto colby_detail_level = (level);                                                               \
		constexpr std::string_view colby_detail_target = COLBY_DETAIL_LOG_TARGET;                                  \
		if (::colby::core::detail::enabled(colby_detail_level, colby_detail_target)) {                             \
			::colby::core::detail::write(colby_detail_level, colby_detail_target, std::source_location::current(), \
										 (message)__VA_OPT__(, ) __VA_ARGS__);                                     \
		}                                                                                                          \
	} while (false)

/// logs at trace level. use std::format explicitly for a formatted message.
#define COLBY_TRACE(message, ...) COLBY_DETAIL_LOG(::colby::core::Level::trace, message, __VA_ARGS__)

/// logs at debug level.
#define COLBY_DEBUG(message, ...) COLBY_DETAIL_LOG(::colby::core::Level::debug, message, __VA_ARGS__)

/// logs at info level.
#define COLBY_INFO(message, ...) COLBY_DETAIL_LOG(::colby::core::Level::info, message, __VA_ARGS__)

/// logs at warn level.
#define COLBY_WARN(message, ...) COLBY_DETAIL_LOG(::colby::core::Level::warn, message, __VA_ARGS__)

/// logs at error level.
#define COLBY_ERROR(message, ...) COLBY_DETAIL_LOG(::colby::core::Level::error, message, __VA_ARGS__)
