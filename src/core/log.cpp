#include "core/log.hpp"

#include "core/error.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#ifdef _WIN32
	#include <io.h>
#else
	#include <unistd.h>
#endif

namespace colby::core {

	namespace {

		struct Directive {
			std::string target;
			Level level = Level::error;
			bool off = false;
		};

		struct Filter {
			Directive global{.target = "", .level = Level::error, .off = false};
			std::vector<Directive> targets;
		};

		struct Store {
			std::mutex mutex;
			std::deque<Line> lines;
		};

		Store& store() {
			static Store lines;
			return lines;
		}

		std::atomic<std::uint64_t>& logged_count() {
			static std::atomic<std::uint64_t> count{0};
			return count;
		}

		std::atomic_bool& terminal_output() {
			static std::atomic_bool installed{false};
			return installed;
		}

		std::atomic_bool& terminal_color() {
			static std::atomic_bool color{false};
			return color;
		}

		std::string_view trim(std::string_view text) {
			const auto space = [](unsigned char byte) {
				return std::isspace(byte) != 0;
			};
			while (!text.empty() && space(static_cast<unsigned char>(text.front()))) {
				text.remove_prefix(1);
			}
			while (!text.empty() && space(static_cast<unsigned char>(text.back()))) {
				text.remove_suffix(1);
			}

			return text;
		}

		std::string lowered(std::string_view text) {
			std::string out(text);
			std::ranges::transform(out, out.begin(),
								   [](unsigned char byte) { return static_cast<char>(std::tolower(byte)); });
			return out;
		}

		std::optional<std::pair<Level, bool>> parse_level(std::string_view text) {
			const std::string word = lowered(text);

			if (word == "off") {
				return std::pair{Level::error, true};
			}
			if (word == "trace") {
				return std::pair{Level::trace, false};
			}
			if (word == "debug") {
				return std::pair{Level::debug, false};
			}
			if (word == "info") {
				return std::pair{Level::info, false};
			}
			if (word == "warn" || word == "warning") {
				return std::pair{Level::warn, false};
			}
			if (word == "error") {
				return std::pair{Level::error, false};
			}

			return std::nullopt;
		}

		bool parse_filter(std::string_view text, Filter& filter) {
			bool any = false;

			while (true) {
				const std::size_t comma = text.find(',');
				const std::string_view token = trim(text.substr(0, comma));

				if (!token.empty()) {
					const std::size_t equals = token.find('=');
					const std::string_view first = trim(token.substr(0, equals));
					const std::string_view second =
						equals == std::string_view::npos ? std::string_view{} : trim(token.substr(equals + 1));

					if (equals == std::string_view::npos) {
						if (const auto level = parse_level(first)) {
							filter.global = {.target = "", .level = level->first, .off = level->second};
						} else {
							// a bare target enables anything it matches, the same as =trace.
							filter.targets.push_back(
								{.target = std::string(first), .level = Level::trace, .off = false});
						}
					} else {
						const auto level = parse_level(second);

						if (first.empty() || second.empty() || !level) {
							return false;
						}

						filter.targets.push_back(
							{.target = std::string(first), .level = level->first, .off = level->second});
					}

					any = true;
				}

				if (comma == std::string_view::npos) {
					break;
				}

				text.remove_prefix(comma + 1);
			}

			return any;
		}

		std::optional<std::string> environment_variable(const char* name) {
#ifdef _WIN32
			char* raw = nullptr;
			std::size_t length = 0;
			if (_dupenv_s(&raw, &length, name) != 0 || raw == nullptr) {
				return std::nullopt;
			}

			const std::unique_ptr<char, decltype(&std::free)> owned(raw, &std::free);
			return std::string(owned.get());
#else
			const char* value = std::getenv(name);
			return value == nullptr ? std::nullopt : std::optional<std::string>(value);
#endif
		}

		const Filter& filter() {
			static const Filter parsed = [] {
				Filter out;

				if (const auto environment = environment_variable(FILTER_ENV)) {
					if (parse_filter(*environment, out)) {
						return out;
					}
				}

				Filter fallback;
				const bool parsed_default = parse_filter(DEFAULT_FILTER, fallback);
				return parsed_default ? fallback : out;
			}();

			return parsed;
		}

		bool starts_with(std::string_view text, std::string_view prefix) {
			return text.starts_with(prefix);
		}

		bool passes(Level event, const Directive& directive) {
			return !directive.off && static_cast<int>(event) >= static_cast<int>(directive.level);
		}

		std::string_view level_text(Level level) {
			switch (level) {
			case Level::trace:
				return "TRACE";
			case Level::debug:
				return "DEBUG";
			case Level::info:
				return "INFO";
			case Level::warn:
				return "WARN";
			case Level::error:
				return "ERROR";
			}

			return "UNKNOWN";
		}

		std::string_view level_color(Level level) {
			switch (level) {
			case Level::trace:
				return "\x1b[35m";
			case Level::debug:
				return "\x1b[34m";
			case Level::info:
				return "\x1b[32m";
			case Level::warn:
				return "\x1b[33m";
			case Level::error:
				return "\x1b[31m";
			}

			return "";
		}

		std::string timestamp() {
			const std::time_t now = std::time(nullptr);
			std::tm broken{};

#ifdef _WIN32
			gmtime_s(&broken, &now);
#else
			gmtime_r(&now, &broken);
#endif

			std::array<char, 32> text{};
			const std::size_t written = std::strftime(text.data(), text.size(), "%Y-%m-%dT%H:%M:%SZ", &broken);
			return written == 0 ? std::string{} : std::string(text.data(), written);
		}

		void write_terminal(Level level, std::string_view target, const std::source_location& location,
							std::string_view message) {
			const bool color = terminal_color().load(std::memory_order_relaxed);
			const std::string time = timestamp();

			if (color) {
				std::cout << time << ' ' << level_color(level) << level_text(level) << "\x1b[0m " << target << ": "
						  << message << " (" << location.file_name() << ':' << location.line() << ")\n";
			} else {
				std::cout << time << ' ' << level_text(level) << ' ' << target << ": " << message << " ("
						  << location.file_name() << ':' << location.line() << ")\n";
			}
		}

		bool stdout_is_terminal() {
#ifdef _WIN32
			return _isatty(_fileno(stdout)) != 0;
#else
			return isatty(fileno(stdout)) != 0;
#endif
		}

	} // namespace

	namespace detail {

		bool enabled(Level level, std::string_view target) {
			const Filter& parsed = filter();
			const Directive* chosen = &parsed.global;
			std::size_t longest = 0;

			for (const Directive& directive : parsed.targets) {
				if (starts_with(target, directive.target) && directive.target.size() >= longest) {
					chosen = &directive;
					longest = directive.target.size();
				}
			}

			return passes(level, *chosen);
		}

		void write_event(Level level, std::string_view target, const std::source_location& location,
						 std::string message, std::span<const Field> fields) {
			// tracing drops events before a subscriber is installed; so does this.
			if (!terminal_output().load(std::memory_order_relaxed)) {
				return;
			}

			// filtering happens at the macro boundary so a disabled event never
			// even formats its fields. this function is the unfiltered write
			// itself, which is also what the ring tests exercise.
			for (const Field& field : fields) {
				message += ' ';
				message += field.key;
				message += '=';
				message += field.value;
			}

			Store& kept = store();
			const std::scoped_lock lock(kept.mutex);

			if (kept.lines.size() >= KEPT_LINES) {
				kept.lines.pop_front();
			}

			kept.lines.push_back({.level = level, .target = std::string(target), .message = message});
			logged_count().fetch_add(1, std::memory_order_relaxed);

			if (terminal_output().load(std::memory_order_relaxed)) {
				write_terminal(level, target, location, message);
			}
		}

	} // namespace detail

	std::uint64_t logged() {
		return logged_count().load(std::memory_order_relaxed);
	}

	void copy_lines(std::vector<Line>& into) {
		Store& kept = store();
		const std::scoped_lock lock(kept.mutex);

		into.clear();
		into.reserve(kept.lines.size());
		std::ranges::copy(kept.lines, std::back_inserter(into));
	}

	std::expected<void, Error> init() {
		bool expected = false;
		if (!terminal_output().compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
			return std::unexpected(Error::err("installing the tracing subscriber: already installed"));
		}

		terminal_color().store(stdout_is_terminal(), std::memory_order_relaxed);
		return {};
	}

} // namespace colby::core
