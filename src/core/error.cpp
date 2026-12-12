#include "core/error.hpp"

#include <string_view>
#include <utility>

namespace colby::core {

	namespace {

		std::string_view prefix(ErrorKind kind) {
			switch (kind) {
			case ErrorKind::Err:
				return "";
			case ErrorKind::Module:
				return "module: ";
			case ErrorKind::Graphics:
				return "graphics: ";
			case ErrorKind::Audio:
				return "audio: ";
			case ErrorKind::Asset:
				return "asset: ";
			case ErrorKind::Script:
				return "script: ";
			case ErrorKind::Network:
				return "network: ";
			case ErrorKind::Panic:
				return "PANIC! ";
			case ErrorKind::Io:
				return "I/O: ";
			case ErrorKind::SystemTime:
				return "";
			}

			return "";
		}

		void append_chain(std::string& out, const std::exception& error) {
			out += error.what();

			try {
				std::rethrow_if_nested(error);
			} catch (const std::exception& cause) {
				out += "; caused by: ";
				append_chain(out, cause);
			} catch (...) {
				out += "; caused by: unknown exception";
			}
		}

	} // namespace

	Error::Error(ErrorKind kind, std::string message): kind_(kind), message_(std::move(message)) { }

	Error Error::from_panic(const std::exception& payload) {
		return panic(panic_message(payload));
	}

	std::string Error::to_string() const {
		std::string out(prefix(kind_));
		out += message_;
		return out;
	}

	std::string error_chain(const std::exception& error) {
		std::string out;
		append_chain(out, error);
		return out;
	}

	std::string panic_message(const std::exception& payload) {
		return payload.what();
	}

	namespace detail {

		Error error_at(ErrorKind kind, std::string message, [[maybe_unused]] const std::source_location& location) {
			return {kind, std::move(message)};
		}

		Error logged_error_at(Level level, ErrorKind kind, std::string message, std::string_view target,
							  const std::source_location& location) {
			if (enabled(level, target)) {
				write_event(level, target, location, message, {});
			}

			return {kind, std::move(message)};
		}

	} // namespace detail

} // namespace colby::core
