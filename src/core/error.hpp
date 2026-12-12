#pragma once

// the shared error type and its construction macros.
//
// one Error covers the whole workspace. kinds exist to be matched on, not to
// be exhaustive about their cause, so anything without a caller that would
// branch on it lands in ErrorKind::Err with a formatted message. the macros
// mirror rust's err!/Err!: the logged forms write the same text they put in
// the error, at the source location of the expression that constructed it.

#include "core/api.hpp"
#include "core/log.hpp"

#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <source_location>
#include <string>
#include <utility>

namespace colby::core {

	/// which caller-visible kind of failure this is.
	enum class ErrorKind : std::uint8_t {
		/// a failure with no caller that would branch on its kind.
		Err,

		/// a failure loading, resolving or unloading a hot-reload module.
		Module,

		/// a failure bringing up or driving the renderer.
		Graphics,

		/// a failure opening or feeding the output device.
		Audio,

		/// a failure importing, compiling or reading an asset.
		Asset,

		/// a failure loading or running a document's interface script.
		Script,

		/// a failure on the wire, or a peer saying something that cannot be true.
		Network,

		/// a panic that unwound out of a hot-reload module and was caught at the boundary.
		Panic,

		/// an input or output failure.
		Io,

		/// a system clock reading earlier than the reference time it was compared against.
		SystemTime,
	};

	/// every failure colby reports.
	///
	/// construct these through the COLBY_ERR macros rather than by hand: those
	/// macros capture the callsite and the logged forms write the value in one
	/// expression.
	class Error {
	public:
		COLBY_CORE_API Error(ErrorKind kind, std::string message);

		/// a failure with no caller that would branch on its kind.
		[[nodiscard]] static Error err(std::string message) {
			return {ErrorKind::Err, std::move(message)};
		}

		/// a failure loading, resolving or unloading a hot-reload module.
		[[nodiscard]] static Error module(std::string message) {
			return {ErrorKind::Module, std::move(message)};
		}

		/// a failure bringing up or driving the renderer.
		[[nodiscard]] static Error graphics(std::string message) {
			return {ErrorKind::Graphics, std::move(message)};
		}

		/// a failure opening or feeding the output device.
		[[nodiscard]] static Error audio(std::string message) {
			return {ErrorKind::Audio, std::move(message)};
		}

		/// a failure importing, compiling or reading an asset.
		[[nodiscard]] static Error asset(std::string message) {
			return {ErrorKind::Asset, std::move(message)};
		}

		/// a failure loading or running a document's interface script.
		[[nodiscard]] static Error script(std::string message) {
			return {ErrorKind::Script, std::move(message)};
		}

		/// a failure on the wire, or a peer saying something that cannot be true.
		[[nodiscard]] static Error network(std::string message) {
			return {ErrorKind::Network, std::move(message)};
		}

		/// a panic caught at a module boundary.
		[[nodiscard]] static Error panic(std::string message) {
			return {ErrorKind::Panic, std::move(message)};
		}

		/// an input or output failure.
		[[nodiscard]] static Error io(std::string message) {
			return {ErrorKind::Io, std::move(message)};
		}

		/// a system clock failure.
		[[nodiscard]] static Error system_time(std::string message) {
			return {ErrorKind::SystemTime, std::move(message)};
		}

		/// converts a caught c++ exception into the panic kind.
		///
		/// rust catches arbitrary panic payloads; c++ only has a readable
		/// message when the object crossing the boundary derives from
		/// std::exception. @ref panic_message.
		[[nodiscard]] COLBY_CORE_API static Error from_panic(const std::exception& payload);

		/// which kind this is.
		[[nodiscard]] ErrorKind kind() const {
			return kind_;
		}

		/// the text carried inside the kind's prefix.
		[[nodiscard]] const std::string& message() const {
			return message_;
		}

		/// the display form, including the kind's prefix.
		[[nodiscard]] COLBY_CORE_API std::string to_string() const;

		[[nodiscard]] bool operator==(const Error&) const = default;

	private:
		ErrorKind kind_;
		std::string message_;
	};

	/// the result type used throughout colby. Result alone means
	/// Result<void, Error>, matching the rust default.
	template <class T = void>
	using Result = std::expected<T, Error>;

	/// flattens an exception's nested chain into one `; caused by: ` string.
	///
	/// rust flattens std::error::Error::source; nested_exception is the closest
	/// c++ carrier of the same shape.
	///
	/// @param error - the head of the chain
	/// @return the chain joined into a single line
	[[nodiscard]] COLBY_CORE_API std::string error_chain(const std::exception& error);

	/// extracts a readable message from a caught exception.
	///
	/// @param payload - the exception caught at the boundary
	/// @return an owned message, never borrowed from the payload
	[[nodiscard]] COLBY_CORE_API std::string panic_message(const std::exception& payload);

	namespace detail {

		/// constructs an error at a macro callsite. the location is part of the
		/// macro contract even when nothing is logged yet.
		COLBY_CORE_API Error error_at(ErrorKind kind, std::string message, const std::source_location& location);

		/// logs an already formatted failure and constructs the error carrying it.
		COLBY_CORE_API Error logged_error_at(Level level, ErrorKind kind, std::string message, std::string_view target,
											 const std::source_location& location);

	} // namespace detail

} // namespace colby::core

/// constructs the catch-all Error from a std::format invocation.
#define COLBY_ERR(...)                                                                       \
	::colby::core::detail::error_at(::colby::core::ErrorKind::Err, std::format(__VA_ARGS__), \
									std::source_location::current())

/// constructs an Error of the given ErrorKind from a std::format invocation.
#define COLBY_ERR_IN(kind, ...)                                                               \
	::colby::core::detail::error_at(::colby::core::ErrorKind::kind, std::format(__VA_ARGS__), \
									std::source_location::current())

/// logs at the requested level and constructs the catch-all Error with the same text.
#define COLBY_ERR_LOG(level, ...)                                                                      \
	::colby::core::detail::logged_error_at(::colby::core::Level::level, ::colby::core::ErrorKind::Err, \
										   std::format(__VA_ARGS__), COLBY_DETAIL_LOG_TARGET,          \
										   std::source_location::current())

/// logs at the requested level and constructs an Error of the given ErrorKind.
#define COLBY_ERR_IN_LOG(kind, level, ...)                                                              \
	::colby::core::detail::logged_error_at(::colby::core::Level::level, ::colby::core::ErrorKind::kind, \
										   std::format(__VA_ARGS__), COLBY_DETAIL_LOG_TARGET,           \
										   std::source_location::current())

/// COLBY_ERR wrapped in std::unexpected, the way rust's Err! wraps err! in Err.
#define COLBY_ERR_RESULT(...) ::std::unexpected(COLBY_ERR(__VA_ARGS__))

/// COLBY_ERR_IN wrapped in std::unexpected.
#define COLBY_ERR_IN_RESULT(kind, ...) ::std::unexpected(COLBY_ERR_IN(kind, __VA_ARGS__))

/// COLBY_ERR_LOG wrapped in std::unexpected.
#define COLBY_ERR_LOG_RESULT(level, ...) ::std::unexpected(COLBY_ERR_LOG(level, __VA_ARGS__))

/// COLBY_ERR_IN_LOG wrapped in std::unexpected.
#define COLBY_ERR_IN_LOG_RESULT(kind, level, ...) ::std::unexpected(COLBY_ERR_IN_LOG(kind, level, __VA_ARGS__))
