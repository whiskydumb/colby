#pragma once

// the small console-value portion of cvar that field conversions and record
// ownership need. the console table itself is ported with the cvar task.

#include "core/api.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

namespace colby::core::abi::cvar {

	/// who a registered console variable, command or record belongs to.
	enum class Owner : std::uint8_t {
		/// the engine itself, never unloaded.
		Engine,

		/// the game module, which hot reload replaces.
		Module,

		/// a document's interface program.
		Script,
	};

	/// what a variable holds.
	///
	/// a variable keeps the kind it was registered with. this class is the
	/// value half of rust's cvar::Value; parsing and display follow it exactly.
	class Value {
	public:
		Value() = default;

		/// true or false.
		[[nodiscard]] static Value boolean(bool held) {
			return Value(held);
		}

		/// a whole number.
		[[nodiscard]] static Value integer(std::int64_t held) {
			return Value(held);
		}

		/// a number.
		[[nodiscard]] static Value number(float held) {
			return Value(held);
		}

		/// anything at all.
		[[nodiscard]] static Value text(std::string held) {
			return Value(std::move(held));
		}

		/// what to call this kind of value in a message.
		[[nodiscard]] COLBY_CORE_API const char* type_name() const;

		/// whether two values are the same kind, whatever they hold.
		[[nodiscard]] bool same_kind(const Value& other) const {
			return held_.index() == other.held_.index();
		}

		/// replaces the value from text, keeping the kind.
		///
		/// @param text - what the user typed
		/// @return false if the text is not that kind of value
		COLBY_CORE_API bool set_text(std::string_view text);

		/// the value as text, the way it would be typed back in.
		[[nodiscard]] COLBY_CORE_API std::string text() const;

		/// the same, quoted if it would not survive as one word.
		[[nodiscard]] COLBY_CORE_API std::string quoted() const;

		/// the underlying storage, for the two conversion functions in field.
		[[nodiscard]] const std::variant<bool, std::int64_t, float, std::string>& storage() const {
			return held_;
		}

		[[nodiscard]] bool operator==(const Value&) const = default;

	private:
		explicit Value(bool held): held_(held) { }
		explicit Value(std::int64_t held): held_(held) { }
		explicit Value(float held): held_(held) { }
		explicit Value(std::string&& held): held_(std::move(held)) { }

		std::variant<bool, std::int64_t, float, std::string> held_ = false;
	};

} // namespace colby::core::abi::cvar
