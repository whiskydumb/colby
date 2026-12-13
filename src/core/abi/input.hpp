#pragma once

// keyboard and mouse state, as the game sees it. the host fills this in from
// window events and hands it over once per simulation step; held state
// persists, while edges, cursor delta, wheel and typed text describe one step.

#include "core/api.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace colby::core::abi {

	namespace cvar {
		class Cvars;
	}

	inline constexpr std::size_t TYPED_BYTES = 64;
	inline constexpr std::size_t KEY_WORDS = 2;

	/// every key colby reports. left and right modifiers are folded together.
	enum class Key : std::uint8_t {
		A = 0,
		B,
		C,
		D,
		E,
		F,
		G,
		H,
		I,
		J,
		K,
		L,
		M,
		N,
		O,
		P,
		Q,
		R,
		S,
		T,
		U,
		V,
		W,
		X,
		Y,
		Z,
		Digit0,
		Digit1,
		Digit2,
		Digit3,
		Digit4,
		Digit5,
		Digit6,
		Digit7,
		Digit8,
		Digit9,
		Left,
		Right,
		Up,
		Down,
		Space,
		Enter,
		Escape,
		Tab,
		Backspace,
		Delete,
		Home,
		End,
		Shift,
		Control,
		Alt,
		Super,
		F1,
		F2,
		F3,
		F4,
		F5,
		F6,
		F7,
		F8,
		F9,
		F10,
		F11,
		F12,
		Minus,
		Equal,
		BracketLeft,
		BracketRight,
		Semicolon,
		Quote,
		Comma,
		Period,
		Slash,
		Backslash,
		Backquote,
	};

	inline constexpr std::size_t KEY_COUNT = 75;

	/// this key's bit position in the Input bitsets.
	[[nodiscard]] constexpr std::size_t key_index(Key key) {
		return static_cast<std::size_t>(key);
	}

	/// the key somebody means by that ascii name, in any case.
	[[nodiscard]] COLBY_CORE_API std::optional<Key> key_named(std::string_view name);

	/// what this key is called, or empty for a bit pattern outside the table.
	[[nodiscard]] COLBY_CORE_API std::string_view key_name(Key key);

	/// every mouse button colby reports.
	enum class Button : std::uint8_t {
		Left = 0,
		Right,
		Middle,
		Back,
		Forward,
	};

	inline constexpr std::size_t BUTTON_COUNT = 5;

	/// this button's bit in the Input masks.
	[[nodiscard]] constexpr std::uint32_t button_mask(Button button) {
		return 1U << static_cast<std::uint32_t>(button);
	}

	/// which button this is, counting from nil.
	[[nodiscard]] constexpr std::size_t button_index(Button button) {
		return static_cast<std::size_t>(button);
	}

	/// the button somebody means by that ascii name, in any case.
	[[nodiscard]] COLBY_CORE_API std::optional<Button> button_named(std::string_view name);

	/// what this button is called. mouse1 rather than left, because left is
	/// already the arrow key in the one binding namespace.
	[[nodiscard]] COLBY_CORE_API std::string_view button_name(Button button);

	/// what a binding says, once it has been read: one key or one button.
	/// @note the rust source has no modifier/chording payload.
	class Bound {
	public:
		Bound(Key key): held_(key) { }
		Bound(Button button): held_(button) { }

		/// what a binding string means, if anything. empty means unbound.
		[[nodiscard]] COLBY_CORE_API static std::optional<Bound> named(std::string_view name);

		/// what this is called, which is what a binding holding it would say.
		[[nodiscard]] COLBY_CORE_API std::string_view name() const;

		/// the key, if this is one.
		[[nodiscard]] std::optional<Key> key() const {
			if (const auto* held = std::get_if<Key>(&held_)) {
				return *held;
			}
			return std::nullopt;
		}

		/// the button, if this is one.
		[[nodiscard]] std::optional<Button> button() const {
			if (const auto* held = std::get_if<Button>(&held_)) {
				return *held;
			}
			return std::nullopt;
		}

		[[nodiscard]] bool operator==(const Bound&) const = default;

	private:
		std::variant<Key, Button> held_;
	};

	/// one step's worth of input, in the rust repr(C) field order.
	struct Input {
		float viewport[2] = {1.0F, 1.0F};
		float cursor[2] = {0.0F, 0.0F};
		float cursor_clip[2] = {0.0F, 0.0F};
		float cursor_delta[2] = {0.0F, 0.0F};
		float wheel = 0.0F;
		std::uint32_t buttons = 0;
		std::uint32_t buttons_pressed = 0;
		std::uint32_t buttons_released = 0;
		std::array<std::uint64_t, KEY_WORDS> keys{};
		std::array<std::uint64_t, KEY_WORDS> keys_pressed{};
		std::array<std::uint64_t, KEY_WORDS> keys_released{};
		bool focused = true;

		/// whether a key is currently down.
		[[nodiscard]] constexpr bool held(Key key) const {
			return test(keys, key);
		}

		/// whether a key went down during this step.
		[[nodiscard]] constexpr bool pressed(Key key) const {
			return test(keys_pressed, key);
		}

		/// whether a key came up during this step.
		[[nodiscard]] constexpr bool released(Key key) const {
			return test(keys_released, key);
		}

		/// two keys read as one axis; both down cancel out.
		[[nodiscard]] float axis(Key negative, Key positive) const {
			float out = 0.0F;
			if (held(positive)) {
				out += 1.0F;
			}
			if (held(negative)) {
				out -= 1.0F;
			}
			return out;
		}

		/// whether whatever a binding names is currently down.
		[[nodiscard]] bool bound_held(const Bound& bound) const {
			if (const auto key = bound.key()) {
				return held(*key);
			}
			return button_held(*bound.button());
		}

		/// whether it went down during this step.
		[[nodiscard]] bool bound_pressed(const Bound& bound) const {
			if (const auto key = bound.key()) {
				return pressed(*key);
			}
			return button_pressed(*bound.button());
		}

		/// whether it came up during this step.
		[[nodiscard]] bool bound_released(const Bound& bound) const {
			if (const auto key = bound.key()) {
				return released(*key);
			}
			return button_released(*bound.button());
		}

		/// whether a mouse button is currently down.
		[[nodiscard]] constexpr bool button_held(Button button) const {
			return (buttons & button_mask(button)) != 0;
		}

		/// whether a mouse button went down during this step.
		[[nodiscard]] constexpr bool button_pressed(Button button) const {
			return (buttons_pressed & button_mask(button)) != 0;
		}

		/// whether a mouse button came up during this step.
		[[nodiscard]] constexpr bool button_released(Button button) const {
			return (buttons_released & button_mask(button)) != 0;
		}

		/// records a key going down or coming up. host only.
		COLBY_CORE_API void set_key(Key key, bool down);

		/// records a mouse button going down or coming up. host only.
		COLBY_CORE_API void set_button(Button button, bool down);

		/// records the surface size in physical pixels. host only.
		COLBY_CORE_API void set_viewport(double width, double height);

		/// records a cursor position in physical pixels. host only.
		COLBY_CORE_API void set_cursor(double x, double y);

		/// adds to this step's scroll total. host only.
		void add_wheel(float lines) {
			wheel += lines;
		}

		/// records a change of keyboard focus. losing focus releases everything.
		COLBY_CORE_API void set_focus(bool focused);

		/// clears everything that describes one step, keeping what is held.
		COLBY_CORE_API void end_step();

		/// what was typed this step, as utf-8.
		[[nodiscard]] COLBY_CORE_API std::string_view typed() const;

		/// adds typed text, dropping control characters and what does not fit.
		COLBY_CORE_API void type_text(std::string_view text);

		[[nodiscard]] bool operator==(const Input&) const = default;

	private:
		[[nodiscard]] static constexpr bool test(const std::array<std::uint64_t, KEY_WORDS>& bits, Key key) {
			const std::size_t index = key_index(key);
			return (bits[index / 64U] & (1ULL << (index % 64U))) != 0;
		}

		COLBY_CORE_API void place_cursor();

		std::array<std::uint8_t, TYPED_BYTES> typed_{};
		std::uint32_t typed_len_ = 0;
	};

	static_assert(KEY_COUNT <= KEY_WORDS * 64U, "KEY_WORDS has to grow with the key set");

	namespace input {

		/// what every binding variable's name begins with.
		inline constexpr std::string_view PREFIX = "in.";

		/// every action there is, in registration order. variables only.
		[[nodiscard]] COLBY_CORE_API std::vector<std::string_view> actions(const cvar::Cvars& cvars);

		/// what an action is bound to, if it is bound to anything.
		[[nodiscard]] COLBY_CORE_API std::optional<Bound> bound(const cvar::Cvars& cvars, std::string_view action);

	} // namespace input

} // namespace colby::core::abi
