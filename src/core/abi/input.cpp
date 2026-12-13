#include "core/abi/input.hpp"

#include "core/abi/cvar.hpp"
#include "core/unicode.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace colby::core::abi {

	namespace {

		using KeyName = std::pair<std::string_view, Key>;
		using ButtonName = std::pair<std::string_view, Button>;

		// in Key declaration order. key_name relies on that rather than doing
		// a lookup backwards through the table.
		constexpr std::array KEY_NAMES{
			KeyName{"a", Key::A},
			KeyName{"b", Key::B},
			KeyName{"c", Key::C},
			KeyName{"d", Key::D},
			KeyName{"e", Key::E},
			KeyName{"f", Key::F},
			KeyName{"g", Key::G},
			KeyName{"h", Key::H},
			KeyName{"i", Key::I},
			KeyName{"j", Key::J},
			KeyName{"k", Key::K},
			KeyName{"l", Key::L},
			KeyName{"m", Key::M},
			KeyName{"n", Key::N},
			KeyName{"o", Key::O},
			KeyName{"p", Key::P},
			KeyName{"q", Key::Q},
			KeyName{"r", Key::R},
			KeyName{"s", Key::S},
			KeyName{"t", Key::T},
			KeyName{"u", Key::U},
			KeyName{"v", Key::V},
			KeyName{"w", Key::W},
			KeyName{"x", Key::X},
			KeyName{"y", Key::Y},
			KeyName{"z", Key::Z},
			KeyName{"0", Key::Digit0},
			KeyName{"1", Key::Digit1},
			KeyName{"2", Key::Digit2},
			KeyName{"3", Key::Digit3},
			KeyName{"4", Key::Digit4},
			KeyName{"5", Key::Digit5},
			KeyName{"6", Key::Digit6},
			KeyName{"7", Key::Digit7},
			KeyName{"8", Key::Digit8},
			KeyName{"9", Key::Digit9},
			KeyName{"left", Key::Left},
			KeyName{"right", Key::Right},
			KeyName{"up", Key::Up},
			KeyName{"down", Key::Down},
			KeyName{"space", Key::Space},
			KeyName{"enter", Key::Enter},
			KeyName{"escape", Key::Escape},
			KeyName{"tab", Key::Tab},
			KeyName{"backspace", Key::Backspace},
			KeyName{"delete", Key::Delete},
			KeyName{"home", Key::Home},
			KeyName{"end", Key::End},
			KeyName{"shift", Key::Shift},
			KeyName{"control", Key::Control},
			KeyName{"alt", Key::Alt},
			KeyName{"super", Key::Super},
			KeyName{"f1", Key::F1},
			KeyName{"f2", Key::F2},
			KeyName{"f3", Key::F3},
			KeyName{"f4", Key::F4},
			KeyName{"f5", Key::F5},
			KeyName{"f6", Key::F6},
			KeyName{"f7", Key::F7},
			KeyName{"f8", Key::F8},
			KeyName{"f9", Key::F9},
			KeyName{"f10", Key::F10},
			KeyName{"f11", Key::F11},
			KeyName{"f12", Key::F12},
			KeyName{"minus", Key::Minus},
			KeyName{"equal", Key::Equal},
			KeyName{"bracketleft", Key::BracketLeft},
			KeyName{"bracketright", Key::BracketRight},
			KeyName{"semicolon", Key::Semicolon},
			KeyName{"quote", Key::Quote},
			KeyName{"comma", Key::Comma},
			KeyName{"period", Key::Period},
			KeyName{"slash", Key::Slash},
			KeyName{"backslash", Key::Backslash},
			KeyName{"backquote", Key::Backquote},
		};

		static_assert(KEY_NAMES.size() == KEY_COUNT);

		constexpr std::array BUTTON_NAMES{
			ButtonName{"mouse1", Button::Left},	   ButtonName{"mouse2", Button::Right},
			ButtonName{"mouse3", Button::Middle},  ButtonName{"mouse4", Button::Back},
			ButtonName{"mouse5", Button::Forward},
		};

		[[nodiscard]] bool ascii_equal_lowercase(std::string_view lowered, std::string_view exact) {
			if (lowered.size() != exact.size()) {
				return false;
			}
			for (std::size_t at = 0; at < lowered.size(); ++at) {
				if (unicode::ascii_lower(lowered[at]) != exact[at]) {
					return false;
				}
			}
			return true;
		}

	} // namespace

	std::optional<Key> key_named(std::string_view name) {
		for (const auto& [candidate, key] : KEY_NAMES) {
			if (ascii_equal_lowercase(name, candidate)) {
				return key;
			}
		}
		return std::nullopt;
	}

	std::string_view key_name(Key key) {
		const std::size_t index = key_index(key);
		return index < KEY_NAMES.size() ? KEY_NAMES.at(index).first : std::string_view();
	}

	std::optional<Button> button_named(std::string_view name) {
		for (const auto& [candidate, button] : BUTTON_NAMES) {
			if (ascii_equal_lowercase(name, candidate)) {
				return button;
			}
		}
		return std::nullopt;
	}

	std::string_view button_name(Button button) {
		const std::size_t index = button_index(button);
		return index < BUTTON_NAMES.size() ? BUTTON_NAMES.at(index).first : std::string_view();
	}

	std::optional<Bound> Bound::named(std::string_view name) {
		name = unicode::trim(name);
		if (name.empty()) {
			return std::nullopt;
		}
		if (const auto key = key_named(name)) {
			return Bound(*key);
		}
		if (const auto button = button_named(name)) {
			return Bound(*button);
		}
		return std::nullopt;
	}

	std::string_view Bound::name() const {
		if (const auto* key = std::get_if<Key>(&held_)) {
			return key_name(*key);
		}
		return button_name(std::get<Button>(held_));
	}

	void Input::set_key(Key key, bool down) {
		const std::size_t index = key_index(key);
		if (index >= KEY_COUNT) {
			return;
		}
		const std::size_t word = index / 64U;
		const std::uint64_t mask = 1ULL << (index % 64U);
		const bool was = (keys.at(word) & mask) != 0;
		if (down == was) {
			return;
		}
		if (down) {
			keys.at(word) |= mask;
			keys_pressed.at(word) |= mask;
		} else {
			keys.at(word) &= ~mask;
			keys_released.at(word) |= mask;
		}
	}

	void Input::set_button(Button button, bool down) {
		if (button_index(button) >= BUTTON_COUNT) {
			return;
		}
		const std::uint32_t mask = button_mask(button);
		const bool was = (buttons & mask) != 0;
		if (down == was) {
			return;
		}
		if (down) {
			buttons |= mask;
			buttons_pressed |= mask;
		} else {
			buttons &= ~mask;
			buttons_released |= mask;
		}
	}

	void Input::set_viewport(double width, double height) {
		viewport[0] = static_cast<float>(width);
		viewport[1] = static_cast<float>(height);
		place_cursor();
	}

	void Input::set_cursor(double x, double y) {
		const auto cx = static_cast<float>(x);
		const auto cy = static_cast<float>(y);
		cursor_delta[0] = (cursor_delta[0] + cx) - cursor[0];
		cursor_delta[1] = (cursor_delta[1] + cy) - cursor[1];
		cursor[0] = cx;
		cursor[1] = cy;
		place_cursor();
	}

	void Input::place_cursor() {
		const float width = viewport[0];
		const float height = viewport[1];
		if (width <= 0.0F || height <= 0.0F) {
			return;
		}

		cursor_clip[0] = ((2.0F * cursor[0]) / width) - 1.0F;
		cursor_clip[1] = 1.0F - ((2.0F * cursor[1]) / height);
	}

	void Input::set_focus(bool now_focused) {
		if (!now_focused) {
			for (std::size_t word = 0; word < KEY_WORDS; ++word) {
				keys_released.at(word) |= keys.at(word);
				keys.at(word) = 0;
			}
			buttons_released |= buttons;
			buttons = 0;
		}
		focused = now_focused;
	}

	void Input::end_step() {
		std::ranges::fill(keys_pressed, 0);
		std::ranges::fill(keys_released, 0);
		buttons_pressed = 0;
		buttons_released = 0;
		cursor_delta[0] = 0.0F;
		cursor_delta[1] = 0.0F;
		wheel = 0.0F;
		typed_len_ = 0;
	}

	std::string_view Input::typed() const {
		return {reinterpret_cast<const char*>(typed_.data()), typed_len_};
	}

	void Input::type_text(std::string_view text) {
		// rust either takes the whole string or none of it: measure after control
		// characters are dropped before copying even the first byte.
		std::size_t needed = 0;
		std::string_view measuring = text;
		while (!measuring.empty()) {
			const unicode::Decoded decoded = unicode::decode(measuring);
			if (!decoded.valid || !unicode::is_control(decoded.value)) {
				needed += decoded.size;
			}
			measuring.remove_prefix(decoded.size);
		}
		if (needed > TYPED_BYTES - typed_len_) {
			return;
		}

		while (!text.empty()) {
			const unicode::Decoded decoded = unicode::decode(text);
			if (!decoded.valid || !unicode::is_control(decoded.value)) {
				std::memcpy(typed_.data() + typed_len_, text.data(), decoded.size);
				typed_len_ += static_cast<std::uint32_t>(decoded.size);
			}
			text.remove_prefix(decoded.size);
		}
	}

	namespace input {

		std::vector<std::string_view> actions(const cvar::Cvars& cvars) {
			std::vector<std::string_view> out;
			for (const cvar::Entry& entry : cvars) {
				if (entry.value() == nullptr || !entry.name().starts_with(PREFIX)) {
					continue;
				}
				out.push_back(std::string_view(entry.name()).substr(PREFIX.size()));
			}
			return out;
		}

		std::optional<Bound> bound(const cvar::Cvars& cvars, std::string_view action) {
			for (const cvar::Entry& entry : cvars) {
				if (entry.value() == nullptr || !entry.name().starts_with(PREFIX)) {
					continue;
				}
				if (std::string_view(entry.name()).substr(PREFIX.size()) != action) {
					continue;
				}
				const auto* text = std::get_if<std::string>(&entry.value()->storage());
				if (text == nullptr) {
					return std::nullopt;
				}
				return Bound::named(*text);
			}
			return std::nullopt;
		}

	} // namespace input

} // namespace colby::core::abi
