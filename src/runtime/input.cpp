#include "runtime/input.hpp"

#include <SDL3/SDL.h>

#include <array>
#include <utility>

namespace colby::runtime::input {

	namespace {

		using Mapping = std::pair<SDL_Scancode, Key>;

		// left and right modifiers both map to the single folded key, which is
		// what Key promises.
		constexpr std::array KEYS{
			Mapping{SDL_SCANCODE_A, Key::A},
			Mapping{SDL_SCANCODE_B, Key::B},
			Mapping{SDL_SCANCODE_C, Key::C},
			Mapping{SDL_SCANCODE_D, Key::D},
			Mapping{SDL_SCANCODE_E, Key::E},
			Mapping{SDL_SCANCODE_F, Key::F},
			Mapping{SDL_SCANCODE_G, Key::G},
			Mapping{SDL_SCANCODE_H, Key::H},
			Mapping{SDL_SCANCODE_I, Key::I},
			Mapping{SDL_SCANCODE_J, Key::J},
			Mapping{SDL_SCANCODE_K, Key::K},
			Mapping{SDL_SCANCODE_L, Key::L},
			Mapping{SDL_SCANCODE_M, Key::M},
			Mapping{SDL_SCANCODE_N, Key::N},
			Mapping{SDL_SCANCODE_O, Key::O},
			Mapping{SDL_SCANCODE_P, Key::P},
			Mapping{SDL_SCANCODE_Q, Key::Q},
			Mapping{SDL_SCANCODE_R, Key::R},
			Mapping{SDL_SCANCODE_S, Key::S},
			Mapping{SDL_SCANCODE_T, Key::T},
			Mapping{SDL_SCANCODE_U, Key::U},
			Mapping{SDL_SCANCODE_V, Key::V},
			Mapping{SDL_SCANCODE_W, Key::W},
			Mapping{SDL_SCANCODE_X, Key::X},
			Mapping{SDL_SCANCODE_Y, Key::Y},
			Mapping{SDL_SCANCODE_Z, Key::Z},
			Mapping{SDL_SCANCODE_0, Key::Digit0},
			Mapping{SDL_SCANCODE_1, Key::Digit1},
			Mapping{SDL_SCANCODE_2, Key::Digit2},
			Mapping{SDL_SCANCODE_3, Key::Digit3},
			Mapping{SDL_SCANCODE_4, Key::Digit4},
			Mapping{SDL_SCANCODE_5, Key::Digit5},
			Mapping{SDL_SCANCODE_6, Key::Digit6},
			Mapping{SDL_SCANCODE_7, Key::Digit7},
			Mapping{SDL_SCANCODE_8, Key::Digit8},
			Mapping{SDL_SCANCODE_9, Key::Digit9},
			Mapping{SDL_SCANCODE_LEFT, Key::Left},
			Mapping{SDL_SCANCODE_RIGHT, Key::Right},
			Mapping{SDL_SCANCODE_UP, Key::Up},
			Mapping{SDL_SCANCODE_DOWN, Key::Down},
			Mapping{SDL_SCANCODE_SPACE, Key::Space},
			Mapping{SDL_SCANCODE_RETURN, Key::Enter},
			Mapping{SDL_SCANCODE_KP_ENTER, Key::Enter},
			Mapping{SDL_SCANCODE_ESCAPE, Key::Escape},
			Mapping{SDL_SCANCODE_TAB, Key::Tab},
			Mapping{SDL_SCANCODE_BACKSPACE, Key::Backspace},
			Mapping{SDL_SCANCODE_DELETE, Key::Delete},
			Mapping{SDL_SCANCODE_HOME, Key::Home},
			Mapping{SDL_SCANCODE_END, Key::End},
			Mapping{SDL_SCANCODE_LSHIFT, Key::Shift},
			Mapping{SDL_SCANCODE_RSHIFT, Key::Shift},
			Mapping{SDL_SCANCODE_LCTRL, Key::Control},
			Mapping{SDL_SCANCODE_RCTRL, Key::Control},
			Mapping{SDL_SCANCODE_LALT, Key::Alt},
			Mapping{SDL_SCANCODE_RALT, Key::Alt},
			Mapping{SDL_SCANCODE_LGUI, Key::Super},
			Mapping{SDL_SCANCODE_RGUI, Key::Super},
			Mapping{SDL_SCANCODE_F1, Key::F1},
			Mapping{SDL_SCANCODE_F2, Key::F2},
			Mapping{SDL_SCANCODE_F3, Key::F3},
			Mapping{SDL_SCANCODE_F4, Key::F4},
			Mapping{SDL_SCANCODE_F5, Key::F5},
			Mapping{SDL_SCANCODE_F6, Key::F6},
			Mapping{SDL_SCANCODE_F7, Key::F7},
			Mapping{SDL_SCANCODE_F8, Key::F8},
			Mapping{SDL_SCANCODE_F9, Key::F9},
			Mapping{SDL_SCANCODE_F10, Key::F10},
			Mapping{SDL_SCANCODE_F11, Key::F11},
			Mapping{SDL_SCANCODE_F12, Key::F12},
			Mapping{SDL_SCANCODE_MINUS, Key::Minus},
			Mapping{SDL_SCANCODE_EQUALS, Key::Equal},
			Mapping{SDL_SCANCODE_LEFTBRACKET, Key::BracketLeft},
			Mapping{SDL_SCANCODE_RIGHTBRACKET, Key::BracketRight},
			Mapping{SDL_SCANCODE_SEMICOLON, Key::Semicolon},
			Mapping{SDL_SCANCODE_APOSTROPHE, Key::Quote},
			Mapping{SDL_SCANCODE_COMMA, Key::Comma},
			Mapping{SDL_SCANCODE_PERIOD, Key::Period},
			Mapping{SDL_SCANCODE_SLASH, Key::Slash},
			Mapping{SDL_SCANCODE_BACKSLASH, Key::Backslash},
			Mapping{SDL_SCANCODE_GRAVE, Key::Backquote},
		};

	} // namespace

	std::optional<Key> key_of(int scancode) {
		for (const auto& [candidate, key] : KEYS) {
			if (static_cast<int>(candidate) == scancode) {
				return key;
			}
		}
		return std::nullopt;
	}

	std::optional<Button> button_of(std::uint8_t button) {
		switch (button) {
		case SDL_BUTTON_LEFT:
			return Button::Left;
		case SDL_BUTTON_RIGHT:
			return Button::Right;
		case SDL_BUTTON_MIDDLE:
			return Button::Middle;
		case SDL_BUTTON_X1:
			return Button::Back;
		case SDL_BUTTON_X2:
			return Button::Forward;
		default:
			return std::nullopt;
		}
	}

	void apply(Input& input, const SDL_Event& event, double origin_x, double origin_y, const double scale_x,
			   const double scale_y) {
		switch (event.type) {
		case SDL_EVENT_KEY_DOWN:
		case SDL_EVENT_KEY_UP:
			// repeat is deliberately not filtered: a held key already reads as
			// held, and set_key only raises pressed on a transition.
			if (const auto key = key_of(static_cast<int>(event.key.scancode))) {
				input.set_key(*key, event.type == SDL_EVENT_KEY_DOWN);
			}
			break;
		case SDL_EVENT_TEXT_INPUT:
			input.type_text(event.text.text == nullptr ? "" : event.text.text);
			break;
		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_UP:
			if (const auto button = button_of(event.button.button)) {
				input.set_button(*button, event.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
			}
			break;
		case SDL_EVENT_MOUSE_MOTION:
			input.set_cursor((static_cast<double>(event.motion.x) * scale_x) - origin_x,
							 (static_cast<double>(event.motion.y) * scale_y) - origin_y);
			break;
		case SDL_EVENT_MOUSE_WHEEL: {
			// SDL reports wheels in lines on every desktop backend. The pixel
			// conversion remains explicit because it is part of the input
			// contract and because precision backends report fractional lines.
			float lines = lines_of(event.wheel.y, false);
			if (event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) {
				lines = -lines;
			}
			input.add_wheel(lines);
			break;
		}
		case SDL_EVENT_WINDOW_FOCUS_GAINED:
			input.set_focus(true);
			break;
		case SDL_EVENT_WINDOW_FOCUS_LOST:
			input.set_focus(false);
			break;
		case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
			input.set_viewport(static_cast<double>(event.window.data1), static_cast<double>(event.window.data2));
			break;
		default:
			break;
		}
	}

} // namespace colby::runtime::input
