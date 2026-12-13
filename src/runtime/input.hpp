#pragma once

// turning SDL events into Input. the mapping lives on the host side on
// purpose: colby_core knows nothing about SDL, so an SDL upgrade is a change
// to this table and nothing else.

#include "core/abi/input.hpp"

#include <cstdint>
#include <optional>

union SDL_Event;

namespace colby::runtime::input {

	using core::abi::Button;
	using core::abi::Input;
	using core::abi::Key;

	/// how many lines of scroll one screen pixel counts for.
	inline constexpr float PIXELS_PER_LINE = 40.0F;

	/// one scroll delta in lines, whichever unit it arrived in.
	[[nodiscard]] constexpr float lines_of(float amount, bool pixels) {
		return pixels ? amount / PIXELS_PER_LINE : amount;
	}

	/// the colby key an SDL scancode stands for, if colby names it.
	[[nodiscard]] std::optional<Key> key_of(int scancode);

	/// the colby button an SDL mouse button stands for, if colby names it.
	[[nodiscard]] std::optional<Button> button_of(std::uint8_t button);

	/// folds one SDL event into the accumulating input state. events colby
	/// does not care about are ignored.
	///
	/// @param input - the state carried between frames
	/// @param event - the event to fold in
	/// @param origin_x - where the world's picture begins, physical pixels
	/// @param origin_y - the same, vertically
	void apply(Input& input, const SDL_Event& event, double origin_x, double origin_y, double scale_x = 1.0,
			   double scale_y = 1.0);

} // namespace colby::runtime::input
