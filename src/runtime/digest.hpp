#pragma once

// deterministic input/step digests for --steps. the hash is over explicit bit
// patterns rather than object memory, so padding bytes can never participate.

#include "core/abi/input.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace colby::runtime::digest {

	/// one scripted input event, applied just before the numbered step.
	struct Event {
		enum class Kind : std::uint8_t {
			key,
			button,
			cursor,
			wheel,
			focus,
			viewport,
			text,
		};

		std::uint64_t step = 0;
		Kind kind = Kind::key;
		core::abi::Key key = core::abi::Key::A;
		core::abi::Button button = core::abi::Button::Left;
		bool down = false;
		float x = 0.0F;
		float y = 0.0F;
		std::string_view text;
	};

	/// the fixed script --steps exercises. it covers key edges, buttons,
	/// cursor motion, wheel, text and focus loss without depending on a person.
	[[nodiscard]] std::vector<Event> scripted_events();

	/// folds one input state into a running fnv-1a digest.
	void hash_input(std::uint64_t& hash, const core::abi::Input& input);

	/// runs the script through the real step body and returns the final digest.
	[[nodiscard]] std::uint64_t run(std::uint64_t steps, const std::vector<Event>& events);

} // namespace colby::runtime::digest
