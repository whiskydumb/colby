#include "runtime/digest.hpp"

#include "core/abi/world.hpp"
#include "runtime/step.hpp"

#include <bit>
#include <cstring>

namespace colby::runtime::digest {

	namespace {

		constexpr std::uint64_t FNV_OFFSET = 14695981039346656037ULL;
		constexpr std::uint64_t FNV_PRIME = 1099511628211ULL;

		void hash_bytes(std::uint64_t& hash, const void* bytes, std::size_t size) {
			const auto* first = static_cast<const std::uint8_t*>(bytes);
			for (std::size_t at = 0; at < size; ++at) {
				hash ^= first[at];
				hash *= FNV_PRIME;
			}
		}

		template <class T>
		void hash_plain(std::uint64_t& hash, const T& value) {
			hash_bytes(hash, &value, sizeof(value));
		}

		void hash_float(std::uint64_t& hash, float value) {
			const auto bits = std::bit_cast<std::uint32_t>(value);
			hash_plain(hash, bits);
		}

		void apply(core::abi::Input& input, const Event& event) {
			switch (event.kind) {
			case Event::Kind::key:
				input.set_key(event.key, event.down);
				break;
			case Event::Kind::button:
				input.set_button(event.button, event.down);
				break;
			case Event::Kind::cursor:
				input.set_cursor(event.x, event.y);
				break;
			case Event::Kind::wheel:
				input.add_wheel(event.x);
				break;
			case Event::Kind::focus:
				input.set_focus(event.down);
				break;
			case Event::Kind::viewport:
				input.set_viewport(event.x, event.y);
				break;
			case Event::Kind::text:
				input.type_text(event.text);
				break;
			}
		}

	} // namespace

	std::vector<Event> scripted_events() {
		return {
			{.step = 0, .kind = Event::Kind::viewport, .x = 1280.0F, .y = 720.0F, .text = {}},
			{.step = 1, .kind = Event::Kind::key, .key = core::abi::Key::W, .down = true, .text = {}},
			{.step = 2, .kind = Event::Kind::cursor, .x = 400.0F, .y = 300.0F, .text = {}},
			{.step = 3, .kind = Event::Kind::button, .button = core::abi::Button::Right, .down = true, .text = {}},
			{.step = 4, .kind = Event::Kind::cursor, .x = 424.0F, .y = 291.0F, .text = {}},
			{.step = 5, .kind = Event::Kind::wheel, .x = -2.0F, .text = {}},
			{.step = 6, .kind = Event::Kind::text, .text = "abc"},
			{.step = 7, .kind = Event::Kind::key, .key = core::abi::Key::W, .down = false, .text = {}},
			{.step = 8, .kind = Event::Kind::focus, .down = false, .text = {}},
			{.step = 9, .kind = Event::Kind::focus, .down = true, .text = {}},
		};
	}

	void hash_input(std::uint64_t& hash, const core::abi::Input& input) {
		for (const float value : input.viewport) {
			hash_float(hash, value);
		}
		for (const float value : input.cursor) {
			hash_float(hash, value);
		}
		for (const float value : input.cursor_clip) {
			hash_float(hash, value);
		}
		for (const float value : input.cursor_delta) {
			hash_float(hash, value);
		}
		hash_float(hash, input.wheel);
		hash_plain(hash, input.buttons);
		hash_plain(hash, input.buttons_pressed);
		hash_plain(hash, input.buttons_released);
		for (const std::uint64_t word : input.keys) {
			hash_plain(hash, word);
		}
		for (const std::uint64_t word : input.keys_pressed) {
			hash_plain(hash, word);
		}
		for (const std::uint64_t word : input.keys_released) {
			hash_plain(hash, word);
		}
		const std::uint8_t focused = input.focused ? 1U : 0U;
		hash_plain(hash, focused);
		const std::string_view typed = input.typed();
		const std::uint64_t length = typed.size();
		hash_plain(hash, length);
		if (!typed.empty()) {
			hash_bytes(hash, typed.data(), typed.size());
		}
	}

	std::uint64_t run(std::uint64_t steps, const std::vector<Event>& events) {
		core::abi::World world;
		core::abi::Input input;
		const step::Slots slots;
		std::uint64_t hash = FNV_OFFSET;
		std::size_t next_event = 0;

		for (std::uint64_t index = 0; index < steps; ++index) {
			while (next_event < events.size() && events[next_event].step <= index) {
				apply(input, events[next_event]);
				++next_event;
			}

			const float time = static_cast<float>(index + 1) * core::STEP_SECONDS;
			step::run(world, slots, input, core::RATE_DEFAULT, time, false);
			hash_input(hash, world.input);
			hash_plain(hash, world.steps);
		}

		return hash;
	}

} // namespace colby::runtime::digest
