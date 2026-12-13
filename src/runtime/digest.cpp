#include "runtime/digest.hpp"

#include "core/abi/world.hpp"
#include "physics/simulation.hpp"
#include "runtime/step.hpp"

#include <bit>
#include <cstring>
#include <memory>
#include <optional>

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

		void hash_vec3(std::uint64_t& hash, const core::Vec3& value) {
			hash_float(hash, value.x);
			hash_float(hash, value.y);
			hash_float(hash, value.z);
		}

		void hash_quat(std::uint64_t& hash, const core::Quat& value) {
			hash_float(hash, value.x);
			hash_float(hash, value.y);
			hash_float(hash, value.z);
			hash_float(hash, value.w);
		}

		void hash_transform(std::uint64_t& hash, const core::abi::Transform& transform) {
			hash_vec3(hash, transform.position);
			hash_quat(hash, transform.rotation);
			hash_vec3(hash, transform.scale);
		}

		void hash_flag(std::uint64_t& hash, bool value) {
			const std::uint8_t byte = value ? 1U : 0U;
			hash_plain(hash, byte);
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

	void hash_physics(std::uint64_t& hash, const core::abi::World& world) {
		hash_float(hash, world.dt);
		hash_vec3(hash, world.gravity);
		hash_plain(hash, world.contacts);
		hash_plain(hash, static_cast<std::uint64_t>(world.bodies.size()));

		for (const auto [id, body] : world.bodies.iter()) {
			hash_plain(hash, id.index());
			hash_plain(hash, id.generation());
			hash_plain(hash, static_cast<std::uint32_t>(body->kind));
			hash_plain(hash, static_cast<std::uint32_t>(body->shape.kind));
			hash_transform(hash, body->transform);
			hash_vec3(hash, body->velocity);
			hash_vec3(hash, body->angular);
			hash_float(hash, body->mass);
			hash_float(hash, body->restitution);
			hash_float(hash, body->friction);
			hash_flag(hash, body->sensor);
			hash_flag(hash, body->sleeping);

			const std::optional<core::abi::Transform> placed = world.entities.placed(body->entity);
			hash_flag(hash, placed.has_value());
			if (placed.has_value()) {
				hash_transform(hash, *placed);
			}
		}
	}

	std::uint64_t run(std::uint64_t steps, const std::vector<Event>& events) {
		// as in the windowed runtime: boxed before the world, installed once,
		// and never moved while the world's query table can point at it.
		std::unique_ptr<physics::Simulation> const simulation = std::make_unique<physics::Simulation>();
		core::abi::World world;
		world.install_physics(simulation->table());

		// a falling dynamic body over a floor is part of the fixed transcript:
		// broad/narrow phase, integration, contact solving, sleep and entity
		// writeback all participate in every digest rather than in a side test.
		world.bodies.spawn(core::abi::Body::create(core::abi::BodyKind::Static,
												   core::abi::Shape::cuboid(core::Vec3(4.0F, 0.5F, 4.0F)),
												   core::abi::Transform::at(core::Vec3(0.0F))));
		const core::abi::EntityId entity =
			world.entities.spawn_at(core::abi::Transform::at(core::Vec3(0.0F, 4.0F, 0.0F)));
		static_cast<void>(world.attach_body(entity, core::abi::BodyKind::Dynamic, core::abi::Shape::UNIT));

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
			step::run(world, slots, *simulation, input, core::RATE_DEFAULT, time, false);
			hash_input(hash, world.input);
			hash_physics(hash, world);
			hash_plain(hash, world.steps);
		}

		return hash;
	}

} // namespace colby::runtime::digest
