#include "runtime/step.hpp"

#include "physics/simulation.hpp"

#include <algorithm>

#include <cstdint>

namespace colby::runtime::step {

	namespace {

		void call(const std::optional<Action>& action, core::abi::World& world) {
			if (action) {
				(*action)(world);
			}
		}

		void call(const std::optional<TimedAction>& action, core::abi::World& world, float value) {
			if (action) {
				(*action)(world, value);
			}
		}

	} // namespace

	core::Rate rate_of(const core::abi::cvar::Cvars& cvars) {
		const auto fallback = static_cast<std::int64_t>(core::RATE_DEFAULT.hz());
		const std::int64_t asked = cvars.integer("sim.rate").value_or(fallback);
		const std::int64_t clamped = std::clamp(asked, static_cast<std::int64_t>(core::Rate::MIN_HZ),
												static_cast<std::int64_t>(core::Rate::MAX_HZ));
		return core::Rate::from_hz(static_cast<std::uint16_t>(clamped));
	}

	void pay(core::abi::World& world, core::Clock& clock) {
		const std::uint32_t owed = std::min(world.owed_steps, static_cast<std::uint32_t>(MAX_STEP));
		world.owed_steps = 0;
		if (owed != 0) {
			clock.owe(clock.rate().step() * owed);
		}
	}

	void run(core::abi::World& world, const Slots& slots, physics::Simulation& simulation, core::abi::Input& input,
			 core::Rate rate, float time, bool editing) {
		// the present becomes the past before the game touches anything.
		world.advance();

		world.time = time;
		world.dt = rate.seconds();
		world.steps = world.steps == UINT64_MAX ? UINT64_MAX : world.steps + 1;
		world.editing = editing;

		// debug geometry and playheads are outside the edit guard: time goes
		// on while a world is being edited. the sweep is at the top because
		// frames drawn before the next step still need this step's marks.
		world.debug.begin_step(time);
		call(slots.audio_advance, world, world.dt);

		// hand the accumulated input over, then clear the parts that describe
		// one step only. a second step in this frame sees levels, not edges.
		world.input = input;
		input.end_step();

		call(slots.interface_update, world);
		call(slots.scripts_interface, world);

		// terrain, strewing and navigation are derived world state and stay
		// outside the guard when their subsystems appear.
		call(slots.terrain_sync, world);
		call(slots.strew_sync, world);
		call(slots.nav_sync, world);

		if (!editing) {
			call(slots.net_arrive, world);
			simulation.step(world);
			call(slots.sparks_step, world);
			call(slots.game_update, world);
			call(slots.scripts_gameplay, world);
			if (world.peer.is_host()) {
				call(slots.commands_settle, world);
			}
		}

		world.settle();
		call(slots.ui_end_step, world);
		world.bodies.end_step();
		call(slots.audio_publish, world);
	}

} // namespace colby::runtime::step
