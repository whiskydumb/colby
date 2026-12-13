#pragma once

// one simulation step, wherever it is driven from. the window paces these off
// a Clock; --steps runs a fixed number as fast as the machine will go. what is
// shared is this body and not the clock, which is what makes the digest mode
// deterministic by construction rather than by care.

#include "core/abi/input.hpp"
#include "core/abi/world.hpp"
#include "core/time.hpp"

#include <cstdint>
#include <functional>
#include <optional>

namespace colby::physics {
	class Simulation;
}

namespace colby::runtime::step {

	/// the most sim.step may ask for, and the clamp pay applies again because
	/// World::owed_steps is public.
	inline constexpr std::int64_t MAX_STEP = 240;

	using Action = std::function<void(core::abi::World&)>;
	using TimedAction = std::function<void(core::abi::World&, float)>;

	/// optional subsystem slots, in the order the rust step drives them.
	///
	/// absent is the normal state in this step of the port. the slots make that
	/// explicit without letting a subsystem's absence change the ordering of
	/// the parts that do exist.
	struct Slots {
		std::optional<TimedAction> audio_advance;
		std::optional<Action> interface_update;
		std::optional<Action> scripts_interface;
		std::optional<Action> terrain_sync;
		std::optional<Action> strew_sync;
		std::optional<Action> nav_sync;
		std::optional<Action> net_arrive;
		std::optional<Action> sparks_step;
		std::optional<Action> game_update;
		std::optional<Action> scripts_gameplay;
		std::optional<Action> commands_settle;
		std::optional<Action> ui_end_step;
		std::optional<Action> audio_publish;
	};

	/// what the console says the simulation rate is, clamped on the way out.
	[[nodiscard]] core::Rate rate_of(const core::abi::cvar::Cvars& cvars);

	/// hands the clock whatever the console asked for on top of real time.
	void pay(core::abi::World& world, core::Clock& clock);

	/// advances the world by exactly one simulation step.
	///
	/// @param world - the host state the game reads and writes
	/// @param slots - the subsystems this step drives, where present
	/// @param simulation - the physics, advanced here and queried by the game
	/// @param input - everything that arrived since the previous step
	/// @param rate - how long this step is
	/// @param time - the simulated time this step ends at, in seconds
	/// @param editing - whether the world is being edited rather than played
	void run(core::abi::World& world, const Slots& slots, physics::Simulation& simulation, core::abi::Input& input,
			 core::Rate rate, float time, bool editing);

} // namespace colby::runtime::step
