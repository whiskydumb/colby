#include "runtime/step.hpp"

#include "runtime/digest.hpp"

#include <doctest/doctest.h>

#include <cmath>

namespace colby::runtime::step {

	TEST_CASE("input_edges_are_handed_to_the_first_step_only") {
		core::abi::World world;
		core::abi::Input input;
		input.set_key(core::abi::Key::Space, true);

		int pressed_seen = 0;
		int held_seen = 0;
		Slots slots;
		slots.game_update = [&](core::abi::World& stepped) {
			pressed_seen += stepped.input.pressed(core::abi::Key::Space) ? 1 : 0;
			held_seen += stepped.input.held(core::abi::Key::Space) ? 1 : 0;
		};

		run(world, slots, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);
		run(world, slots, input, core::RATE_DEFAULT, core::STEP_SECONDS * 2.0F, false);

		CHECK(pressed_seen == 1);
		CHECK(held_seen == 2);
		CHECK(world.steps == 2);
		CHECK(std::abs(world.dt - core::RATE_DEFAULT.seconds()) < 1.0e-8F);
	}

	TEST_CASE("edit_mode_stops_gameplay_but_still_drains_input_and_settles") {
		core::abi::World world;
		core::abi::Input input;
		input.set_key(core::abi::Key::W, true);

		bool game_ran = false;
		bool interface_ran = false;
		Slots slots;
		slots.interface_update = [&](core::abi::World&) {
			interface_ran = true;
		};
		slots.game_update = [&](core::abi::World&) {
			game_ran = true;
		};

		run(world, slots, input, core::RATE_DEFAULT, core::STEP_SECONDS, true);

		CHECK(interface_ran);
		CHECK(!game_ran);
		CHECK(world.editing);
		CHECK(!input.pressed(core::abi::Key::W));
		CHECK(world.input.pressed(core::abi::Key::W));
	}

	TEST_CASE("the_console_rate_is_clamped_on_the_way_out") {
		core::abi::cvar::Cvars cvars;
		cvars.saved("sim.rate", core::abi::cvar::Value::integer(60), "");
		CHECK(rate_of(cvars).hz() == 60);
		CHECK(cvars.set("sim.rate", "10000"));
		CHECK(rate_of(cvars).hz() == core::Rate::MAX_HZ);
		CHECK(cvars.set("sim.rate", "0"));
		CHECK(rate_of(cvars).hz() == core::Rate::MIN_HZ);
	}

	TEST_CASE("pay_owes_steps_at_the_current_rate_and_only_once") {
		core::abi::World world;
		core::Clock clock;
		clock.set_rate(core::Rate::from_hz(120));
		world.owed_steps = 2;

		pay(world, clock);

		CHECK(world.owed_steps == 0);
		CHECK(clock.step().has_value());
		CHECK(clock.step().has_value());
		CHECK(!clock.step().has_value());
	}

	TEST_CASE("pay_clamps_a_public_counter_that_gameplay_made_enormous") {
		core::abi::World world;
		core::Clock clock;
		world.owed_steps = UINT32_MAX;
		pay(world, clock);

		std::uint32_t drained = 0;
		while (clock.step().has_value()) {
			++drained;
		}
		CHECK(drained == MAX_STEP);
	}

	TEST_CASE("two_runs_of_the_same_script_have_the_same_digest") {
		const auto events = digest::scripted_events();
		CHECK(digest::run(120, events) == digest::run(120, events));
		CHECK(digest::run(120, events) != digest::run(119, events));
	}

} // namespace colby::runtime::step
