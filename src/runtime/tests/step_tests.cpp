#include "runtime/step.hpp"

#include "physics/simulation.hpp"
#include "runtime/digest.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace colby::runtime::step {

	namespace {

		/// a world wired the way the runtime wires it: the simulation is boxed
		/// first, never moved, and the world's query table is installed once.
		struct Wired {
			std::unique_ptr<physics::Simulation> simulation = std::make_unique<physics::Simulation>();
			core::abi::World world;

			Wired() {
				world.install_physics(simulation->table());
			}
		};

	} // namespace

	TEST_CASE("input_edges_are_handed_to_the_first_step_only") {
		Wired wired;
		core::abi::World& world = wired.world;
		core::abi::Input input;
		input.set_key(core::abi::Key::Space, true);

		int pressed_seen = 0;
		int held_seen = 0;
		Slots slots;
		slots.game_update = [&](core::abi::World& stepped) {
			pressed_seen += stepped.input.pressed(core::abi::Key::Space) ? 1 : 0;
			held_seen += stepped.input.held(core::abi::Key::Space) ? 1 : 0;
		};

		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS * 2.0F, false);

		CHECK(pressed_seen == 1);
		CHECK(held_seen == 2);
		CHECK(world.steps == 2);
		CHECK(std::abs(world.dt - core::RATE_DEFAULT.seconds()) < 1.0e-8F);
	}

	TEST_CASE("edit_mode_stops_gameplay_but_still_drains_input_and_settles") {
		Wired wired;
		core::abi::World& world = wired.world;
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

		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, true);

		CHECK(interface_ran);
		CHECK(!game_ran);
		CHECK(world.editing);
		CHECK(!input.pressed(core::abi::Key::W));
		CHECK(world.input.pressed(core::abi::Key::W));
	}

	TEST_CASE("physics_touch_edges_are_handed_to_the_first_step_only") {
		Wired wired;
		core::abi::World& world = wired.world;
		core::abi::Input input;
		const core::abi::BodyId one = core::abi::BodyId::at(1, 1);
		const core::abi::BodyId two = core::abi::BodyId::at(2, 1);
		world.bodies.touched(core::abi::Touch{
			.first = one,
			.second = two,
			.kind = core::abi::TouchKind::Began,
			.point = core::Vec3(0.0F),
			.normal = core::Vec3(0.0F),
		});

		int touches_seen = 0;
		Slots slots;
		slots.game_update = [&](core::abi::World& stepped) {
			touches_seen += static_cast<int>(stepped.bodies.touches().size());
		};

		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS * 2.0F, false);

		CHECK(touches_seen == 1);
	}

	TEST_CASE("a_static_body_follows_the_entity_it_is_bolted_to_inside_the_fixed_step") {
		Wired wired;
		core::abi::World& world = wired.world;
		const core::abi::EntityId entity =
			world.entities.spawn_at(core::abi::Transform::at(core::Vec3(0.0F, 2.0F, 0.0F)));
		const core::abi::BodyId body = world.attach_body(entity, core::abi::BodyKind::Static, core::abi::Shape::UNIT);
		REQUIRE(body.is_some());
		REQUIRE(world.entities.set_placed(entity, core::abi::Transform::at(core::Vec3(1.0F, 3.0F, 0.0F))));

		core::abi::Input input;
		const Slots slots;
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);

		const core::abi::Body* stepped = world.bodies.get(body);
		REQUIRE(stepped != nullptr);
		CHECK(stepped->transform.position == core::Vec3(1.0F, 3.0F, 0.0F));
	}

	TEST_CASE("a_dynamic_body_writes_the_entity_back_before_gameplay_inside_the_fixed_step") {
		Wired wired;
		core::abi::World& world = wired.world;
		const core::abi::EntityId entity =
			world.entities.spawn_at(core::abi::Transform::at(core::Vec3(0.0F, 4.0F, 0.0F)));
		const core::abi::BodyId body = world.attach_body(entity, core::abi::BodyKind::Dynamic, core::abi::Shape::UNIT);
		REQUIRE(body.is_some());

		bool game_saw_writeback = false;
		Slots slots;
		slots.game_update = [&](core::abi::World& stepped_world) {
			const core::abi::Body* stepped_body = stepped_world.bodies.get(body);
			const std::optional<core::abi::Transform> placed = stepped_world.entities.placed(entity);
			game_saw_writeback = stepped_body != nullptr && placed.has_value() && placed->position.y < 4.0F &&
								 placed->position.y == stepped_body->transform.position.y;
		};

		core::abi::Input input;
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);

		REQUIRE(game_saw_writeback);
		const core::abi::Body* stepped_body = world.bodies.get(body);
		const std::optional<core::abi::Transform> placed = world.entities.placed(entity);
		REQUIRE(stepped_body != nullptr);
		REQUIRE(placed.has_value());
		const core::abi::Transform placed_transform = placed.value_or(core::abi::Transform::IDENTITY);
		CHECK(placed_transform.position.y < 4.0F);
		CHECK(placed_transform.position.y == stepped_body->transform.position.y);
	}

	TEST_CASE("debug_geometry_is_swept_at_the_top_of_the_step_even_while_editing") {
		Wired wired;
		core::abi::World& world = wired.world;
		world.debug.line(core::Vec3(0.0F), core::Vec3(1.0F, 0.0F, 0.0F), core::abi::debug::RED);
		REQUIRE(!world.debug.is_empty());

		core::abi::Input input;
		const Slots slots;
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, true);

		CHECK(world.debug.is_empty());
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

	TEST_CASE("terrain_strew_and_sparks_are_driven_in_the_rust_step_order") {
		Wired wired;
		core::abi::World& world = wired.world;
		core::abi::Input input;
		std::vector<std::string> order;
		Slots slots;
		slots.interface_update = [&](core::abi::World&) {
			order.emplace_back("interface");
		};
		slots.terrain_sync = [&](core::abi::World&) {
			order.emplace_back("terrain");
		};
		slots.strew_sync = [&](core::abi::World&) {
			order.emplace_back("strew");
		};
		slots.nav_sync = [&](core::abi::World&) {
			order.emplace_back("nav");
		};
		slots.net_arrive = [&](core::abi::World&) {
			order.emplace_back("net");
		};
		slots.sparks_step = [&](core::abi::World&) {
			order.emplace_back("sparks");
		};
		slots.game_update = [&](core::abi::World&) {
			order.emplace_back("game");
		};

		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);
		CHECK(order == std::vector<std::string>{"interface", "terrain", "strew", "nav", "net", "sparks", "game"});

		order.clear();
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS * 2.0F, true);
		CHECK(order == std::vector<std::string>{"interface", "terrain", "strew", "nav"});
	}

	TEST_CASE("sparks_see_the_physics_writeback_before_gameplay") {
		Wired wired;
		core::abi::World& world = wired.world;
		const core::abi::EntityId entity =
			world.entities.spawn_at(core::abi::Transform::at(core::Vec3(0.0F, 4.0F, 0.0F)));
		const core::abi::BodyId body = world.attach_body(entity, core::abi::BodyKind::Dynamic, core::abi::Shape::UNIT);
		REQUIRE(body.is_some());
		bool sparks_saw_writeback = false;
		Slots slots;
		slots.sparks_step = [&](core::abi::World& stepped) {
			const auto placed = stepped.entities.placed(entity);
			sparks_saw_writeback = placed.has_value() && placed->position.y < 4.0F;
		};

		core::abi::Input input;
		run(world, slots, *wired.simulation, input, core::RATE_DEFAULT, core::STEP_SECONDS, false);
		CHECK(sparks_saw_writeback);
	}

	TEST_CASE("two_runs_of_the_same_script_have_the_same_digest") {
		const auto events = digest::scripted_events();
		CHECK(digest::run(120, events) == digest::run(120, events));
		CHECK(digest::run(120, events) != digest::run(119, events));
	}

} // namespace colby::runtime::step
