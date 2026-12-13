#include "physics/simulation.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

namespace {
	using colby::core::Quat;
	using colby::core::Vec2;
	using colby::core::Vec3;
	using colby::core::abi::Body;
	using colby::core::abi::BodyId;
	using colby::core::abi::BodyKind;
	using colby::core::abi::Joint;
	using colby::core::abi::JointKind;
	using colby::core::abi::Layers;
	using colby::core::abi::MeshId;
	using colby::core::abi::QUAD_NAME;
	using colby::core::abi::Shape;
	using colby::core::abi::TouchKind;
	using colby::core::abi::TraceInfo;
	using colby::core::abi::Transform;
	using colby::core::abi::World;
	using colby::core::abi::cvar::Value;
	using colby::core::detail::glam_mat4_transform_point3;
	using colby::core::detail::rust_mul_add;
	using colby::physics::PASSES;
	using colby::physics::Simulation;

	[[nodiscard]] World wired(Simulation& simulation) {
		World world;
		world.install_physics(simulation.table());
		return world;
	}

	void settle(World& world, Simulation& simulation, int steps) {
		for (int step = 0; step < steps; ++step) {
			simulation.step(world);
			world.bodies.end_step();
		}
	}

	[[nodiscard]] Vec3 placed(const World& world, BodyId id) {
		return world.bodies.get(id)->transform.position;
	}

	BodyId ground(World& world) {
		return world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(20.0F, 0.5F, 20.0F)),
											   Transform::at(Vec3(0.0F, -0.5F, 0.0F))));
	}

	[[nodiscard]] float sideways(const Vec3& place) {
		return glm::length(Vec2(place.x, place.z));
	}
} // namespace

TEST_CASE("simulation: one force moves a light body further than a heavy one") {
	const auto moved = [](float mass) {
		Simulation simulation;
		World world = wired(simulation);
		const BodyId id = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), mass));
		for (int step = 0; step < 60; ++step) {
			world.bodies.apply_force(id, Vec3(20.0F, 0.0F, 0.0F));
			simulation.step(world);
			world.bodies.end_step();
		}
		return placed(world, id).x;
	};
	CHECK(moved(1.0F) > moved(4.0F) + 1.0F);
}

TEST_CASE("simulation: what pushed a body is spent by the step that felt it") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId id = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F));
	world.bodies.apply_force(id, Vec3(20.0F, 0.0F, 0.0F));
	simulation.step(world);
	CHECK(world.bodies.get(id)->force == Vec3(0.0F));
	CHECK(world.bodies.get(id)->torque == Vec3(0.0F));
	world.bodies.end_step();
	const float once = placed(world, id).x;
	settle(world, simulation, 20);
	CHECK(std::abs(placed(world, id).x - once) < 0.2F);
}

TEST_CASE("simulation: a rope does nothing at all while it is slack") {
	const auto fallen = [](bool roped) {
		Simulation simulation;
		World world = wired(simulation);
		const BodyId hanging =
			world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.9F, 0.0F)), 1.0F));
		if (roped) {
			world.join(Joint::rope(hanging, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F, 5.0F, 0.0F)}, 4.0F));
		}
		settle(world, simulation, 12);
		return placed(world, hanging).y;
	};
	const float free = fallen(false);
	const float slack = fallen(true);
	CHECK(free < 4.89F);
	CHECK(std::abs(slack - free) < 1.0e-5F);
}

TEST_CASE("simulation: breaking a rope lets go") {
	Simulation simulation;
	World world = wired(simulation);
	const Vec3 hook(0.0F, 5.0F, 0.0F);
	const BodyId hanging = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.6F, 0.0F)), 1.0F));
	const auto rope = world.join(Joint::rope(hanging, BodyId::NONE, {Vec3(0.0F), hook}, 2.0F));
	settle(world, simulation, 300);
	const float held = placed(world, hanging).y;
	CHECK(world.joints.despawn(rope));
	settle(world, simulation, 60);
	CHECK(placed(world, hanging).y < held - 0.5F);
}

TEST_CASE("simulation: a weld carries a body that has nothing under it") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId hanging = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.6F, 0.0F)), 1.0F));
	world.join(Joint::weld(hanging, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F, 5.0F, 0.0F)}));
	settle(world, simulation, 300);
	CHECK(placed(world, hanging).y > 4.0F);
	CHECK(std::abs(placed(world, hanging).x) < 0.1F);
	CHECK(std::abs(placed(world, hanging).z) < 0.1F);
}

TEST_CASE("simulation: a soft weld settles rather than going on sagging") {
	const auto sag = [](float stiffness) {
		Simulation simulation;
		World world = wired(simulation);
		const BodyId hanging =
			world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.6F, 0.0F)), 1.0F));
		world.join(Joint::weld(hanging, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F, 5.0F, 0.0F)}).sprung(stiffness, 1.0F));
		settle(world, simulation, 300);
		return 5.0F - placed(world, hanging).y;
	};
	const float soft = sag(2.0F);
	const float rigid = sag(0.0F);
	CHECK(soft > rigid + 0.01F);
	CHECK(soft < 1.0F);
}

TEST_CASE("simulation: a hinge turns about its axis and holds every other way") {
	const auto spun = [](const Vec3& axis) {
		Simulation simulation;
		World world = wired(simulation);
		world.gravity = Vec3(0.0F);
		const BodyId swinging = world.bodies.spawn(
			Body::dynamic(Shape::UNIT, Transform::at(Vec3(1.0F, 0.0F, 0.0F)), 1.0F).moving(Vec3(0.0F), axis * 3.0F));
		world.join(
			Joint::axis_of(swinging, BodyId::NONE, {Vec3(-1.0F, 0.0F, 0.0F), Vec3(0.0F)}, Vec3(0.0F, 1.0F, 0.0F)));
		settle(world, simulation, 90);
		const Quat rotation = world.bodies.get(swinging)->transform.rotation;
		return 2.0F * std::acos(std::min(std::abs(rotation.w), 1.0F));
	};
	CHECK(spun(Vec3(0.0F, 1.0F, 0.0F)) > 0.5F);
	CHECK(spun(Vec3(1.0F, 0.0F, 0.0F)) < 0.1F);
}

TEST_CASE("simulation: a joint holds two bodies apart instead of pushing them apart") {
	const auto overlapped = [](bool collide) {
		Simulation simulation;
		World world = wired(simulation);
		world.gravity = Vec3(0.0F);
		const BodyId left = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F)), 1.0F));
		const BodyId right =
			world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.5F, 0.0F, 0.0F)), 1.0F));
		Joint joint = Joint::weld(left, right, {Vec3(0.0F), Vec3(-0.5F, 0.0F, 0.0F)});
		joint.collide = collide;
		world.join(joint);
		settle(world, simulation, 2);
		const std::size_t touching = simulation.contacts();
		settle(world, simulation, 120);
		return std::pair{glm::distance(placed(world, left), placed(world, right)), touching};
	};
	const auto [held, held_contacts] = overlapped(false);
	const auto [pushed, pushed_contacts] = overlapped(true);
	CHECK(held_contacts == 0);
	CHECK(std::abs(held - 0.5F) < 0.02F);
	CHECK(pushed_contacts > 0);
	CHECK(pushed > 0.8F);
}

TEST_CASE("simulation: a joint pinned to a point in the world excuses nothing") {
	Simulation simulation;
	World world = wired(simulation);
	world.gravity = Vec3(0.0F);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(20.0F, 0.5F, 20.0F)),
									Transform::at(Vec3(0.0F, -0.5F, 0.0F))));
	const BodyId carried = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.2F, 0.0F)), 1.0F));
	world.join(Joint::weld(carried, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F, 0.2F, 0.0F)}));
	settle(world, simulation, 60);
	CHECK(simulation.contacts() > 0);
}

TEST_CASE("simulation: a trigger still notices what a joint holds") {
	Simulation simulation;
	World world = wired(simulation);
	world.gravity = Vec3(0.0F);
	const BodyId volume =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(2.0F)), Transform::at(Vec3(0.0F))));
	world.bodies.get_mut(volume)->sensor = true;
	const BodyId inside = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F)), 1.0F));
	world.join(Joint::weld(inside, volume, {Vec3(0.0F), Vec3(0.0F)}));
	settle(world, simulation, 2);
	bool seen = false;
	for (const BodyId id : world.bodies.inside(volume)) {
		seen = seen || id == inside;
	}
	CHECK(seen);
}

TEST_CASE("simulation: breaking a joint puts the collision between its bodies back") {
	Simulation simulation;
	World world = wired(simulation);
	world.gravity = Vec3(0.0F);
	const BodyId left = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F)), 1.0F));
	const BodyId right = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.5F, 0.0F, 0.0F)), 1.0F));
	const auto joint = world.join(Joint::weld(left, right, {Vec3(0.0F), Vec3(-0.5F, 0.0F, 0.0F)}));
	settle(world, simulation, 30);
	CHECK(simulation.contacts() == 0);
	world.joints.despawn(joint);
	settle(world, simulation, 1);
	CHECK(simulation.contacts() > 0);
}

TEST_CASE("simulation: a prop falls through a sensor and says so") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(20.0F, 0.5F, 20.0F)),
									Transform::at(Vec3(0.0F, -0.5F, 0.0F))));
	const BodyId sensor = world.bodies.spawn(
		Body::create(BodyKind::Static, Shape::cuboid(Vec3(1.0F, 0.5F, 1.0F)), Transform::at(Vec3(0.0F, 2.0F, 0.0F)))
			.sensing());
	const BodyId prop =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.25F), Transform::at(Vec3(0.0F, 4.0F, 0.0F)), 1.0F));
	int began = 0;
	int ended = 0;
	for (int step = 0; step < 240; ++step) {
		simulation.step(world);
		for (const auto& touch : world.bodies.touches()) {
			if (!touch.names(sensor)) {
				continue;
			}
			if (touch.kind == TouchKind::Began) {
				++began;
			} else if (touch.kind == TouchKind::Ended) {
				++ended;
			}
		}
		world.bodies.end_step();
	}
	CHECK(began == 1);
	CHECK(ended == 1);
	CHECK(placed(world, prop).y < 0.4F);
	CHECK(world.bodies.overlaps().empty());
}

TEST_CASE("simulation: a ball joint turns every way a hinge will not") {
	const auto spun = [](JointKind kind, const Vec3& axis) {
		Simulation simulation;
		World world = wired(simulation);
		world.gravity = Vec3(0.0F);
		const BodyId swinging = world.bodies.spawn(
			Body::dynamic(Shape::UNIT, Transform::at(Vec3(1.0F, 0.0F, 0.0F)), 1.0F).moving(Vec3(0.0F), axis * 3.0F));
		Joint joint = Joint::create(kind, swinging, BodyId::NONE, {Vec3(-1.0F, 0.0F, 0.0F), Vec3(0.0F)});
		joint.axis = Vec3(0.0F, 1.0F, 0.0F);
		world.join(joint);
		settle(world, simulation, 90);
		const Quat rotation = world.bodies.get(swinging)->transform.rotation;
		return 2.0F * std::acos(std::min(std::abs(rotation.w), 1.0F));
	};
	for (const Vec3 axis : {Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F)}) {
		CHECK(spun(JointKind::Ball, axis) > 0.5F);
		CHECK(spun(JointKind::Weld, axis) < 0.1F);
	}
	CHECK(spun(JointKind::Axis, Vec3(1.0F, 0.0F, 0.0F)) < 0.1F);
}

TEST_CASE("simulation: a ball joint holds its anchor through a swing a weld would not allow") {
	const auto swung = [](JointKind kind) {
		Simulation simulation;
		World world = wired(simulation);
		const Vec3 hook(0.0F, 5.0F, 0.0F);
		const Vec3 local(-0.5F, 0.0F, 0.0F);
		const BodyId swinging = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(hook - local), 1.0F));
		world.join(Joint::create(kind, swinging, BodyId::NONE, {local, hook}));
		float turned = 0.0F;
		float strayed = 0.0F;
		for (int step = 0; step < 600; ++step) {
			settle(world, simulation, 1);
			const auto now = world.bodies.get(swinging)->transform;
			const Quat rotation = now.rotation;
			turned = std::max(turned, 2.0F * std::acos(std::min(std::abs(rotation.w), 1.0F)));
			strayed = std::max(strayed, glm::distance(glam_mat4_transform_point3(now.matrix(), local), hook));
		}
		return std::pair{turned, strayed};
	};
	const auto [ball_turned, ball_strayed] = swung(JointKind::Ball);
	const auto [weld_turned, weld_strayed] = swung(JointKind::Weld);
	CHECK(ball_strayed < 0.05F);
	CHECK(ball_turned > 2.0F);
	CHECK(weld_turned < 0.1F);
	CHECK(weld_strayed < 0.05F);
}

TEST_CASE("simulation: a chain on ball joints hangs without stretching") {
	Simulation simulation;
	World world = wired(simulation);
	const Vec3 hook(0.0F, 5.0F, 0.0F);
	constexpr float gap = 0.8F;
	const Vec3 half(0.0F, gap / 2.0F, 0.0F);
	std::vector<BodyId> links;
	for (const float index : {0.0F, 1.0F, 2.0F}) {
		const Vec3 at = hook - Vec3(0.0F, rust_mul_add(gap, 0.5F, gap * index), 0.0F);
		const BodyId body = world.bodies.spawn(Body::dynamic(Shape::ball(0.1F), Transform::at(at), 1.0F));
		const BodyId above = links.empty() ? BodyId::NONE : links.back();
		world.join(Joint::ball(body, above, {half, above.is_some() ? -half : hook}));
		links.push_back(body);
	}
	settle(world, simulation, 600);
	std::vector<Vec3> places;
	places.reserve(links.size());
	for (const BodyId id : links) {
		places.push_back(placed(world, id));
	}
	REQUIRE(places.size() == 3);
	CHECK(std::abs(places[0].y - (hook.y - (gap / 2.0F))) < 0.02F);
	for (std::size_t index = 1; index < places.size(); ++index) {
		CHECK(std::abs(glm::distance(places[index - 1], places[index]) - gap) < 0.02F);
	}
}

TEST_CASE("simulation: landing and leaving are both reported") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId ball =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F));
	int began = 0;
	int ended = 0;
	for (int step = 0; step < 300; ++step) {
		simulation.step(world);
		for (const auto& touch : world.bodies.touches()) {
			if (!touch.names(ball)) {
				continue;
			}
			if (touch.kind == TouchKind::Began) {
				++began;
			} else if (touch.kind == TouchKind::Ended) {
				++ended;
			}
		}
		world.bodies.end_step();
	}
	CHECK(began >= 1);
	CHECK(began <= 4);
	CHECK(began - ended == 1);
}

TEST_CASE("simulation: a settled pile does not announce its own collapse") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId lower = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.5F, 0.0F)), 1.0F));
	world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 1.5F, 0.0F)), 1.0F));
	settle(world, simulation, 400);
	int ended = 0;
	for (int step = 0; step < 120; ++step) {
		simulation.step(world);
		for (const auto& touch : world.bodies.touches()) {
			if (touch.kind == TouchKind::Ended) {
				++ended;
			}
		}
		world.bodies.end_step();
	}
	CHECK(world.bodies.get(lower)->sleeping);
	CHECK(ended == 0);
}

TEST_CASE("simulation: a sensor wrapped around a pile leaves it exactly where it was") {
	const auto settled = [](bool sensor) {
		Simulation simulation;
		World world = wired(simulation);
		ground(world);
		const BodyId lower =
			world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.5F, 0.0F)), 1.0F));
		world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 1.5F, 0.0F)), 1.0F));
		if (sensor) {
			world.bodies.spawn(
				Body::create(BodyKind::Static, Shape::cuboid(Vec3(3.0F)), Transform::at(Vec3(0.0F, 1.0F, 0.0F)))
					.sensing());
		}
		settle(world, simulation, 200);
		return placed(world, lower);
	};
	CHECK(settled(true) == settled(false));
}

TEST_CASE("simulation: a sensor is not there as far as a trace is concerned") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId volume =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY).sensing());
	const TraceInfo aim = TraceInfo::ray(Vec3(0.0F, 0.0F, 5.0F), Vec3(0.0F, 0.0F, -5.0F));
	const TraceInfo sweep = TraceInfo::swept(Vec3(0.0F, 0.0F, 5.0F), Vec3(0.0F, 0.0F, -5.0F), Vec3(0.1F));
	CHECK(!world.trace_ray(aim).hit);
	CHECK(!world.trace_box(sweep).hit);
	world.bodies.get_mut(volume)->sensor = false;
	CHECK(world.trace_ray(aim).hit);
	CHECK(world.trace_box(sweep).hit);
}

TEST_CASE("simulation: a static body carried through a static sensor is noticed") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId volume =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY).sensing());
	const BodyId carried =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(4.0F, 0.0F, 0.0F))));
	simulation.step(world);
	world.bodies.end_step();
	CHECK(world.bodies.inside(volume).empty());
	world.bodies.get_mut(carried)->transform.position = Vec3(0.0F);
	simulation.step(world);
	const auto inside = world.bodies.inside(volume);
	REQUIRE(inside.size() == 1);
	CHECK(inside[0] == carried);
	bool began = false;
	for (const auto& touch : world.bodies.touches()) {
		began = began || (touch.kind == TouchKind::Began && touch.names(volume));
	}
	CHECK(began);
}

TEST_CASE("simulation: a trigger hears about a prop deleted inside it") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId volume =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(1.0F)), Transform::IDENTITY).sensing());
	const BodyId prop = world.bodies.spawn(Body::create(BodyKind::Static, Shape::ball(0.25F), Transform::IDENTITY));
	simulation.step(world);
	const auto inside = world.bodies.inside(volume);
	REQUIRE(inside.size() == 1);
	CHECK(inside[0] == prop);
	world.bodies.end_step();
	world.bodies.despawn(prop);
	simulation.step(world);
	bool ended = false;
	for (const auto& touch : world.bodies.touches()) {
		ended = ended || (touch.kind == TouchKind::Ended && touch.names(volume));
	}
	CHECK(ended);
	CHECK(world.bodies.inside(volume).empty());
}

TEST_CASE("simulation: two sensors have nothing to say about each other") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId first = world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY).sensing());
	const BodyId second =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY).sensing());
	simulation.step(world);
	CHECK(world.bodies.touches().empty());
	CHECK(world.bodies.inside(first).empty());
	CHECK(world.bodies.inside(second).empty());
}

TEST_CASE("simulation: a ball dropped on the floor comes to rest on it") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId ball =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 3.0F, 0.0F)), 1.0F));
	settle(world, simulation, 240);
	const Vec3 resting = placed(world, ball);
	CHECK(std::abs(resting.y - 0.5F) < 0.02F);
	CHECK(sideways(resting) < 0.02F);
}

TEST_CASE("simulation: what has come to rest goes to sleep") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId ball =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 1.5F, 0.0F)), 1.0F));
	settle(world, simulation, 240);
	CHECK(world.bodies.get(ball)->sleeping);
}

TEST_CASE("simulation: a box dropped flat lands flat") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId brick = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F));
	settle(world, simulation, 240);
	const auto body = *world.bodies.get(brick);
	CHECK(std::abs(body.transform.position.y - 0.5F) < 0.02F);
	const float angle = 2.0F * std::acos(std::min(std::abs(body.transform.rotation.w), 1.0F));
	CHECK(angle < 0.05F);
}

TEST_CASE("simulation: a stack of three boxes stays a stack") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	std::vector<BodyId> stack;
	for (std::uint32_t level = 0; level < 3; ++level) {
		const float height = rust_mul_add(static_cast<float>(level), 1.02F, 0.5F);
		stack.push_back(world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, height, 0.0F)), 1.0F)));
	}
	settle(world, simulation, 360);
	for (std::size_t level = 0; level < stack.size(); ++level) {
		const float wanted = 0.5F + static_cast<float>(level);
		const Vec3 found = placed(world, stack[level]);
		CHECK(std::abs(found.y - wanted) < 0.05F);
		CHECK(sideways(found) < 0.08F);
		CHECK(world.bodies.get(stack[level])->sleeping);
	}
}

TEST_CASE("simulation: a pile settles even beside something that is already asleep") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId quiet =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(6.0F, 0.5F, 0.0F)), 1.0F));
	std::vector<BodyId> stack;
	for (std::uint32_t level = 0; level < 3; ++level) {
		Transform transform = Transform::at(Vec3(0.0F, rust_mul_add(static_cast<float>(level), 0.9F, 0.5F), 0.0F));
		transform.set_scale(0.62F);
		stack.push_back(world.bodies.spawn(Body::dynamic(Shape::UNIT, transform, 1.0F)));
	}
	settle(world, simulation, 600);
	CHECK(world.bodies.get(quiet)->sleeping);
	for (const BodyId id : stack) {
		const auto body = *world.bodies.get(id);
		CHECK(body.sleeping);
		CHECK(sideways(body.transform.position) < 0.08F);
	}
}

TEST_CASE("simulation: a taller stack of smaller boxes stays a stack") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	std::vector<BodyId> stack;
	for (std::uint32_t level = 0; level < 8; ++level) {
		Transform transform = Transform::at(Vec3(0.0F, rust_mul_add(static_cast<float>(level), 0.62F, 0.31F), 0.0F));
		transform.set_scale(0.62F);
		stack.push_back(world.bodies.spawn(Body::dynamic(Shape::UNIT, transform, 1.0F)));
	}
	settle(world, simulation, 900);
	for (std::size_t level = 0; level < stack.size(); ++level) {
		const auto body = *world.bodies.get(stack[level]);
		const float wanted = rust_mul_add(static_cast<float>(level), 0.62F, 0.31F);
		CHECK(std::abs(body.transform.position.y - wanted) < 0.06F);
		CHECK(sideways(body.transform.position) < 0.15F);
		CHECK(body.sleeping);
	}
}

TEST_CASE("simulation: a tall pile settles on four passes") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	world.cvars.var(PASSES, Value::number(4.0F), "how hard the solver tries, for this test only");
	std::vector<BodyId> stack;
	for (std::uint32_t level = 0; level < 8; ++level) {
		Transform transform = Transform::at(Vec3(0.0F, rust_mul_add(static_cast<float>(level), 0.62F, 0.31F), 0.0F));
		transform.set_scale(0.62F);
		stack.push_back(world.bodies.spawn(Body::dynamic(Shape::UNIT, transform, 1.0F)));
	}
	settle(world, simulation, 900);
	for (std::size_t level = 0; level < stack.size(); ++level) {
		const Vec3 found = placed(world, stack[level]);
		const float wanted = rust_mul_add(static_cast<float>(level), 0.62F, 0.31F);
		CHECK(std::abs(found.y - wanted) < 0.06F);
		CHECK(sideways(found) < 0.15F);
	}
}

TEST_CASE("simulation: each triangle of a mesh is a contact of its own") {
	Simulation simulation;
	World world = wired(simulation);
	Transform mesh_transform = Transform::IDENTITY;
	mesh_transform.scale = Vec3(4.0F, 1.0F, 4.0F);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::mesh_shape(world.meshes.find(QUAD_NAME)), mesh_transform));
	const BodyId brick = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.9F, 0.0F)), 1.0F));
	settle(world, simulation, 300);
	const Vec3 resting = placed(world, brick);
	CHECK(std::abs(resting.y - 0.5F) < 0.03F);
	CHECK(sideways(resting) < 0.05F);
}

TEST_CASE("simulation: nothing falls through a collision mesh") {
	Simulation simulation;
	World world = wired(simulation);
	Transform mesh_transform = Transform::IDENTITY;
	mesh_transform.scale = Vec3(20.0F, 1.0F, 20.0F);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::mesh_shape(world.meshes.find(QUAD_NAME)), mesh_transform));
	const BodyId ball =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 3.0F, 0.0F)), 1.0F));
	settle(world, simulation, 240);
	CHECK(std::abs(placed(world, ball).y - 0.5F) < 0.03F);
}

TEST_CASE("simulation: a static body ignores gravity however long it is left") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId post =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(0.0F, 6.0F, 0.0F))));
	settle(world, simulation, 120);
	CHECK(std::abs(placed(world, post).y - 6.0F) < 1.0e-4F);
}

TEST_CASE("simulation: gravity is the world's and a game can turn it off") {
	Simulation simulation;
	World world = wired(simulation);
	world.gravity = Vec3(0.0F);
	const BodyId floating =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 6.0F, 0.0F)), 1.0F));
	settle(world, simulation, 120);
	CHECK(std::abs(placed(world, floating).y - 6.0F) < 1.0e-3F);
}

TEST_CASE("simulation: a bouncy ball comes back up and a dead one does not") {
	const auto peak = [](float restitution) {
		Simulation simulation;
		World world = wired(simulation);
		ground(world);
		Body ball = Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 4.0F, 0.0F)), 1.0F);
		ball.restitution = restitution;
		const BodyId id = world.bodies.spawn(ball);
		bool landed = false;
		float after = 0.0F;
		for (int step = 0; step < 180; ++step) {
			simulation.step(world);
			const float height = placed(world, id).y;
			landed = landed || height < 0.7F;
			after = std::max(after, height * static_cast<float>(landed));
			world.bodies.end_step();
		}
		return after;
	};
	CHECK(peak(0.8F) > 1.5F);
	CHECK(peak(0.0F) < 0.7F);
}

TEST_CASE("simulation: something landing on a sleeping pile wakes it") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId lower = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.5F, 0.0F)), 1.0F));
	settle(world, simulation, 180);
	REQUIRE(world.bodies.get(lower)->sleeping);
	world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.0F, 0.0F)), 1.0F));
	settle(world, simulation, 60);
	CHECK(!world.bodies.get(lower)->sleeping);
}

TEST_CASE("simulation: something fast does not pass through a wall") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(
		Body::create(BodyKind::Static, Shape::cuboid(Vec3(0.5F, 4.0F, 4.0F)), Transform::at(Vec3(0.0F))));
	const BodyId bullet =
		world.bodies.spawn(Body::dynamic(Shape::cuboid(Vec3(0.1F)), Transform::at(Vec3(-4.0F, 0.0F, 0.0F)), 1.0F)
							   .moving(Vec3(300.0F, 0.0F, 0.0F), Vec3(0.0F)));
	settle(world, simulation, 3);
	CHECK(placed(world, bullet).x < -0.5F);
}

TEST_CASE("simulation: a body falls through ground it does not share a layer with") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(
		Body::create(BodyKind::Static, Shape::cuboid(Vec3(20.0F, 0.5F, 20.0F)), Transform::at(Vec3(0.0F, -0.5F, 0.0F)))
			.layered(Layers::single(1)));
	const BodyId prop = world.bodies.spawn(
		Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F).layered(Layers::single(2)));
	settle(world, simulation, 60);
	CHECK(placed(world, prop).y < 0.5F);
}

TEST_CASE("simulation: a static body follows the entity it is bolted to") {
	Simulation simulation;
	World world = wired(simulation);
	const auto entity = world.entities.spawn_at(Transform::at(Vec3(1.0F, 2.0F, 3.0F)));
	const BodyId body =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY).driving(entity));
	*world.entities.transform_mut(entity) = Transform::at(Vec3(4.0F, 5.0F, 6.0F));
	simulation.step(world);
	CHECK(placed(world, body) == Vec3(4.0F, 5.0F, 6.0F));
}

TEST_CASE("simulation: a dynamic body writes the entity rather than reading it") {
	Simulation simulation;
	World world = wired(simulation);
	const auto entity = world.entities.spawn_at(Transform::at(Vec3(0.0F, 2.0F, 0.0F)));
	const BodyId body =
		world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F).driving(entity));
	settle(world, simulation, 10);
	const auto transform = world.entities.placed(entity);
	if (!transform.has_value()) {
		FAIL("the entity is still placed");
		return;
	}
	const auto written = transform.value();
	CHECK(written.position.y < 2.0F);
	CHECK(std::abs(written.position.y - placed(world, body).y) < 1.0e-5F);
}

TEST_CASE("simulation: a weightless body does not fall and is still pushed") {
	Simulation simulation;
	World world = wired(simulation);
	Body floating = Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F);
	floating.weightless = true;
	const BodyId id = world.bodies.spawn(floating);
	for (int step = 0; step < 30; ++step) {
		world.bodies.apply_force(id, Vec3(10.0F, 0.0F, 0.0F));
		simulation.step(world);
		world.bodies.end_step();
	}
	CHECK(std::abs(placed(world, id).y - 2.0F) < 0.01F);
	CHECK(placed(world, id).x > 0.1F);
}
