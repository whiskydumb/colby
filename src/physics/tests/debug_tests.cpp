#include "physics/debug.hpp"

#include "core/abi/world.hpp"
#include "physics/simulation.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace colby::physics::debug {

	namespace {

		using core::Vec2;
		using core::Vec3;
		using core::abi::Body;
		using core::abi::BodyId;
		using core::abi::BodyKind;
		using core::abi::Joint;
		using core::abi::JointKind;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::MeshVertex;
		using core::abi::Shape;
		using core::abi::Transform;
		using core::abi::Water;
		using core::abi::World;

		/// a world with the named variables turned on.
		[[nodiscard]] World asking(std::initializer_list<const char*> names) {
			World world;
			for (const char* name : names) {
				world.cvars.var(name, core::abi::cvar::Value::boolean(true), "");
			}
			return world;
		}

		[[nodiscard]] bool close(const Vec3& one, const Vec3& two, float tolerance = 1.0e-4F) {
			return core::detail::glam_distance(one, two) <= tolerance;
		}

	} // namespace

	TEST_CASE("physics debug: nothing is drawn until a variable is turned on") {
		World world;
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY));
		const Simulation simulation;

		draw(world, simulation);

		CHECK(world.debug.is_empty());
	}

	TEST_CASE("physics debug: a box body is outlined where it stands") {
		World world = asking({SHAPES});
		world.bodies.spawn(
			Body::create(BodyKind::Static, Shape::cuboid(Vec3(0.5F)), Transform::at(Vec3(4.0F, 0.0F, 0.0F))));
		const Simulation simulation;

		draw(world, simulation);

		const std::span<const core::abi::debug::Line> lines = world.debug.lines();
		REQUIRE(lines.size() == 12);
		for (const core::abi::debug::Line& line : lines) {
			for (const Vec3& end : {line.from, line.to}) {
				CHECK(std::abs(end.x - 4.0F) <= 0.5F + 1.0e-4F);
			}
		}
	}

	TEST_CASE("physics debug: a mesh body is outlined triangle by triangle where it stands") {
		World world = asking({SHAPES});
		MeshData triangle;
		triangle.vertices = {
			MeshVertex(Vec3(0.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F, 0.0F)),
			MeshVertex(Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(1.0F, 0.0F)),
			MeshVertex(Vec3(0.0F, 0.0F, 1.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F, 1.0F)),
		};
		triangle.indices = {0, 1, 2};
		const MeshId mesh = world.meshes.insert("debug triangle", std::move(triangle));
		world.bodies.spawn(
			Body::create(BodyKind::Static, Shape::mesh_shape(mesh), Transform::at(Vec3(2.0F, 0.0F, 0.0F))));

		Simulation simulation;
		simulation.prepare(world);
		draw(world, simulation);

		const std::span<const core::abi::debug::Line> lines = world.debug.lines();
		REQUIRE(lines.size() == 3);
		CHECK(close(lines[0].from, Vec3(2.0F, 0.0F, 0.0F)));
		CHECK(close(lines[0].to, Vec3(3.0F, 0.0F, 0.0F)));
		CHECK(close(lines[1].to, Vec3(2.0F, 0.0F, 1.0F)));
		CHECK(close(lines[2].from, Vec3(2.0F, 0.0F, 1.0F)));
		CHECK(close(lines[2].to, Vec3(2.0F, 0.0F, 0.0F)));
	}

	TEST_CASE("physics debug: a fluid is outlined and its waterline is hatched at the top") {
		World world = asking({WATER});
		Body pool = Body::create(BodyKind::Static, Shape::cuboid(Vec3(4.0F, 2.0F, 4.0F)),
								 Transform::at(Vec3(0.0F, 2.0F, 0.0F)));
		pool.water = Water::pool();
		world.bodies.spawn(pool);
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(20.0F, 0.0F, 0.0F))));
		const Simulation simulation;

		draw(world, simulation);

		const std::span<const core::abi::debug::Line> lines = world.debug.lines();
		constexpr std::size_t RUNGS = static_cast<std::size_t>(8 + 1) * 2;
		REQUIRE(lines.size() == 12 + RUNGS);

		std::size_t hatched = 0;
		for (const core::abi::debug::Line& line : lines) {
			if (std::abs(line.from.y - 4.0F) < 1.0e-4F && std::abs(line.to.y - 4.0F) < 1.0e-4F) {
				++hatched;
			}
		}
		CHECK(hatched == RUNGS + 4);
	}

	TEST_CASE("physics debug: shape and water outlines are independent tools") {
		Body pool = Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY);
		pool.water = Water::pool();
		const Simulation simulation;

		World shapes = asking({SHAPES});
		shapes.bodies.spawn(pool);
		draw(shapes, simulation);

		World water = asking({WATER});
		water.bodies.spawn(pool);
		draw(water, simulation);

		CHECK(shapes.debug.lines().size() == 12);
		CHECK(water.debug.lines().size() > 12);
	}

	TEST_CASE("physics debug: a scaled box is outlined at the size the solver collides") {
		World world = asking({SHAPES});
		Transform transform = Transform::IDENTITY;
		transform.scale = Vec3(3.0F);
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(0.5F)), transform));
		const Simulation simulation;

		draw(world, simulation);

		float widest = 0.0F;
		for (const core::abi::debug::Line& line : world.debug.lines()) {
			widest = core::detail::rust_max(widest, std::abs(line.from.x));
		}
		CHECK(std::abs(widest - 1.5F) < 1.0e-4F);
	}

	TEST_CASE("physics debug: every state a body can be in has a color of its own") {
		World world = asking({SHAPES});
		const Body awake = Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F);
		Body asleep = awake;
		asleep.sleeping = true;
		const Body stationary = Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY);
		const Body driven = Body::create(BodyKind::Kinematic, Shape::UNIT, Transform::IDENTITY);
		const Body volume = stationary.sensing();

		const std::array bodies{awake, asleep, stationary, driven, volume};
		for (const Body& body : bodies) {
			world.bodies.spawn(body);
		}
		const Simulation simulation;
		draw(world, simulation);

		const std::span<const core::abi::debug::Line> lines = world.debug.lines();
		REQUIRE(lines.size() == bodies.size() * 12);
		for (std::size_t first = 0; first < bodies.size(); ++first) {
			for (std::size_t second = first + 1; second < bodies.size(); ++second) {
				CHECK(lines[first * 12].color != lines[second * 12].color);
			}
		}
	}

	TEST_CASE("physics debug: a contact is marked over the world rather than inside it") {
		World world = asking({CONTACTS});
		Simulation simulation;
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(0.0F))));
		world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 0.9F, 0.0F)), 1.0F));

		simulation.step(world);

		REQUIRE(!world.debug.is_empty());
		for (const core::abi::debug::Line& line : world.debug.lines()) {
			CHECK(line.on_top);
		}
	}

	TEST_CASE("physics debug: a joint is drawn between the anchors and not between the bodies") {
		World world = asking({JOINTS});
		const BodyId body = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F));

		Joint joint;
		joint.kind = JointKind::Rope;
		joint.first = body;
		joint.second = BodyId::NONE;
		joint.first_anchor = Vec3(0.5F, 0.5F, 0.0F);
		joint.second_anchor = Vec3(0.0F, 5.0F, 0.0F);
		world.join(joint);
		const Simulation simulation;

		draw(world, simulation);

		const std::span<const core::abi::debug::Line> lines = world.debug.lines();
		REQUIRE(!lines.empty());
		CHECK(close(lines[0].from, Vec3(0.5F, 2.5F, 0.0F)));
		CHECK(close(lines[0].to, Vec3(0.0F, 5.0F, 0.0F)));
	}

	TEST_CASE("physics debug: the kinds of joint are told apart") {
		constexpr std::array kinds{JointKind::Rope, JointKind::Weld, JointKind::Axis, JointKind::Ball};
		std::vector<Vec3> colors;
		const Simulation simulation;

		for (const JointKind kind : kinds) {
			World world = asking({JOINTS});
			const BodyId body = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F));
			Joint joint;
			joint.kind = kind;
			joint.first = body;
			joint.second = BodyId::NONE;
			joint.second_anchor = Vec3(0.0F, 1.0F, 0.0F);
			world.join(joint);

			draw(world, simulation);
			REQUIRE(!world.debug.lines().empty());
			colors.push_back(world.debug.lines()[0].color);
		}

		for (std::size_t first = 0; first < colors.size(); ++first) {
			for (std::size_t second = first + 1; second < colors.size(); ++second) {
				CHECK(colors[first] != colors[second]);
			}
		}
	}

	TEST_CASE("physics debug: a full world of outlines stops at the bound rather than growing") {
		World world = asking({SHAPES});
		for (std::size_t index = 0; index < 1000; ++index) {
			static_cast<void>(index);
			world.bodies.spawn(Body::create(BodyKind::Static, Shape::ball(0.5F), Transform::IDENTITY));
		}
		const Simulation simulation;

		draw(world, simulation);

		CHECK(world.debug.lines().size() == core::abi::debug::MAX_LINES);
		CHECK(world.debug.dropped() > 0);
	}

} // namespace colby::physics::debug
