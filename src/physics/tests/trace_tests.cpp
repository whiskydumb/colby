#include "physics/simulation.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <numbers>

namespace {
	using colby::core::Quat;
	using colby::core::Vec3;
	using colby::core::abi::Body;
	using colby::core::abi::BodyId;
	using colby::core::abi::BodyKind;
	using colby::core::abi::MeshId;
	using colby::core::abi::Shape;
	using colby::core::abi::TraceInfo;
	using colby::core::abi::Transform;
	using colby::core::abi::World;
	using colby::physics::Simulation;

	[[nodiscard]] World wired(Simulation& simulation) {
		World world;
		world.install_physics(simulation.table());
		return world;
	}

	[[nodiscard]] bool close(const Vec3& one, const Vec3& other, float tolerance) {
		return std::abs(one.x - other.x) <= tolerance && std::abs(one.y - other.y) <= tolerance &&
			   std::abs(one.z - other.z) <= tolerance;
	}

	[[nodiscard]] Transform turned() {
		Transform transform = Transform::IDENTITY;
		const float half = std::numbers::pi_v<float> / 8.0F;
		transform.rotation = Quat(std::cos(half), 0.0F, std::sin(half), 0.0F);
		return transform;
	}
} // namespace

TEST_CASE("trace: a ray down the z axis hits the near face of a box") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(0.0F))));
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(0.0F, 0.0F, 4.0F), Vec3(0.0F, 0.0F, -4.0F)));
	CHECK(result.hit);
	CHECK(std::abs(result.fraction - 0.4375F) < 1.0e-4F);
	CHECK(close(result.end, Vec3(0.0F, 0.0F, 0.5F), 1.0e-4F));
	CHECK(close(result.normal, Vec3(0.0F, 0.0F, 1.0F), 1.0e-4F));
}

TEST_CASE("trace: a ray that misses reports the whole distance") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body{});
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(4.0F, 4.0F, 4.0F), Vec3(4.0F, 4.0F, -4.0F)));
	CHECK(!result.hit);
	CHECK(std::abs(result.fraction - 1.0F) <= std::numeric_limits<float>::epsilon());
	CHECK(result.body == BodyId::NONE);
}

TEST_CASE("trace: a ray misses a ball by a hair and hits it by the same") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::ball(1.0F), Transform::at(Vec3(0.0F))));
	simulation.step(world);
	const auto outside = world.trace_ray(TraceInfo::ray(Vec3(1.001F, 0.0F, 4.0F), Vec3(1.001F, 0.0F, -4.0F)));
	const auto inside = world.trace_ray(TraceInfo::ray(Vec3(0.999F, 0.0F, 4.0F), Vec3(0.999F, 0.0F, -4.0F)));
	CHECK(!outside.hit);
	CHECK(inside.hit);
}

TEST_CASE("trace: a ray that starts inside says so") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY));
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(0.0F), Vec3(0.0F, 0.0F, -4.0F)));
	CHECK(result.started_solid);
	CHECK(!result.ended_solid);
}

TEST_CASE("trace: a ray ignores what it was told to") {
	Simulation simulation;
	World world = wired(simulation);
	const BodyId near =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(0.0F, 0.0F, 1.0F))));
	const BodyId far =
		world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::at(Vec3(0.0F, 0.0F, -1.0F))));
	simulation.step(world);
	const auto trace = TraceInfo::ray(Vec3(0.0F, 0.0F, 6.0F), Vec3(0.0F, 0.0F, -6.0F));
	CHECK(world.trace_ray(trace).body == near);
	CHECK(world.trace_ray(trace.ignoring(near)).body == far);
	CHECK(!world.trace_ray(trace.ignoring(near).ignoring(far)).hit);
}

TEST_CASE("trace: a rotated box is hit where its corner now is") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(0.5F)), turned()));
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(0.0F, 0.0F, 4.0F), Vec3(0.0F, 0.0F, -4.0F)));
	const float corner = 0.5F * std::numbers::sqrt2_v<float>;
	CHECK(result.hit);
	CHECK(std::abs(result.end.z - corner) < 1.0e-3F);
}

TEST_CASE("trace: a scaled box is hit at its scaled size") {
	Simulation simulation;
	World world = wired(simulation);
	Transform transform = Transform::at(Vec3(0.0F));
	transform.scale = Vec3(1.0F, 1.0F, 4.0F);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, transform));
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(0.0F, 0.0F, 6.0F), Vec3(0.0F, 0.0F, -6.0F)));
	CHECK(std::abs(result.end.z - 2.0F) < 1.0e-4F);
}

TEST_CASE("trace: a mesh body is traced against its triangles") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::mesh_shape(MeshId::CUBE), Transform::at(Vec3(0.0F))));
	simulation.step(world);
	const auto result = world.trace_ray(TraceInfo::ray(Vec3(0.0F, 0.0F, 4.0F), Vec3(0.0F, 0.0F, -4.0F)));
	CHECK(result.hit);
	CHECK(close(result.end, Vec3(0.0F, 0.0F, 0.5F), 1.0e-4F));
	CHECK(close(result.normal, Vec3(0.0F, 0.0F, 1.0F), 1.0e-4F));
}

TEST_CASE("trace: a swept box stops a half extent short of what a ray would reach") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY));
	simulation.step(world);
	const auto sweep = world.trace_box(TraceInfo::swept(Vec3(0.0F, 0.0F, 4.0F), Vec3(0.0F, 0.0F, -4.0F), Vec3(0.25F)));
	CHECK(sweep.hit);
	CHECK(std::abs(sweep.end.z - 0.75F) < 1.0e-4F);
}

TEST_CASE("trace: a swept box stops at a turned box and not at its bounds") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::UNIT, turned()));
	simulation.step(world);
	const auto sweep =
		world.trace_box(TraceInfo::swept(Vec3(0.68F, 0.0F, 4.0F), Vec3(0.68F, 0.0F, -4.0F), Vec3(0.05F)));
	CHECK(sweep.hit);
	CHECK(std::abs(sweep.end.z - 0.127F) < 0.01F);
}

TEST_CASE("trace: a cube answers a sweep the same as its own triangles") {
	const auto swept = [](const Shape& shape) {
		Simulation simulation;
		World world = wired(simulation);
		world.bodies.spawn(Body::create(BodyKind::Static, shape, turned()));
		simulation.step(world);
		return world.trace_box(TraceInfo::swept(Vec3(0.68F, 0.0F, 4.0F), Vec3(0.68F, 0.0F, -4.0F), Vec3(0.05F)));
	};
	const auto solid = swept(Shape::UNIT);
	const auto soup = swept(Shape::mesh_shape(MeshId::CUBE));
	CHECK(solid.hit);
	CHECK(soup.hit);
	CHECK(std::abs(solid.fraction - soup.fraction) < 0.01F);
}

TEST_CASE("trace: a swept box misses the corner of a ball's bounds") {
	Simulation simulation;
	World world = wired(simulation);
	world.bodies.spawn(Body::create(BodyKind::Static, Shape::ball(0.5F), Transform::IDENTITY));
	simulation.step(world);
	const auto sweep =
		world.trace_box(TraceInfo::swept(Vec3(0.51F, 0.51F, 4.0F), Vec3(0.51F, 0.51F, -4.0F), Vec3(0.02F)));
	CHECK(!sweep.hit);
	CHECK(std::abs(sweep.fraction - 1.0F) <= std::numeric_limits<float>::epsilon());
}
