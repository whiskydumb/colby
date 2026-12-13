#include "physics/buoyancy.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <tuple>

namespace {
	using colby::core::Vec3;
	using colby::core::abi::Bodies;
	using colby::core::abi::Body;
	using colby::core::abi::Shape;
	using colby::core::abi::Transform;
	using colby::core::abi::Water;
	using colby::physics::buoyancy::area;
	using colby::physics::buoyancy::Displaced;
	using colby::physics::buoyancy::displaced;
	using colby::physics::buoyancy::float_body;

	[[nodiscard]] Body at(const Shape& shape, float height) {
		return Body::dynamic(shape, Transform::at(Vec3(0.0F, height, 0.0F)), 1.0F);
	}

	[[nodiscard]] float settled(float mass, int steps) {
		const float dt = 1.0F / 60.0F;
		const Vec3 gravity(0.0F, -9.81F, 0.0F);
		Bodies bodies;
		const auto id = bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), mass));
		for (int step = 0; step < steps; ++step) {
			float_body(bodies, id, Water::pool(), 0.0F, gravity, dt);
			Body* body = bodies.get_mut(id);
			if (body == nullptr) {
				break;
			}
			const Vec3 push = body->force;
			body->velocity += (gravity + push / mass) * dt;
			body->velocity *= 1.0F / colby::core::detail::rust_mul_add(dt, 0.06F, 1.0F);
			body->transform.position += body->velocity * dt;
			body->force = Vec3(0.0F);
			body->torque = Vec3(0.0F);
		}
		const Body* body = bodies.get(id);
		return body == nullptr ? std::numeric_limits<float>::quiet_NaN() : body->transform.position.y;
	}
} // namespace

TEST_CASE("buoyancy: a level box displaces exactly what is under the line") {
	const Body crate = at(Shape::UNIT, 0.0F);
	for (const auto& [surface, wanted, middle] : std::array{
			 std::tuple{-0.5F, 0.0F, 0.0F},
			 std::tuple{-0.25F, 0.25F, -0.375F},
			 std::tuple{0.0F, 0.5F, -0.25F},
			 std::tuple{0.25F, 0.75F, -0.125F},
			 std::tuple{0.5F, 1.0F, 0.0F},
		 }) {
		const Displaced under = displaced(crate, surface);
		CAPTURE(surface);
		CHECK(std::abs(under.volume - wanted) < 1.0e-5F);
		if (wanted > 0.0F) {
			CHECK(std::abs(under.center.y - middle) < 1.0e-5F);
		}
	}
}

TEST_CASE("buoyancy: a box wholly under is pushed through its own middle") {
	const Body crate = at(Shape::UNIT, 0.0F);
	const Displaced under = displaced(crate, 10.0F);
	CHECK(std::abs(under.volume - 1.0F) < 1.0e-5F);
	CHECK(std::abs(under.center.x - crate.transform.position.x) < 1.0e-5F);
	CHECK(std::abs(under.center.y - crate.transform.position.y) < 1.0e-5F);
	CHECK(std::abs(under.center.z - crate.transform.position.z) < 1.0e-5F);
}

TEST_CASE("buoyancy: a ball half under displaces half a ball") {
	const Body ball = at(Shape::ball(2.0F), 0.0F);
	const float whole = (4.0F / 3.0F) * std::numbers::pi_v<float> * 8.0F;
	const Displaced under = displaced(ball, 0.0F);
	CHECK(std::abs(under.volume - (whole / 2.0F)) < 1.0e-4F);
	CHECK(std::abs(under.center.y + 0.75F) < 1.0e-4F);
	CHECK(std::abs(displaced(ball, 2.0F).volume - whole) < 1.0e-4F);
	CHECK(!displaced(ball, -2.0F).any());
}

TEST_CASE("buoyancy: a tilted box has more of itself under on the low side") {
	Body crate = at(Shape::UNIT, 0.0F);
	const float half = std::numbers::pi_v<float> / 8.0F;
	crate.transform.rotation = colby::core::Quat(std::cos(half), 0.0F, 0.0F, std::sin(half));
	const Displaced under = displaced(crate, 0.0F);
	CHECK(under.any());
	CHECK(under.center.y < -1.0e-3F);
}

TEST_CASE("buoyancy: a flat plate drags more face on than edge on") {
	const Body plate = at(Shape::cuboid(Vec3(1.0F, 0.05F, 1.0F)), 0.0F);
	CHECK(area(plate, Vec3(0.0F, 1.0F, 0.0F)) > area(plate, Vec3(1.0F, 0.0F, 0.0F)) * 4.0F);
}

TEST_CASE("buoyancy: a crate settles at a waterline its mass decides") {
	const float light = settled(1.0F, 150);
	const float heavy = settled(1.5F, 150);
	CHECK(std::abs(light) < 0.05F);
	CHECK(heavy < light - 0.1F);
	CHECK(heavy > -0.5F);
}

TEST_CASE("buoyancy: a sleeper is left asleep rather than pushed awake") {
	Bodies bodies;
	const auto id = bodies.spawn(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F));
	bodies.get_mut(id)->sleeping = true;
	CHECK(!float_body(bodies, id, Water::pool(), 10.0F, Vec3(0.0F, -9.81F, 0.0F), 1.0F / 60.0F));
	CHECK(bodies.get(id)->sleeping);
}

TEST_CASE("buoyancy: a weightless body is dragged but not lifted") {
	Bodies bodies;
	const auto id = bodies.spawn(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F));
	Body* body = bodies.get_mut(id);
	body->weightless = true;
	body->velocity = Vec3(4.0F, 0.0F, 0.0F);
	float_body(bodies, id, Water::pool(), 10.0F, Vec3(0.0F, -9.81F, 0.0F), 1.0F / 60.0F);
	const Vec3 force = bodies.get(id)->force;
	CHECK(std::abs(force.y) < 1.0e-4F);
	CHECK(force.x < -1.0e-3F);
}

TEST_CASE("buoyancy: a drag never takes off more speed than there was") {
	constexpr float dt = 1.0F / 60.0F;
	Bodies bodies;
	const auto id = bodies.spawn(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F));
	Water thick = Water::pool();
	thick.linear_drag = 400.0F;
	Body* body = bodies.get_mut(id);
	body->velocity = Vec3(60.0F, 0.0F, 0.0F);
	body->weightless = true;
	float_body(bodies, id, thick, 10.0F, Vec3(0.0F, -9.81F, 0.0F), dt);
	const Body* after_body = bodies.get(id);
	const Vec3 after = after_body->velocity + after_body->force * dt;
	CHECK(after.x >= -1.0e-3F);
}

TEST_CASE("buoyancy: a current carries what is floating in it") {
	Bodies bodies;
	const auto id = bodies.spawn(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F));
	Water river = Water::pool();
	river.flow = Vec3(3.0F, 0.0F, 0.0F);
	bodies.get_mut(id)->weightless = true;
	float_body(bodies, id, river, 10.0F, Vec3(0.0F, -9.81F, 0.0F), 1.0F / 60.0F);
	CHECK(bodies.get(id)->force.x > 1.0e-3F);
}
