#include "physics/solve.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace {

	using colby::core::Vec3;
	using colby::core::abi::Body;
	using colby::core::abi::BodyId;
	using colby::core::abi::BodyKind;
	using colby::core::abi::Joint;
	using colby::core::abi::Shape;
	using colby::core::abi::Transform;
	using colby::core::detail::glam_dot;
	using colby::core::detail::glam_length;
	using colby::core::detail::glam_normalize_or_zero;
	using colby::core::detail::glam_quat_from_scaled_axis;
	using colby::physics::solve::across;
	using colby::physics::solve::disturbs;
	using colby::physics::solve::hold;
	using colby::physics::solve::Spring;

	[[nodiscard]] Joint sprung(float stiffness, float damping) {
		return Joint::weld(BodyId::NONE, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F)}).sprung(stiffness, damping);
	}

} // namespace

TEST_CASE("solve: scaled-axis rotations match rust bit for bit") {
	struct Row {
		Vec3 axis;
		std::array<std::uint32_t, 4> bits;
	};
	constexpr std::array rows{
		Row{.axis = Vec3(0.0F), .bits = {0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U}},
		Row{.axis = Vec3(1.0e-7F, -2.0e-7F, 3.0e-7F), .bits = {0x3356BF95U, 0xB3D6BF95U, 0x34210FB0U, 0x3F800000U}},
		Row{.axis = Vec3(1.0e-5F, -2.0e-5F, 3.0e-5F), .bits = {0x36A7C5ACU, 0xB727C5ACU, 0x377BA882U, 0x3F800000U}},
		Row{.axis = Vec3(0.2F, -0.3F, 0.4F), .bits = {0x3DCA5593U, 0xBE17C02FU, 0x3E4A5593U, 0x3F76C6A3U}},
	};
	for (const Row& row : rows) {
		const auto rotation = glam_quat_from_scaled_axis(row.axis);
		const std::array actual{
			std::bit_cast<std::uint32_t>(rotation.x),
			std::bit_cast<std::uint32_t>(rotation.y),
			std::bit_cast<std::uint32_t>(rotation.z),
			std::bit_cast<std::uint32_t>(rotation.w),
		};
		CHECK(actual == row.bits);
	}
}

TEST_CASE("solve: the two tangents and the normal are a frame") {
	for (const Vec3 normal :
		 {Vec3(0.0F, 1.0F, 0.0F), Vec3(1.0F, 0.0F, 0.0F), glam_normalize_or_zero(Vec3(0.3F, -0.5F, 0.81F))}) {
		const auto [first, second] = across(normal);
		CHECK(std::abs(glam_dot(first, normal)) < 1.0e-5F);
		CHECK(std::abs(glam_dot(second, normal)) < 1.0e-5F);
		CHECK(std::abs(glam_dot(first, second)) < 1.0e-5F);
	}
}

TEST_CASE("solve: a static floor does not keep waking what rests on it") {
	const Body floor = Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY);
	CHECK(!disturbs(floor));
}

TEST_CASE("solve: a moving platform wakes what rides it") {
	Body platform = Body::create(BodyKind::Kinematic, Shape::UNIT, Transform::IDENTITY);
	CHECK(!disturbs(platform));
	platform.velocity = Vec3(1.0F, 0.0F, 0.0F);
	CHECK(disturbs(platform));
}

TEST_CASE("solve: a joint with no stiffness is the rigid constraint") {
	const Spring rigid = Spring::of(sprung(Joint::RIGID, 1.0F), 1.0F / 60.0F);
	CHECK(rigid == Spring::rigid());
	CHECK(std::abs(rigid.push - 1.0F) <= std::numeric_limits<float>::epsilon());
	CHECK(std::abs(rigid.relax()) <= std::numeric_limits<float>::epsilon());
}

TEST_CASE("solve: a spring takes part of the rigid impulse and hands the rest back") {
	const Spring spring = Spring::of(sprung(10.0F, 1.0F), 1.0F / 60.0F);
	CHECK(spring.push > 0.0F);
	CHECK(spring.push < 1.0F);
	CHECK(spring.bias > 0.0F);
	CHECK(spring.bias < 1.0F);
	CHECK(std::abs(spring.push + spring.relax() - 1.0F) < 1.0e-6F);
}

TEST_CASE("solve: a stiffer spring is closer to rigid") {
	constexpr float dt = 1.0F / 60.0F;
	const Spring soft = Spring::of(sprung(2.0F, 1.0F), dt);
	const Spring firm = Spring::of(sprung(20.0F, 1.0F), dt);
	const Spring hard = Spring::of(sprung(2000.0F, 1.0F), dt);
	CHECK(soft.push < firm.push);
	CHECK(firm.push < hard.push);
	CHECK(soft.bias < firm.bias);
	CHECK(hard.push > 0.99F);
}

TEST_CASE("solve: a faster step makes the same spring softer") {
	const Spring slow = Spring::of(sprung(10.0F, 1.0F), 1.0F / 30.0F);
	const Spring fast = Spring::of(sprung(10.0F, 1.0F), 1.0F / 240.0F);
	CHECK(fast.push < slow.push);
}

TEST_CASE("solve: a ceiling of zero is no ceiling") {
	Vec3 total(0.0F);
	const Vec3 applied = hold(total, Vec3(0.0F, 900.0F, 0.0F), 0.0F);
	CHECK(applied == Vec3(0.0F, 900.0F, 0.0F));
	CHECK(total == Vec3(0.0F, 900.0F, 0.0F));
}

TEST_CASE("solve: a ceiling holds the total over the step and not one pass of it") {
	Vec3 total(0.0F);
	Vec3 spent(0.0F);
	for (int pass = 0; pass < 10; ++pass) {
		const Vec3 wanted = total + Vec3(0.0F, 0.75F, 0.0F);
		spent += hold(total, wanted, 1.0F);
	}
	CHECK(std::abs(total.y - 1.0F) < 1.0e-6F);
	CHECK(std::abs(spent.y - 1.0F) < 1.0e-6F);
}

TEST_CASE("solve: a pass past the ceiling applies nothing at all") {
	Vec3 total(0.0F, 1.0F, 0.0F);
	const Vec3 applied = hold(total, Vec3(0.0F, 4.0F, 0.0F), 1.0F);
	CHECK(applied == Vec3(0.0F));
	CHECK(total == Vec3(0.0F, 1.0F, 0.0F));
}

TEST_CASE("solve: a ceiling keeps the direction the constraint asked for") {
	Vec3 total(0.0F);
	const Vec3 wanted(3.0F, 4.0F, 0.0F);
	const Vec3 applied = hold(total, wanted, 1.0F);
	CHECK(std::abs(glam_length(applied) - 1.0F) < 1.0e-6F);
	CHECK(std::abs(glam_dot(glam_normalize_or_zero(applied), glam_normalize_or_zero(wanted)) - 1.0F) < 1.0e-5F);
}
