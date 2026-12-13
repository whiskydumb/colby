#include "physics/broad.hpp"
#include "physics/contact.hpp"
#include "physics/convex.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

	using colby::core::Mat3;
	using colby::core::Quat;
	using colby::core::Vec3;
	using colby::core::abi::Body;
	using colby::core::abi::Shape;
	using colby::core::abi::Transform;
	using colby::core::detail::glam_dot;
	using colby::physics::broad::Broad;
	using colby::physics::convex::Hull;

	template <class T>
	[[nodiscard]] const T& required(const std::optional<T>& value) {
		if (!value) {
			throw std::logic_error("required optional is empty");
		}
		return *value;
	}

	constexpr std::array<Vec3, 3> FLOOR{
		Vec3(-4.0F, 0.0F, -4.0F),
		Vec3(0.0F, 0.0F, 6.0F),
		Vec3(4.0F, 0.0F, -4.0F),
	};

	[[nodiscard]] bool close(const Vec3& one, const Vec3& other, float tolerance) {
		return std::abs(one.x - other.x) <= tolerance && std::abs(one.y - other.y) <= tolerance &&
			   std::abs(one.z - other.z) <= tolerance;
	}

	[[nodiscard]] Hull cuboid(const Vec3& position, const Vec3& extents) {
		return Hull::cuboid(Transform::at(position), extents);
	}

	[[nodiscard]] Quat rotation_x(float angle) {
		const float half = angle * 0.5F;
		return {std::cos(half), std::sin(half), 0.0F, 0.0F};
	}

	[[nodiscard]] Quat rotation_y(float angle) {
		const float half = angle * 0.5F;
		return {std::cos(half), 0.0F, std::sin(half), 0.0F};
	}

	[[nodiscard]] Quat rotation_z(float angle) {
		const float half = angle * 0.5F;
		return {std::cos(half), 0.0F, 0.0F, std::sin(half)};
	}

	[[nodiscard]] Body ball(const Vec3& position, float radius) {
		return Body::create(colby::core::abi::BodyKind::Static, Shape::ball(radius), Transform::at(position));
	}

	[[nodiscard]] Body brick(const Vec3& position, const Vec3& extents) {
		return Body::create(colby::core::abi::BodyKind::Static, Shape::cuboid(extents), Transform::at(position));
	}

} // namespace

TEST_CASE("convex: two_identical_boxes_stacked_touch_at_all_four_corners") {
	const Hull lower = cuboid(Vec3(0.0F), Vec3(0.31F));
	const Hull upper = cuboid(Vec3(0.0F, 0.60F, 0.0F), Vec3(0.31F));
	const auto hit = colby::physics::convex::collide(lower, upper);
	REQUIRE(hit);
	CHECK(required(hit).count == 4);
	CHECK(close(required(hit).normal, Vec3(0.0F, 1.0F, 0.0F), 1.0e-5F));
	for (std::size_t index = 0; index < required(hit).count; ++index) {
		CHECK(std::abs(required(hit).points[index].depth - 0.02F) < 1.0e-4F);
		CHECK(std::abs(required(hit).points[index].position.y - 0.29F) < 1.0e-4F);
	}
}

TEST_CASE("convex: a_contact_keeps_its_identifier_when_the_body_turns") {
	const Hull lower = cuboid(Vec3(0.0F), Vec3(0.31F));
	const auto named = [&lower](float angle) {
		Transform turned = Transform::at(Vec3(0.0F, 0.60F, 0.0F));
		turned.rotation = rotation_y(angle);
		const Hull upper = Hull::cuboid(turned, Vec3(0.31F));
		const auto hit = colby::physics::convex::collide(lower, upper);
		REQUIRE(hit);
		std::vector<std::uint32_t> ids;
		ids.reserve(required(hit).count);
		for (std::size_t index = 0; index < required(hit).count; ++index) {
			ids.push_back(required(hit).points[index].id);
		}
		std::ranges::sort(ids);
		return ids;
	};

	const std::vector<std::uint32_t> before = named(0.02F);
	const std::vector<std::uint32_t> after = named(0.0201F);
	CHECK(before.size() == 4);
	CHECK(before == after);
	CHECK(named(0.0F) != before);
}

TEST_CASE("convex: the_four_corners_of_a_face_are_told_apart") {
	const Hull lower = cuboid(Vec3(0.0F), Vec3(0.31F));
	const Hull upper = cuboid(Vec3(0.0F, 0.60F, 0.0F), Vec3(0.31F));
	const auto hit = colby::physics::convex::collide(lower, upper);
	REQUIRE(hit);
	std::vector<std::uint32_t> ids;
	ids.reserve(required(hit).count);
	for (std::size_t index = 0; index < required(hit).count; ++index) {
		ids.push_back(required(hit).points[index].id);
	}
	std::ranges::sort(ids);
	ids.erase(std::ranges::unique(ids).begin(), ids.end());
	CHECK(ids.size() == 4);
}

TEST_CASE("convex: two_boxes_that_do_not_touch_report_nothing") {
	const Hull first = cuboid(Vec3(0.0F), Vec3(0.5F));
	const Hull second = cuboid(Vec3(0.0F, 4.0F, 0.0F), Vec3(0.5F));
	CHECK(!colby::physics::convex::collide(first, second));
}

TEST_CASE("convex: a_box_resting_flat_on_another_has_four_points") {
	const Hull ground = cuboid(Vec3(0.0F), Vec3(4.0F, 0.5F, 4.0F));
	const Hull resting = cuboid(Vec3(0.0F, 0.9F, 0.0F), Vec3(0.5F));
	const auto hit = colby::physics::convex::collide(ground, resting);
	REQUIRE(hit);
	CHECK(required(hit).count == 4);
	CHECK(close(required(hit).normal, Vec3(0.0F, 1.0F, 0.0F), 1.0e-4F));
	for (std::size_t index = 0; index < required(hit).count; ++index) {
		CHECK(std::abs(required(hit).points[index].depth - 0.1F) < 1.0e-4F);
	}
}

TEST_CASE("convex: the_normal_turns_around_when_the_hulls_are_given_the_other_way_round") {
	const Hull ground = cuboid(Vec3(0.0F), Vec3(4.0F, 0.5F, 4.0F));
	const Hull resting = cuboid(Vec3(0.0F, 0.9F, 0.0F), Vec3(0.5F));
	const auto hit = colby::physics::convex::collide(resting, ground);
	REQUIRE(hit);
	CHECK(close(required(hit).normal, Vec3(0.0F, -1.0F, 0.0F), 1.0e-4F));
}

TEST_CASE("convex: a_box_balanced_on_a_corner_touches_at_one_point") {
	const Hull ground = cuboid(Vec3(0.0F), Vec3(4.0F, 0.5F, 4.0F));
	Transform tipped = Transform::at(Vec3(0.0F, 1.29F, 0.0F));
	tipped.rotation =
		colby::core::detail::glam_quat_mul(rotation_x(std::numbers::pi_v<float> / 4.0F), rotation_z(0.6F));
	const Hull corner = Hull::cuboid(tipped, Vec3(0.5F));
	const auto hit = colby::physics::convex::collide(ground, corner);
	REQUIRE(hit);
	CHECK(required(hit).count == 1);
	CHECK(glam_dot(required(hit).normal, Vec3(0.0F, 1.0F, 0.0F)) > 0.9F);
}

TEST_CASE("convex: a_box_on_a_triangle_is_pushed_along_the_triangles_normal") {
	const auto floor = Hull::triangle(FLOOR);
	REQUIRE(floor);
	const Hull resting = cuboid(Vec3(0.0F, 0.45F, 0.0F), Vec3(0.5F));
	const auto hit = colby::physics::convex::collide(required(floor), resting);
	REQUIRE(hit);
	CHECK(required(hit).count >= 1);
	CHECK(close(required(hit).normal, Vec3(0.0F, 1.0F, 0.0F), 1.0e-4F));
	for (std::size_t index = 0; index < required(hit).count; ++index) {
		CHECK(std::abs(required(hit).points[index].depth - 0.05F) < 1.0e-3F);
	}
}

TEST_CASE("convex: a_box_behind_a_triangle_is_left_alone") {
	const auto floor = Hull::triangle(FLOOR);
	REQUIRE(floor);
	const Hull under = cuboid(Vec3(0.0F, -0.45F, 0.0F), Vec3(0.5F));
	CHECK(!colby::physics::convex::collide(required(floor), under));
}

TEST_CASE("convex: the_winding_is_what_decides_which_side_of_a_triangle_is_solid") {
	const auto backwards = Hull::triangle({FLOOR[0], FLOOR[2], FLOOR[1]});
	REQUIRE(backwards);
	const Hull resting = cuboid(Vec3(0.0F, 0.45F, 0.0F), Vec3(0.5F));
	CHECK(!colby::physics::convex::collide(required(backwards), resting));
}

TEST_CASE("convex: a_degenerate_triangle_is_refused_rather_than_normalized") {
	CHECK(!Hull::triangle({Vec3(0.0F), Vec3(1.0F, 0.0F, 0.0F), Vec3(2.0F, 0.0F, 0.0F)}));
}

TEST_CASE("convex: a_box_overlapping_a_corner_of_another_is_clipped_to_what_is_shared") {
	const Hull ground = cuboid(Vec3(0.0F), Vec3(1.0F, 0.5F, 1.0F));
	const Hull hanging = cuboid(Vec3(0.75F, 0.9F, 0.0F), Vec3(0.5F));
	const auto hit = colby::physics::convex::collide(ground, hanging);
	REQUIRE(hit);
	CHECK(required(hit).count > 0);
	for (std::size_t index = 0; index < required(hit).count; ++index) {
		CHECK(required(hit).points[index].position.x <= 1.0F + 1.0e-4F);
	}
}

TEST_CASE("contact: two_balls_touching_meet_halfway_between_their_surfaces") {
	const Body first = ball(Vec3(0.0F), 1.0F);
	const Body second = ball(Vec3(1.5F, 0.0F, 0.0F), 1.0F);
	const auto found = colby::physics::contact::sphere_sphere(first, second);
	REQUIRE(found);
	CHECK(close(required(found).first, Vec3(1.0F, 0.0F, 0.0F), 1.0e-5F));
	CHECK(std::abs(required(found).second.depth - 0.5F) < 1.0e-5F);
	CHECK(close(required(found).second.position, Vec3(0.75F, 0.0F, 0.0F), 1.0e-5F));
}

TEST_CASE("contact: two_balls_that_do_not_reach_report_nothing") {
	CHECK(!colby::physics::contact::sphere_sphere(ball(Vec3(0.0F), 1.0F), ball(Vec3(2.5F, 0.0F, 0.0F), 1.0F)));
}

TEST_CASE("contact: a_ball_on_a_slab_is_pushed_straight_up") {
	const Body slab = brick(Vec3(0.0F), Vec3(4.0F, 0.5F, 4.0F));
	const Body resting = ball(Vec3(0.0F, 1.4F, 0.0F), 1.0F);
	const auto found = colby::physics::contact::sphere_box(resting, slab, true);
	REQUIRE(found);
	CHECK(close(required(found).first, Vec3(0.0F, 1.0F, 0.0F), 1.0e-5F));
	CHECK(std::abs(required(found).second.depth - 0.1F) < 1.0e-5F);
}

TEST_CASE("contact: a_ball_whose_middle_is_inside_a_box_leaves_by_the_nearest_face") {
	const Body slab = brick(Vec3(0.0F), Vec3(4.0F, 0.5F, 4.0F));
	const Body sunk = ball(Vec3(0.0F, 0.3F, 0.0F), 0.25F);
	const auto found = colby::physics::contact::sphere_box(sunk, slab, true);
	REQUIRE(found);
	CHECK(close(required(found).first, Vec3(0.0F, 1.0F, 0.0F), 1.0e-5F));
	CHECK(required(found).second.depth > 0.25F);
}

TEST_CASE("contact: a_ball_on_a_triangle_rests_on_its_face") {
	const auto found =
		colby::physics::contact::sphere_triangle(Vec3(0.0F, 0.9F, 0.0F), 1.0F, FLOOR, Vec3(0.0F, 1.0F, 0.0F));
	REQUIRE(found);
	CHECK(close(required(found).first, Vec3(0.0F, 1.0F, 0.0F), 1.0e-5F));
	CHECK(std::abs(required(found).second.depth - 0.1F) < 1.0e-5F);
	CHECK(std::abs(required(found).second.position.y) < 1.0e-5F);
}

TEST_CASE("contact: a_ball_past_the_edge_of_a_triangle_touches_its_corner") {
	const std::array<Vec3, 3> corners{Vec3(0.0F), Vec3(0.0F, 0.0F, 1.0F), Vec3(1.0F, 0.0F, 0.0F)};
	const auto found =
		colby::physics::contact::sphere_triangle(Vec3(-0.3F, 0.3F, -0.3F), 0.6F, corners, Vec3(0.0F, 1.0F, 0.0F));
	REQUIRE(found);
	CHECK(close(required(found).second.position, Vec3(0.0F), 1.0e-5F));
}

TEST_CASE("contact: a_ball_behind_a_triangle_is_left_alone") {
	CHECK(!colby::physics::contact::sphere_triangle(Vec3(0.0F, -0.9F, 0.0F), 1.0F, FLOOR, Vec3(0.0F, 1.0F, 0.0F)));
}

TEST_CASE("contact: a_static_body_has_no_inertia_to_speak_of") {
	const Mat3 inertia = colby::physics::contact::inverse_inertia(brick(Vec3(0.0F), Vec3(1.0F)));
	for (int column = 0; column < 3; ++column) {
		for (int row = 0; row < 3; ++row) {
			CHECK(inertia[column][row] == 0.0F);
		}
	}
}

TEST_CASE("contact: a_heavier_body_is_harder_to_turn") {
	const Body light = Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F);
	const Body heavy = Body::dynamic(Shape::UNIT, Transform::IDENTITY, 10.0F);
	CHECK(colby::physics::contact::inverse_inertia(heavy)[0].x < colby::physics::contact::inverse_inertia(light)[0].x);
}

TEST_CASE("contact: a_ball_and_a_cube_of_the_same_mass_do_not_turn_alike") {
	const Body cube = Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F);
	const Body sphere = Body::dynamic(Shape::ball(0.5F), Transform::IDENTITY, 1.0F);
	CHECK(std::abs(colby::physics::contact::inverse_inertia(cube)[0].x -
				   colby::physics::contact::inverse_inertia(sphere)[0].x) > 1.0e-3F);
}

namespace {

	using OptionalBounds = std::optional<std::pair<Vec3, Vec3>>;

	[[nodiscard]] OptionalBounds at_bounds(float position) {
		const Vec3 middle(position, 0.0F, 0.0F);
		return std::pair{middle - Vec3(0.5F), middle + Vec3(0.5F)};
	}

	[[nodiscard]] OptionalBounds anywhere(const Vec3& position) {
		return std::pair{position - Vec3(0.5F), position + Vec3(0.5F)};
	}

	[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> swept(const std::vector<OptionalBounds>& bounds) {
		Broad broad;
		std::vector<std::pair<std::size_t, std::size_t>> pairs;
		broad.sweep(bounds, pairs);
		return pairs;
	}

	[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> squared(const std::vector<OptionalBounds>& bounds) {
		std::vector<std::pair<std::size_t, std::size_t>> pairs;
		for (std::size_t first = 0; first < bounds.size(); ++first) {
			for (std::size_t second = first + 1; second < bounds.size(); ++second) {
				if (bounds[first] && bounds[second]) {
					const colby::physics::broad::Bounds one{
						.low = required(bounds[first]).first,
						.high = required(bounds[first]).second,
					};
					const colby::physics::broad::Bounds other{
						.low = required(bounds[second]).first,
						.high = required(bounds[second]).second,
					};
					if (one.touches(other)) {
						pairs.emplace_back(first, second);
					}
				}
			}
		}
		return pairs;
	}

	[[nodiscard]] std::vector<OptionalBounds> line(const Vec3& along, std::size_t count) {
		std::vector<OptionalBounds> bounds;
		bounds.reserve(count);
		for (std::size_t step = 0; step < count; ++step) {
			bounds.push_back(anywhere(along * static_cast<float>(step) * 3.0F));
		}
		return bounds;
	}

	[[nodiscard]] std::size_t chosen(const std::vector<OptionalBounds>& bounds) {
		Broad broad;
		std::vector<std::pair<std::size_t, std::size_t>> pairs;
		broad.sweep(bounds, pairs);
		return broad.axis();
	}

} // namespace

TEST_CASE("broad: a_row_of_boxes_that_touch_nobody_makes_no_pairs") {
	const std::vector<OptionalBounds> bounds{at_bounds(0.0F), at_bounds(10.0F), at_bounds(20.0F), at_bounds(30.0F)};
	CHECK(swept(bounds).empty());
	CHECK(swept(bounds) == squared(bounds));
}

TEST_CASE("broad: boxes_that_overlap_are_found_and_the_ones_between_them_are_not") {
	const std::vector<OptionalBounds> bounds{at_bounds(0.0F), at_bounds(0.5F), at_bounds(4.0F)};
	const std::vector<std::pair<std::size_t, std::size_t>> expected{{0, 1}};
	CHECK(swept(bounds) == expected);
	CHECK(swept(bounds) == squared(bounds));
}

TEST_CASE("broad: the_sweep_finds_what_the_square_finds_on_a_grid_of_boxes") {
	std::vector<OptionalBounds> bounds;
	bounds.reserve(60);
	for (std::size_t at = 0; at < 60; ++at) {
		const float x = static_cast<float>(at % 10) * 0.75F;
		const std::size_t row = at / 10;
		const float z = static_cast<float>(row) * 0.75F;
		bounds.emplace_back(std::in_place, Vec3(x - 0.5F, -0.5F, z - 0.5F), Vec3(x + 0.5F, 0.5F, z + 0.5F));
	}
	CHECK(swept(bounds) == squared(bounds));
	CHECK(!swept(bounds).empty());
}

TEST_CASE("broad: one_enormous_box_is_a_candidate_for_everything_it_covers") {
	std::vector<OptionalBounds> bounds{std::pair{Vec3(-100.0F), Vec3(100.0F)}};
	for (std::size_t step = 1; step < 20; ++step) {
		bounds.push_back(at_bounds(static_cast<float>(step) * 3.0F));
	}
	const auto found = swept(bounds);
	CHECK(found == squared(bounds));
	CHECK(found.size() == 19);
}

TEST_CASE("broad: a_body_with_no_bounds_is_in_no_pair_at_all") {
	const std::vector<OptionalBounds> bounds{at_bounds(0.0F), std::nullopt, at_bounds(0.2F)};
	const std::vector<std::pair<std::size_t, std::size_t>> expected{{0, 2}};
	CHECK(swept(bounds) == expected);
	CHECK(swept(bounds) == squared(bounds));
}

TEST_CASE("broad: the_pairs_come_out_in_the_order_the_square_produced_them") {
	const std::vector<OptionalBounds> bounds{
		std::pair{Vec3(-50.0F), Vec3(50.0F)}, at_bounds(0.0F), at_bounds(0.4F), at_bounds(0.8F), at_bounds(1.2F),
	};
	const auto found = swept(bounds);
	auto sorted = found;
	std::ranges::sort(sorted);
	CHECK(found == sorted);
	CHECK(found == squared(bounds));
}

TEST_CASE("broad: boxes_that_start_together_still_produce_every_pair") {
	const std::vector<OptionalBounds> bounds{at_bounds(0.0F), at_bounds(0.0F), at_bounds(0.0F), at_bounds(0.0F)};
	CHECK(swept(bounds) == squared(bounds));
	CHECK(swept(bounds).size() == 6);
}

TEST_CASE("broad: nothing_at_all_sweeps_to_nothing") {
	CHECK(swept({}).empty());
	CHECK(swept({at_bounds(0.0F)}).empty());
}

TEST_CASE("broad: the_axis_is_the_one_the_bodies_are_most_spread_out_on") {
	CHECK(chosen(line(Vec3(1.0F, 0.0F, 0.0F), 20)) == 0);
	CHECK(chosen(line(Vec3(0.0F, 1.0F, 0.0F), 20)) == 1);
	CHECK(chosen(line(Vec3(0.0F, 0.0F, 1.0F), 20)) == 2);
}

TEST_CASE("broad: a_world_with_no_longest_axis_sweeps_along_x_as_it_always_did") {
	const std::vector<OptionalBounds> cube{
		anywhere(Vec3(0.0F)),
		anywhere(Vec3(10.0F)),
		anywhere(Vec3(10.0F, 0.0F, 0.0F)),
		anywhere(Vec3(0.0F, 10.0F, 0.0F)),
	};
	CHECK(chosen(cube) == 0);
	CHECK(chosen({}) == 0);
	CHECK(chosen({std::nullopt, std::nullopt}) == 0);
}

TEST_CASE("broad: one_enormous_body_does_not_decide_the_axis_by_itself") {
	std::vector<OptionalBounds> bounds{std::pair{Vec3(-60.0F, -1.0F, -60.0F), Vec3(60.0F, 0.0F, 60.0F)}};
	const auto crates = line(Vec3(0.0F, 0.0F, 1.0F), 20);
	bounds.insert(bounds.end(), crates.begin(), crates.end());
	CHECK(chosen(bounds) == 2);
}

TEST_CASE("broad: every_axis_finds_the_same_pairs_the_square_does") {
	for (const Vec3 along : {Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F)}) {
		std::vector<OptionalBounds> bounds;
		bounds.reserve(12);
		for (std::size_t step = 0; step < 12; ++step) {
			bounds.push_back(anywhere(along * static_cast<float>(step) * 0.66F));
		}
		CHECK(swept(bounds) == squared(bounds));
		CHECK(!swept(bounds).empty());
	}
}

TEST_CASE("broad: the_sweep_says_how_long_it_took") {
	Broad broad;
	std::vector<std::pair<std::size_t, std::size_t>> pairs;
	CHECK(broad.spent() == std::chrono::nanoseconds(0));
	broad.sweep(line(Vec3(0.0F, 0.0F, 1.0F), 40), pairs);
	CHECK(broad.spent() > std::chrono::nanoseconds(0));
}
