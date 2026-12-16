#include "core/abi/navmesh.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace colby::core::abi {

	namespace {

		/// a world twenty units square with nothing in it but flat ground.
		constexpr Vec3 LOW(-10.0F, 0.0F, -10.0F);

		/// the other corner of it.
		constexpr Vec3 HIGH(10.0F, 0.0F, 10.0F);

		/// settings that erode nothing, so a test about linking is about linking.
		constexpr navmesh::NavSettings BARE{.cell = 1.0F, .radius = 0.0F, .step = STEP, .slope = GROUND};

		/// a sampler describing an endless floor at nil.
		[[nodiscard]] std::optional<navmesh::Column> floor(const Vec2& /*unused*/) {
			return navmesh::Column{.height = 0.0F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		}

		/// a grid over the world above, with a sampler and settings.
		template <class Sampler>
		[[nodiscard]] navmesh::Navmesh baked(navmesh::NavSettings settings, Sampler sampler) {
			return navmesh::Navmesh::build(settings, LOW, HIGH, sampler);
		}

		/// where a path between two points goes, and how well it answered.
		[[nodiscard]] std::pair<navmesh::PathKind, std::vector<Vec3>> walked(const navmesh::Navmesh& grid,
																			 const Vec3& from, const Vec3& to) {
			std::vector<Vec3> path;
			const navmesh::PathKind kind = grid.find_path(from, to, path);
			return {kind, path};
		}

		/// settings with one field changed, the way rust's struct-update syntax writes them.
		[[nodiscard]] navmesh::NavSettings settings_with(float cell, float radius) {
			navmesh::NavSettings held = navmesh::NavSettings::DEFAULT;
			held.cell = cell;
			held.radius = radius;
			return held;
		}

		/// an optional a test knows is full, checked in a way the analyzer can see.
		template <class T>
		[[nodiscard]] T required(const std::optional<T>& held) {
			if (!held.has_value()) {
				throw std::logic_error("a navmesh test asked for a missing cell");
			}
			return *held;
		}

	} // namespace

	TEST_CASE("a_flat_world_is_walkable_everywhere_but_its_rim") {
		const navmesh::Navmesh grid = baked(settings_with(1.0F, navmesh::RADIUS), floor);

		CHECK_EQ(grid.across(), 20U);
		CHECK_EQ(grid.deep(), 20U);
		CHECK(grid.is_open(10, 10));

		// the rim is not: the grid is exactly as big as the world, so its edge
		// is the edge of the ground and an agent with a radius does not stand
		// with half of itself over the drop.
		CHECK_FALSE(grid.is_open(0, 0));
		CHECK_FALSE(grid.is_open(0, 10));
	}

	TEST_CASE("erosion_takes_the_walkable_set_in_by_the_agents_radius") {
		const navmesh::Navmesh wide = baked(settings_with(1.0F, 0.0F), floor);
		const navmesh::Navmesh narrow = baked(settings_with(1.0F, 2.5F), floor);

		CHECK_EQ(wide.walkable(), 400U);
		CHECK(narrow.walkable() < wide.walkable());

		// two and a half cells in, near enough: the chamfer is within six percent
		// of a real distance and the threshold is one comparison.
		CHECK_FALSE(narrow.is_open(2, 10));
		CHECK(narrow.is_open(3, 10));
	}

	TEST_CASE("a_slope_too_steep_to_stand_on_is_not_walkable") {
		// a cliff down the middle: everything past the tenth cell faces sideways
		// rather than up.
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const Vec3 normal =
				at.x > 0.0F ? colby::core::detail::glam_normalized(Vec3(0.9F, 0.436F, 0.0F)) : Vec3(0.0F, 1.0F, 0.0F);
			return navmesh::Column{.height = 0.0F, .normal = normal};
		});

		CHECK(grid.is_open(5, 10));
		CHECK_FALSE(grid.is_open(15, 10));
	}

	TEST_CASE("a_lip_taller_than_a_step_is_not_a_neighbor") {
		navmesh::NavSettings tall = BARE;
		tall.step = 0.35F;
		const navmesh::Navmesh grid = baked(tall, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const float height = at.x > 0.0F ? 0.4F : 0.0F;
			return navmesh::Column{.height = height, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [kind, path] = walked(grid, Vec3(-5.0F, 0.0F, 0.0F), Vec3(5.0F, 0.4F, 0.0F));
		(void)path;

		CHECK(kind == navmesh::PathKind::Partial);

		// and the same wall a hair lower is one.
		const navmesh::Navmesh low = baked(tall, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const float height = at.x > 0.0F ? 0.3F : 0.0F;
			return navmesh::Column{.height = height, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [climbed, low_path] = walked(low, Vec3(-5.0F, 0.0F, 0.0F), Vec3(5.0F, 0.3F, 0.0F));
		(void)low_path;

		CHECK(climbed == navmesh::PathKind::Full);
	}

	TEST_CASE("a_diagonal_through_the_corner_of_a_wall_is_refused") {
		// two blocked cells meeting at a corner. the only straight way past them
		// is between the two, which is a character walking through a wall.
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const bool blocked = (at.x > 0.0F && at.x < 1.0F && at.y > -1.0F && at.y < 0.0F) ||
								 (at.x > -1.0F && at.x < 0.0F && at.y > 0.0F && at.y < 1.0F);
			if (blocked) {
				return std::nullopt;
			}
			return navmesh::Column{.height = 0.0F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});

		CHECK(grid.is_open(10, 10));
		CHECK(grid.is_open(9, 9));
		CHECK_FALSE(grid.is_open(10, 9));
		CHECK_FALSE(grid.is_open(9, 10));

		std::vector<Vec3> path;
		const navmesh::PathKind across = grid.find_path(required(grid.point(9, 9)), required(grid.point(10, 10)), path);

		CHECK(across == navmesh::PathKind::Full);
		CHECK(path.size() > 2U);
	}

	TEST_CASE("the_funnel_pulls_a_straight_corridor_straight") {
		const navmesh::Navmesh grid = baked(BARE, floor);
		const auto [kind, path] = walked(grid, Vec3(-6.0F, 0.0F, 0.0F), Vec3(6.0F, 0.0F, 0.0F));

		CHECK(kind == navmesh::PathKind::Full);
		REQUIRE_EQ(path.size(), 2U);

		// half a cell off the line asked for, because a corner is a cell's middle
		// and the line runs along a cell boundary. what matters is that the two
		// ends agree, which is what straight means here.
		const float wander = path[0].z - path[1].z;

		CHECK(std::fabs(wander) < 1.0e-3F);
		CHECK(std::fabs(path[0].z) <= std::fma(grid.cell(), 0.5F, 1.0e-3F));
	}

	TEST_CASE("a_wall_with_a_gap_is_walked_round_rather_than_through") {
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const bool wall = std::fabs(at.x) < 1.0F && at.y < 6.0F;
			if (wall) {
				return std::nullopt;
			}
			return navmesh::Column{.height = 0.0F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [kind, path] = walked(grid, Vec3(-6.0F, 0.0F, 0.0F), Vec3(6.0F, 0.0F, 0.0F));

		CHECK(kind == navmesh::PathKind::Full);
		CHECK(path.size() >= 3U);
		CHECK(std::ranges::any_of(path, [](const Vec3& point) { return point.z > 5.0F; }));

		// every corner of the answer is somewhere a thing may stand, which is the
		// property a funnel is easiest to get wrong in.
		for (const Vec3& point : path) {
			const auto cell = required(grid.nearest(point));
			const auto middle = required(grid.point(cell.first, cell.second));

			CHECK(colby::core::detail::glam_distance(middle, point) <= grid.cell() * navmesh::detail::CORNER_COST);
		}
	}

	TEST_CASE("a_goal_nothing_can_reach_gives_the_nearest_it_could") {
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const bool wall = std::fabs(at.x) < 1.0F;
			if (wall) {
				return std::nullopt;
			}
			return navmesh::Column{.height = 0.0F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [kind, path] = walked(grid, Vec3(-6.0F, 0.0F, 0.0F), Vec3(6.0F, 0.0F, 0.0F));

		CHECK(kind == navmesh::PathKind::Partial);
		CHECK_FALSE(path.empty());

		for (const Vec3& point : path) {
			CHECK(point.x < 0.0F);
		}
	}

	TEST_CASE("a_world_with_nothing_to_stand_on_has_no_paths") {
		const navmesh::Navmesh grid =
			baked(BARE, [](const Vec2&) -> std::optional<navmesh::Column> { return std::nullopt; });

		CHECK_EQ(grid.walkable(), 0U);

		const auto [kind, path] = walked(grid, Vec3(0.0F), Vec3(5.0F, 0.0F, 5.0F));

		CHECK(kind == navmesh::PathKind::None);
		CHECK(path.empty());
	}

	TEST_CASE("a_bake_with_no_extent_is_empty_rather_than_wrong") {
		const navmesh::Navmesh flat = navmesh::Navmesh::build(BARE, Vec3(0.0F), Vec3(0.0F), floor);

		CHECK(flat.is_empty());
		CHECK_EQ(flat.walkable(), 0U);
		CHECK(walked(flat, Vec3(0.0F), Vec3(1.0F)).first == navmesh::PathKind::None);
	}

	TEST_CASE("a_world_too_big_for_the_ceiling_gets_a_coarser_cell") {
		const Vec3 huge(4000.0F, 0.0F, 4000.0F);
		navmesh::NavSettings coarse = BARE;
		coarse.cell = 0.1F;
		const navmesh::Navmesh grid = navmesh::Navmesh::build(coarse, Vec3(0.0F), huge, floor);

		CHECK(grid.cell() > 0.1F);
		CHECK(grid.len() <= navmesh::MAX_CELLS);
		CHECK(grid.across() <= navmesh::MAX_AXIS);
		CHECK(grid.deep() <= navmesh::MAX_AXIS);
	}

	TEST_CASE("a_number_a_console_can_type_always_means_something") {
		const navmesh::NavSettings nonsense =
			navmesh::NavSettings{
				.cell = std::numeric_limits<float>::quiet_NaN(),
				.radius = std::numeric_limits<float>::infinity(),
				.step = -4.0F,
				.slope = 40.0F,
			}
				.sane();

		CHECK(std::fabs(nonsense.cell - navmesh::CELL) < std::numeric_limits<float>::epsilon());
		CHECK(std::fabs(nonsense.radius - navmesh::RADIUS) < std::numeric_limits<float>::epsilon());
		CHECK(std::fabs(nonsense.step) < std::numeric_limits<float>::epsilon());
		CHECK(std::fabs(nonsense.slope - 1.0F) < std::numeric_limits<float>::epsilon());
	}

	TEST_CASE("the_same_grid_answers_the_same_question_the_same_way") {
		// the property `--link` cannot see and every other spatial structure in
		// this engine keeps: two runs expand the same cells in the same order.
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const bool wall = std::fabs(at.x) < 1.0F && at.y < 4.0F;
			if (wall) {
				return std::nullopt;
			}
			return navmesh::Column{.height = 0.0F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [first, once] = walked(grid, Vec3(-7.0F, 0.0F, -7.0F), Vec3(7.0F, 0.0F, 7.0F));
		const auto [second, again] = walked(grid, Vec3(-7.0F, 0.0F, -7.0F), Vec3(7.0F, 0.0F, 7.0F));

		CHECK(first == second);
		CHECK(once == again);
	}

	TEST_CASE("a_point_off_the_edge_of_the_world_still_finds_a_cell") {
		const navmesh::Navmesh grid = baked(BARE, floor);

		CHECK(grid.nearest(Vec3(-500.0F, 0.0F, 500.0F)).has_value());

		const auto [kind, path] = walked(grid, Vec3(-500.0F, 0.0F, 0.0F), Vec3(5.0F, 0.0F, 0.0F));

		CHECK(kind == navmesh::PathKind::Full);
		CHECK_FALSE(path.empty());
	}

	TEST_CASE("a_path_climbs_a_staircase_it_could_not_jump") {
		// four treads of three tenths each, which is under `step` one at a time
		// and well over it end to end.
		const navmesh::Navmesh grid = baked(BARE, [](const Vec2& at) -> std::optional<navmesh::Column> {
			const float tread = colby::core::detail::rust_clamp(std::floor((at.x + 10.0F) / 5.0F), 0.0F, 3.0F);
			return navmesh::Column{.height = tread * 0.3F, .normal = Vec3(0.0F, 1.0F, 0.0F)};
		});
		const auto [kind, path] = walked(grid, Vec3(-8.0F, 0.0F, 0.0F), Vec3(8.0F, 0.9F, 0.0F));

		CHECK(kind == navmesh::PathKind::Full);
		const bool top = !path.empty() && path.back().y > 0.5F;
		CHECK(top);
	}

} // namespace colby::core::abi
