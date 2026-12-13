#include "core/abi/world.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	namespace {

		bool close(float one, float two, float tolerance = 1.0e-5F) {
			return std::abs(one - two) <= tolerance;
		}

		bool close(const Vec3& one, const Vec3& two, float tolerance = 1.0e-5F) {
			return close(one.x, two.x, tolerance) && close(one.y, two.y, tolerance) && close(one.z, two.z, tolerance);
		}

		constexpr float f32(std::uint32_t bits) {
			return std::bit_cast<float>(bits);
		}

		Vec3 vec3(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
			return {f32(x), f32(y), f32(z)};
		}

		Quat quat(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
			return {f32(w), f32(x), f32(y), f32(z)};
		}

		void check_bits(const Vec3& held, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.x), x);
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.y), y);
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.z), z);
		}

		void check_bits(const Quat& held, std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.x), x);
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.y), y);
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.z), z);
			CHECK_EQ(std::bit_cast<std::uint32_t>(held.w), w);
		}

		/// a pool of half-extents, standing where its top is at `top`.
		Body pool(const Vec3& extents, float top) {
			Body body = Body::create(BodyKind::Static, Shape::cuboid(extents),
									 Transform::at(Vec3(0.0F, top - extents.y, 0.0F)));
			body.water = Water::pool();
			return body;
		}

		BodyId body_at(std::uint32_t index) {
			Bodies bodies;
			BodyId found = BodyId::NONE;
			for (std::uint32_t count = 0; count <= index; ++count) {
				found = bodies.spawn(Body());
			}
			return found;
		}

		struct TraceCalls {
			int rays = 0;
			int shapes = 0;
		};

		TraceResult test_ray(void* context, const Bodies* bodies, const TraceInfo* info) {
			(void)bodies;
			++static_cast<TraceCalls*>(context)->rays;
			TraceResult hit = TraceResult::miss(info->start, info->end);
			hit.hit = true;
			hit.fraction = 0.25F;
			return hit;
		}

		TraceResult test_shape(void* context, const Bodies* bodies, const TraceInfo* info) {
			(void)bodies;
			++static_cast<TraceCalls*>(context)->shapes;
			TraceResult hit = TraceResult::miss(info->start, info->end);
			hit.hit = true;
			hit.fraction = 0.75F;
			return hit;
		}

	} // namespace

	TEST_CASE("a_stale_body_handle_does_not_pick_up_its_successor") {
		Bodies bodies;
		const BodyId first = bodies.spawn(Body());
		REQUIRE(first.is_some());
		CHECK(bodies.despawn(first));
		const BodyId second = bodies.spawn(Body());
		CHECK_EQ(second.index(), first.index());
		CHECK(bodies.get(first) == nullptr);
		CHECK(bodies.get(second) != nullptr);
	}

	TEST_CASE("who_is_in_a_slot_is_the_handle_that_slot_hands_back") {
		Bodies bodies;
		const BodyId first = bodies.spawn(Body());
		CHECK_EQ(bodies.at(first.slot()), first);
		CHECK(bodies.despawn(first));
		const BodyId second = bodies.spawn(Body());
		CHECK_EQ(second.generation(), 2U);
		CHECK_EQ(bodies.at(second.slot()), second);
		CHECK_NE(bodies.at(second.slot()), first);
		CHECK(bodies.despawn(second));
		CHECK_EQ(bodies.at(second.slot()), BodyId::NONE);
		CHECK_EQ(bodies.at(9999), BodyId::NONE);
	}

	TEST_CASE("a_none_handle_resolves_to_nothing_even_in_an_empty_table") {
		const Bodies bodies;
		CHECK(!bodies.alive(BodyId::NONE));
	}

	TEST_CASE("the_body_table_stops_rather_than_growing_without_end") {
		Bodies bodies;
		for (std::size_t count = 0; count < MAX_BODIES; ++count) {
			REQUIRE(bodies.spawn(Body()).is_some());
		}
		CHECK_EQ(bodies.spawn(Body()), BodyId::NONE);
		CHECK_EQ(bodies.size(), MAX_BODIES);
		CHECK_EQ(bodies.capacity_left(), 0U);
	}

	TEST_CASE("iterating_bodies_yields_the_living_and_their_handles") {
		Bodies bodies;
		const BodyId first = bodies.spawn(Body());
		const BodyId second = bodies.spawn(Body());
		CHECK(bodies.despawn(first));
		const std::vector<BodyEntry> entries = bodies.iter();
		REQUIRE_EQ(entries.size(), 1U);
		CHECK_EQ(entries[0].id, second);
		CHECK(entries[0].body != nullptr);
	}

	TEST_CASE("a_rotated_box_is_bounded_by_something_larger_than_itself") {
		Body body = Body::create(BodyKind::Static, Shape::cuboid(Vec3(1.0F, 0.1F, 1.0F)), Transform::IDENTITY);
		auto bounded = body.bounds();
		REQUIRE(bounded.has_value());
		const auto unrotated = bounded.value_or(std::pair{Vec3(-1000.0F), Vec3(-1000.0F)});
		CHECK(close(unrotated.second, Vec3(1.0F, 0.1F, 1.0F)));
		CHECK(close(unrotated.first, -unrotated.second));

		body.transform.rotation = glm::angleAxis(std::numbers::pi_v<float> / 2.0F, Vec3(0.0F, 0.0F, 1.0F));
		bounded = body.bounds();
		REQUIRE(bounded.has_value());
		CHECK(bounded.value_or(std::pair{Vec3(0.0F), Vec3(0.0F)}).second.y >
			  bounded.value_or(std::pair{Vec3(0.0F), Vec3(0.0F)}).second.x);
	}

	TEST_CASE("a_mesh_body_reports_no_bounds_because_this_struct_does_not_know_them") {
		const Body body = Body::create(BodyKind::Static, Shape::mesh_shape(MeshId::CUBE), Transform::IDENTITY);
		CHECK(!body.bounds().has_value());
	}

	TEST_CASE("a_box_fitted_around_bounds_is_half_their_size_and_centered_on_them") {
		const auto [shape, center] = Shape::around(Vec3(-1.0F, 0.0F, -2.0F), Vec3(3.0F, 4.0F, 2.0F));
		CHECK(close(shape.extents, Vec3(2.0F)));
		CHECK(close(center, Vec3(1.0F, 2.0F, 0.0F)));
	}

	TEST_CASE("an_ignore_list_fills_up_rather_than_overflowing") {
		TraceInfo info = TraceInfo::ray(Vec3(0.0F), Vec3(1.0F, 0.0F, 0.0F));
		for (std::uint32_t index = 1; index <= MAX_IGNORED + 4U; ++index) {
			info = info.ignoring(BodyId::at(index, 1));
		}
		CHECK_EQ(info.ignored().size(), MAX_IGNORED);
		CHECK(info.ignores(BodyId::at(1, 1)));
		CHECK(!info.ignores(BodyId::at(static_cast<std::uint32_t>(MAX_IGNORED + 4U), 1)));
	}

	TEST_CASE("a_trace_along_a_direction_reaches_exactly_that_far") {
		const TraceInfo info = TraceInfo::along(Vec3(0.0F), Vec3(0.0F, 0.0F, -3.0F), 10.0F);
		CHECK(close(info.distance(), 10.0F, 1.0e-4F));
		CHECK(close(info.end, Vec3(0.0F, 0.0F, -10.0F), 1.0e-4F));
	}

	TEST_CASE("a_world_nobody_wired_up_reports_a_clean_miss") {
		const World world;
		const TraceResult result = world.trace_ray(TraceInfo::ray(Vec3(0.0F), Vec3(100.0F)));
		CHECK(!result.hit);
		CHECK(close(result.fraction, 1.0F, 1.0e-6F));
		CHECK_EQ(result.body, BodyId::NONE);
	}

	TEST_CASE("the_trace_types_are_the_size_they_look") {
		CHECK_EQ(sizeof(Physics), sizeof(void*) * 3U);
		CHECK_EQ(sizeof(BodyId), sizeof(std::uint64_t));
		CHECK_EQ(sizeof(JointId), sizeof(std::uint64_t));
	}

	TEST_CASE("a_body_pushes_what_it_meets_unless_it_is_told_not_to") {
		const Body solid;
		const Body sensor = Body().sensing();
		CHECK(solid.solid());
		CHECK(!sensor.solid());
		CHECK(!solid.sensor);
	}

	TEST_CASE("a_point_is_inside_a_shape_or_it_is_not_and_a_turned_box_knows_which") {
		Body box = Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY);
		CHECK(box.holds(Vec3(0.0F)));
		CHECK(box.holds(Vec3(0.49F)));
		CHECK(!box.holds(Vec3(0.51F, 0.0F, 0.0F)));

		box.transform.rotation = glm::angleAxis(std::numbers::pi_v<float> / 4.0F, Vec3(0.0F, 1.0F, 0.0F));
		CHECK(!box.holds(Vec3(0.49F, 0.0F, 0.49F)));
		CHECK(box.holds(Vec3(0.69F, 0.0F, 0.0F)));

		const Body ball = Body::create(BodyKind::Static, Shape::ball(2.0F), Transform::IDENTITY);
		CHECK(ball.holds(Vec3(1.9F, 0.0F, 0.0F)));
		CHECK(!ball.holds(Vec3(2.1F, 0.0F, 0.0F)));
		CHECK(!Body::create(BodyKind::Static, Shape::mesh_shape(MeshId::CUBE), Transform::IDENTITY).holds(Vec3(0.0F)));
	}

	TEST_CASE("only_a_body_holding_a_fluid_has_a_surface_and_it_is_the_top_of_it") {
		const std::optional<float> surface = pool(Vec3(4.0F, 1.0F, 4.0F), 3.0F).surface();
		REQUIRE(surface.has_value());
		CHECK(close(surface.value_or(-1000.0F), 3.0F));
		CHECK(!Body().surface().has_value());

		Body soup = Body::create(BodyKind::Static, Shape::mesh_shape(MeshId::CUBE), Transform::IDENTITY);
		soup.water = Water::pool();
		CHECK(!soup.surface().has_value());
	}

	TEST_CASE("how_much_of_a_standing_box_is_under_is_the_fraction_of_its_own_height") {
		Bodies bodies;
		bodies.spawn(pool(Vec3(8.0F, 4.0F, 8.0F), 4.0F));
		const auto at = [&bodies](float bottom) {
			return bodies.submersion(Vec3(0.0F, bottom, 0.0F), Vec3(0.4F, bottom + 2.0F, 0.4F));
		};

		CHECK(close(at(4.0F), 0.0F));
		CHECK(close(at(3.0F), 0.5F));
		CHECK(close(at(2.5F), 0.75F));
		CHECK(close(at(0.0F), 1.0F));
		CHECK(close(bodies.submersion(Vec3(40.0F, 0.0F, 0.0F), Vec3(40.4F, 2.0F, 0.4F)), 0.0F));
	}

	TEST_CASE("two_fluids_over_one_box_answer_with_the_deeper_reading") {
		Bodies shallow;
		shallow.spawn(pool(Vec3(8.0F, 1.0F, 8.0F), 1.0F));
		shallow.spawn(pool(Vec3(8.0F, 4.0F, 8.0F), 4.0F));

		Bodies other_way;
		other_way.spawn(pool(Vec3(8.0F, 4.0F, 8.0F), 4.0F));
		other_way.spawn(pool(Vec3(8.0F, 1.0F, 8.0F), 1.0F));

		const Vec3 low(0.0F, 2.0F, 0.0F);
		const Vec3 high(0.4F, 4.0F, 0.4F);
		CHECK(close(shallow.submersion(low, high), 1.0F));
		CHECK(close(shallow.submersion(low, high), other_way.submersion(low, high), 1.0e-6F));
	}

	TEST_CASE("what_fluid_is_at_a_point_is_the_body_that_holds_it_or_nothing") {
		Bodies bodies;
		const BodyId deep = bodies.spawn(pool(Vec3(8.0F, 4.0F, 8.0F), 4.0F));
		const auto found = bodies.fluid_at(Vec3(0.0F, 2.0F, 0.0F));
		REQUIRE(found.has_value());
		const auto fluid = found.value_or(std::pair{BodyId::NONE, Water::NONE});
		CHECK_EQ(fluid.first, deep);
		CHECK(close(fluid.second.density, Water::pool().density, 1.0e-6F));
		CHECK(!bodies.fluid_at(Vec3(0.0F, 5.0F, 0.0F)).has_value());
		CHECK(!bodies.fluid_at(Vec3(40.0F, 2.0F, 0.0F)).has_value());

		Bodies dry;
		dry.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(8.0F)), Transform::IDENTITY));
		CHECK(!dry.fluid_at(Vec3(0.0F)).has_value());
	}

	TEST_CASE("the_bodys_table_carries_every_field_water_has") {
		for (const Field<Water>& entry : WATER_FIELDS) {
			const std::string dotted = std::string("water.") + entry.name;
			bool found = false;
			std::size_t water_rows = 0;
			for (const Field<Body>& row : BODY_FIELDS) {
				if (dotted == row.name) {
					found = true;
				}
				if (std::string_view(row.name).starts_with("water.")) {
					++water_rows;
				}
			}
			CHECK(found);
			CHECK_EQ(water_rows, std::size(WATER_FIELDS));
		}
	}

	TEST_CASE("a_body_that_holds_a_fluid_pushes_nothing_either") {
		Body water = Body::create(BodyKind::Static, Shape::UNIT, Transform::IDENTITY);
		water.water = Water::pool();
		CHECK(!water.solid());
		CHECK(!water.sensor);
		CHECK(Body().solid());
	}

	TEST_CASE("a_sensor_is_still_whatever_kind_it_was") {
		const Body body = Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F).sensing();
		CHECK(body.movable());
		CHECK(!body.solid());
		CHECK(body.kind == BodyKind::Dynamic);
	}

	TEST_CASE("a_body_belongs_to_nobody_until_something_claims_it") {
		CHECK_EQ(Body().owner, net::PeerId::NONE);
		CHECK_EQ(Body::dynamic(Shape::UNIT, Transform::IDENTITY, 1.0F).owner, net::PeerId::NONE);
		CHECK(Body().role(net::PeerId::HOST) == net::Role::Authority);
	}

	TEST_CASE("a_body_answers_the_peer_that_is_asking") {
		const net::PeerId mine = net::PeerId::at(1, 1);
		const net::PeerId theirs = net::PeerId::at(2, 1);
		// NOLINTNEXTLINE(misc-const-correctness) owner is assigned after construction as the api usage under test
		Body body;
		body.owner = mine;

		CHECK(body.role(mine) == net::Role::AutonomousProxy);
		CHECK(body.role(theirs) == net::Role::SimulatedProxy);
		CHECK(body.role(net::PeerId::HOST) == net::Role::Authority);

		const Body nobodys;
		CHECK(nobodys.role(mine) == net::Role::SimulatedProxy);
		CHECK(nobodys.role(net::PeerId::HOST) == net::Role::Authority);
		CHECK(net::role_local(net::Role::AutonomousProxy));
		CHECK(net::role_local(net::Role::Authority));
		CHECK(!net::role_local(net::Role::SimulatedProxy));
	}

	TEST_CASE("what_is_inside_a_sensor_skips_what_has_died_since") {
		Bodies bodies;
		const BodyId sensor = bodies.spawn(Body().sensing());
		const BodyId standing = bodies.spawn(Body());
		const BodyId leaving = bodies.spawn(Body());
		bodies.overlapped(Overlap{.sensor = sensor, .body = standing});
		bodies.overlapped(Overlap{.sensor = sensor, .body = leaving});
		CHECK(bodies.despawn(leaving));

		const std::vector<BodyId> found = bodies.inside(sensor);
		REQUIRE_EQ(found.size(), 1U);
		CHECK_EQ(found[0], standing);
		CHECK_EQ(bodies.overlaps().size(), 2U);
	}

	TEST_CASE("inside_answers_about_the_sensor_it_was_asked_about") {
		Bodies bodies;
		const BodyId first = bodies.spawn(Body().sensing());
		const BodyId second = bodies.spawn(Body().sensing());
		const BodyId prop = bodies.spawn(Body());
		bodies.overlapped(Overlap{.sensor = first, .body = prop});
		CHECK_EQ(bodies.inside(first).size(), 1U);
		CHECK_EQ(bodies.inside(second).size(), 0U);
	}

	TEST_CASE("the_overlap_list_stops_rather_than_growing_without_end") {
		Bodies bodies;
		const BodyId sensor = bodies.spawn(Body().sensing());
		for (std::size_t count = 0; count < MAX_OVERLAPS + 8U; ++count) {
			bodies.overlapped(Overlap{.sensor = sensor, .body = BodyId::at(1, 1)});
		}
		CHECK_EQ(bodies.overlaps().size(), MAX_OVERLAPS);
	}

	TEST_CASE("overlaps_outlive_the_step_edges_beside_them") {
		Bodies bodies;
		const BodyId sensor = bodies.spawn(Body().sensing());
		const BodyId prop = bodies.spawn(Body());
		bodies.touched(Touch{
			.first = sensor,
			.second = prop,
			.kind = TouchKind::Began,
			.point = Vec3(0.0F),
			.normal = Vec3(0.0F),
		});
		bodies.overlapped(Overlap{.sensor = sensor, .body = prop});
		bodies.end_step();
		CHECK(bodies.touches().empty());
		CHECK_EQ(bodies.overlaps().size(), 1U);
		bodies.forget_overlaps();
		CHECK(bodies.overlaps().empty());
	}

	TEST_CASE("a_layer_bit_wraps_rather_than_shifting_off_the_end") {
		CHECK_EQ(Layers::bit(0), 1U);
		CHECK_EQ(Layers::bit(31), 1U << 31U);
		CHECK_EQ(Layers::bit(32), 1U);
	}

	TEST_CASE("two_bodies_that_say_nothing_about_layers_still_meet") {
		CHECK(Layers::DEFAULT.meets(Layers::DEFAULT));
		CHECK(Layers::ALL.meets(Layers::DEFAULT));
	}

	TEST_CASE("narrowing_one_side_alone_is_enough_to_separate_a_pair") {
		const Layers prop = Layers::single(0);
		const Layers ghost = Layers::single(1).interacting(Layers::bit(1));
		CHECK(!ghost.meets(prop));
		CHECK(!prop.meets(ghost));
	}

	TEST_CASE("layers_that_overlap_in_both_directions_meet") {
		const Layers player = Layers::of(Layers::bit(0), Layers::bit(1) | Layers::bit(2));
		const Layers wall = Layers::of(Layers::bit(1), Layers::bit(0));
		CHECK(player.meets(wall));
		CHECK(wall.meets(player));
	}

	TEST_CASE("a_zeroed_layers_is_inert_rather_than_universal") {
		CHECK(!Layers::NONE.meets(Layers::ALL));
		CHECK(!Layers::ALL.meets(Layers::NONE));
		CHECK(!Layers::NONE.meets(Layers::NONE));
	}

	TEST_CASE("a_body_is_on_layer_zero_and_a_trace_is_on_all_of_them") {
		CHECK_EQ(Body().layers, Layers::DEFAULT);
		CHECK_EQ(TraceInfo::ray(Vec3(0.0F), Vec3(1.0F, 0.0F, 0.0F)).layers, Layers::ALL);
		CHECK_EQ(TraceInfo::swept(Vec3(0.0F), Vec3(1.0F, 0.0F, 0.0F), Vec3(0.5F)).layers, Layers::ALL);
	}

	TEST_CASE("a_body_carries_a_name_and_a_reused_slot_does_not_inherit_it") {
		Bodies bodies;
		const BodyId old = bodies.spawn(Body());
		CHECK_EQ(bodies.name(old), "");
		CHECK(bodies.set_name(old, "floor"));
		CHECK_EQ(bodies.name(old), "floor");
		CHECK(bodies.despawn(old));
		const BodyId current = bodies.spawn(Body());
		CHECK_EQ(bodies.name(old), "");
		CHECK_EQ(bodies.name(current), "");
		CHECK(!bodies.set_name(old, "ghost"));
	}

	TEST_CASE("body_restore_rebuilds_slots_generations_and_the_free_list") {
		Bodies bodies;
		const std::array<std::uint32_t, 4> generations{3, 4, 0, 9};
		const std::array entries{
			BodyRestoreEntry{
				.slot = 1,
				.body = Body::dynamic(Shape::UNIT, Transform::at(Vec3(1.0F, 0.0F, 0.0F)), 2.0F),
			},
			BodyRestoreEntry{.slot = 3, .body = Body()},
		};
		const std::vector<BodyId> handles = bodies.restore(generations, entries);
		REQUIRE_EQ(handles.size(), 2U);
		CHECK_EQ(handles[0].slot(), 1U);
		CHECK_EQ(handles[0].generation(), 4U);
		CHECK_EQ(handles[1].generation(), 9U);
		CHECK_EQ(bodies.slots(), 4U);
		CHECK_EQ(bodies.size(), 2U);

		const BodyId grown = bodies.spawn(Body());
		CHECK_EQ(grown.slot(), 2U);
		CHECK_EQ(grown.generation(), 1U);
		const BodyId grafted = bodies.graft(5, 7, Body());
		CHECK_EQ(grafted.slot(), 5U);
		CHECK_EQ(grafted.generation(), 7U);
		CHECK_EQ(bodies.at(5), grafted);
		CHECK_EQ(bodies.graft(5, 8, Body()), BodyId::NONE);
	}

	TEST_CASE("forces_accumulate_wake_and_are_refused_for_what_the_solver_does_not_move") {
		Bodies bodies;
		Body sleeping = Body::dynamic(Shape::UNIT, Transform::at(Vec3(1.0F, 0.0F, 0.0F)), 2.0F);
		sleeping.sleeping = true;
		const BodyId dynamic = bodies.spawn(sleeping);
		const BodyId fixed = bodies.spawn(Body());

		CHECK(bodies.apply_force(dynamic, Vec3(1.0F, 0.0F, 0.0F)));
		CHECK(bodies.apply_torque(dynamic, Vec3(0.0F, 1.0F, 0.0F)));
		CHECK(bodies.apply_force_at(dynamic, Vec3(0.0F, 0.0F, 2.0F), Vec3(2.0F, 0.0F, 0.0F)));
		const Body* body = bodies.get(dynamic);
		REQUIRE(body != nullptr);
		CHECK(!body->sleeping);
		CHECK(close(body->force, Vec3(1.0F, 0.0F, 2.0F)));
		CHECK(close(body->torque, Vec3(0.0F, -1.0F, 0.0F)));
		CHECK(!bodies.apply_force(fixed, Vec3(1.0F, 0.0F, 0.0F)));
		CHECK(!bodies.apply_force(BodyId::NONE, Vec3(1.0F, 0.0F, 0.0F)));

		bodies.forget_forces();
		CHECK(close(body->force, Vec3(0.0F)));
		CHECK(close(body->torque, Vec3(0.0F)));
	}

	TEST_CASE("touches_stop_at_their_bound_and_touch_knows_its_other_body") {
		Bodies bodies;
		const BodyId one = BodyId::at(3, 1);
		const BodyId two = BodyId::at(4, 1);
		for (std::size_t count = 0; count < MAX_TOUCHES + 8U; ++count) {
			bodies.touched(Touch{
				.first = one,
				.second = two,
				.kind = TouchKind::Began,
				.point = Vec3(0.0F),
				.normal = Vec3(0.0F),
			});
		}
		CHECK_EQ(bodies.touches().size(), MAX_TOUCHES);
		const Touch touch{
			.first = one,
			.second = two,
			.kind = TouchKind::Ended,
			.point = Vec3(0.0F),
			.normal = Vec3(0.0F),
		};
		CHECK(touch.names(one));
		CHECK(touch.names(two));
		CHECK_EQ(touch.other(one), two);
		CHECK_EQ(touch.other(two), one);
		CHECK_EQ(touch.other(BodyId::at(9, 1)), BodyId::NONE);
	}

	TEST_CASE("kind_words_round_trip_for_water_shapes_and_bodies") {
		for (std::uint32_t index = 0; index < WATER_KIND_WORDS.size(); ++index) {
			const auto kind = water_kind_at(index);
			REQUIRE(kind.has_value());
			CHECK_EQ(water_kind_index(kind.value_or(WaterKind::None)), index);
			CHECK_EQ(water_kind_word(kind.value_or(WaterKind::None)), WATER_KIND_WORDS.at(index));
		}
		CHECK(!water_kind_at(static_cast<std::uint32_t>(WATER_KIND_WORDS.size())).has_value());

		for (std::uint32_t index = 0; index < SHAPE_KIND_WORDS.size(); ++index) {
			const auto kind = shape_kind_at(index);
			REQUIRE(kind.has_value());
			CHECK_EQ(shape_kind_index(kind.value_or(ShapeKind::Box)), index);
			CHECK_EQ(shape_kind_word(kind.value_or(ShapeKind::Box)), SHAPE_KIND_WORDS.at(index));
		}
		CHECK(!shape_kind_at(static_cast<std::uint32_t>(SHAPE_KIND_WORDS.size())).has_value());

		for (std::uint32_t index = 0; index < BODY_KIND_WORDS.size(); ++index) {
			const auto kind = body_kind_at(index);
			REQUIRE(kind.has_value());
			CHECK_EQ(body_kind_index(kind.value_or(BodyKind::Static)), index);
			CHECK_EQ(body_kind_word(kind.value_or(BodyKind::Static)), BODY_KIND_WORDS.at(index));
		}
		CHECK(!body_kind_at(static_cast<std::uint32_t>(BODY_KIND_WORDS.size())).has_value());
	}

	TEST_CASE("water_defaults_fields_and_flow_match_the_rust_derivations") {
		CHECK(!Water::NONE.is_wet());
		CHECK_EQ(Water(), Water::NONE);
		CHECK(Water::pool().is_wet());
		CHECK(close(Water::pool().density, Water::NONE.density));
		CHECK(close(Water::pool().damp, Water::NONE.damp));
		CHECK(close(Water::pool().linear_drag, Water::NONE.linear_drag));

		const float submerged = 1.0F / WATER_DENSITY;
		CHECK(close(submerged, 0.5F, 1.0e-7F));

		const float critical = 2.0F * std::sqrt(1.0F * WATER_DENSITY * 1.0F * 9.81F);
		const float ours = WATER_DAMP * WATER_DENSITY * 1.0F * 0.5F;
		CHECK(ours < critical);
		CHECK(ours > critical * 0.9F);

		Water running = Water::pool();
		running.flow = Vec3(3.0F, 0.0F, 0.0F);
		CHECK_EQ(running.against(Vec3(3.0F, 0.0F, 0.0F)), Vec3(0.0F));
		CHECK_EQ(running.against(Vec3(0.0F)), Vec3(-3.0F, 0.0F, 0.0F));

		Water water = Water::NONE;
		for (const Field<Water>& entry : WATER_FIELDS) {
			Value written;
			if (entry.kind.tag == KindTag::Word) {
				written = Value::Word(static_cast<std::uint32_t>(entry.kind.list.size()) - 1U);
			} else if (entry.kind.tag == KindTag::Float) {
				written = Value::Float(0.75F);
			} else if (entry.kind.tag == KindTag::Vec3) {
				written = Value::Vec3(Vec3(0.25F, 0.5F, 0.75F));
			} else {
				FAIL("water has no field of this kind");
			}
			CHECK(entry.set(water, written));
			CHECK_EQ(entry.get(water), written);
		}
		CHECK(water.kind == WaterKind::Volume);
	}

	TEST_CASE("body_fields_read_write_layers_and_nested_water") {
		// NOLINTNEXTLINE(misc-const-correctness) the field table writes through a function pointer
		Body body;
		for (const Field<Body>& entry : BODY_FIELDS) {
			if (std::string_view(entry.name) == "layers.layer") {
				CHECK(entry.set(body, Value::Int(3)));
				CHECK_EQ(entry.get(body), Value::Int(3));
				CHECK(!entry.set(body, Value::Int(-1)));
				CHECK(!entry.set(body, Value::Float(1.0F)));
			}
			if (std::string_view(entry.name) == "water.kind") {
				CHECK(entry.set(body, Value::Word(1)));
				CHECK_EQ(body.water.kind, WaterKind::Volume);
			}
		}
	}

	TEST_CASE("a_stale_joint_handle_does_not_pick_up_its_successor") {
		Joints joints;
		const JointId first = joints.spawn(Joint());
		CHECK(joints.despawn(first));
		const JointId second = joints.spawn(Joint());
		CHECK_EQ(second.slot(), first.slot());
		CHECK(joints.get(first) == nullptr);
		CHECK(joints.get(second) != nullptr);
	}

	TEST_CASE("breaking_everything_that_holds_a_body_leaves_the_rest_alone") {
		Joints joints;
		const BodyId one = body_at(0);
		const BodyId other = body_at(1);
		const BodyId spare = body_at(2);
		joints.spawn(Joint::weld(one, other, {Vec3(0.0F), Vec3(0.0F)}));
		joints.spawn(Joint::rope(other, one, {Vec3(0.0F), Vec3(0.0F)}, 1.0F));
		const JointId untouched = joints.spawn(Joint::weld(other, spare, {Vec3(0.0F), Vec3(0.0F)}));

		CHECK_EQ(joints.forget(one), 2U);
		CHECK_EQ(joints.size(), 1U);
		CHECK(joints.get(untouched) != nullptr);
	}

	TEST_CASE("the_joint_table_stops_rather_than_growing_without_end") {
		Joints joints;
		for (std::size_t count = 0; count < MAX_JOINTS; ++count) {
			REQUIRE(joints.spawn(Joint()).is_some());
		}
		CHECK_EQ(joints.spawn(Joint()), JointId::NONE);
	}

	TEST_CASE("each_joint_kind_knows_how_many_constraints_it_is") {
		const std::pair anchors{Vec3(0.0F), Vec3(0.0F)};
		CHECK_EQ(Joint::rope(BodyId::NONE, BodyId::NONE, anchors, 1.0F).constraints(), 1U);
		CHECK_EQ(Joint::weld(BodyId::NONE, BodyId::NONE, anchors).constraints(), 6U);
		CHECK_EQ(Joint::axis_of(BodyId::NONE, BodyId::NONE, anchors, Vec3(0.0F, 1.0F, 0.0F)).constraints(), 5U);
		CHECK_EQ(Joint::ball(BodyId::NONE, BodyId::NONE, anchors).constraints(), 3U);
	}

	TEST_CASE("a_ball_is_a_weld_with_nothing_said_about_the_angle") {
		const std::pair anchors{Vec3(1.0F, 0.0F, 0.0F), Vec3(-1.0F, 0.0F, 0.0F)};
		const Joint ball = Joint::ball(BodyId::NONE, BodyId::NONE, anchors);
		const Joint weld = Joint::weld(BodyId::NONE, BodyId::NONE, anchors);
		CHECK(ball.kind == JointKind::Ball);
		CHECK_EQ(ball.first_anchor, weld.first_anchor);
		CHECK_EQ(ball.second_anchor, weld.second_anchor);
		Joint as_weld = ball;
		as_weld.kind = JointKind::Weld;
		CHECK_EQ(as_weld, weld);
	}

	TEST_CASE("a_zeroed_joint_handle_refers_to_nothing") {
		const Joints joints;
		CHECK(!joints.alive(JointId::NONE));
		CHECK(joints.is_empty());
	}

	TEST_CASE("a_joint_carries_a_name_and_a_reused_slot_does_not_inherit_it") {
		Joints joints;
		const std::pair anchors{Vec3(0.0F), Vec3(0.0F, 1.0F, 0.0F)};
		const Joint rope = Joint::rope(BodyId::NONE, BodyId::NONE, anchors, 1.0F);
		const JointId old = joints.spawn(rope);
		CHECK_EQ(joints.name(old), "");
		CHECK(joints.set_name(old, "rope"));
		CHECK_EQ(joints.name(old), "rope");
		CHECK(joints.despawn(old));
		const JointId current = joints.spawn(rope);
		CHECK_EQ(joints.name(old), "");
		CHECK_EQ(joints.name(current), "");
		CHECK(!joints.set_name(old, "ghost"));
	}

	TEST_CASE("joint_restore_and_graft_follow_the_body_table_discipline") {
		Joints joints;
		const std::array<std::uint32_t, 4> generations{3, 4, 0, 9};
		const std::array entries{
			JointRestoreEntry{
				.slot = 1,
				.joint = Joint::rope(BodyId::NONE, BodyId::NONE, {Vec3(0.0F), Vec3(0.0F)}, 2.0F),
			},
			JointRestoreEntry{.slot = 3, .joint = Joint()},
		};
		const std::vector<JointId> handles = joints.restore(generations, entries);
		REQUIRE_EQ(handles.size(), 2U);
		CHECK_EQ(handles[0].slot(), 1U);
		CHECK_EQ(handles[0].generation(), 4U);
		CHECK_EQ(handles[1].generation(), 9U);
		CHECK_EQ(joints.slots(), 4U);
		CHECK_EQ(joints.size(), 2U);

		const JointId grown = joints.spawn(Joint());
		CHECK_EQ(grown.slot(), 2U);
		CHECK_EQ(grown.generation(), 1U);
		const JointId grafted = joints.graft(5, 7, Joint());
		CHECK_EQ(grafted.slot(), 5U);
		CHECK_EQ(grafted.generation(), 7U);
		CHECK_EQ(joints.graft(5, 8, Joint()), JointId::NONE);
	}

	TEST_CASE("joint_constructors_defaults_modifiers_and_fields_match_the_rust_record") {
		const BodyId first = BodyId::at(1, 1);
		const BodyId second = BodyId::at(2, 1);
		const std::pair anchors{Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F)};
		const Joint joint = Joint::rope(first, second, anchors, 2.5F).sprung(4.0F, 0.5F).capped(8.0F, 9.0F).touching();
		CHECK(joint.kind == JointKind::Rope);
		CHECK_EQ(joint.first, first);
		CHECK_EQ(joint.second, second);
		CHECK_EQ(joint.first_anchor, anchors.first);
		CHECK_EQ(joint.second_anchor, anchors.second);
		CHECK_EQ(joint.axis, Vec3(0.0F, 1.0F, 0.0F));
		CHECK_EQ(joint.rest, Quat(1.0F, 0.0F, 0.0F, 0.0F));
		CHECK(close(joint.length, 2.5F));
		CHECK(close(joint.stiffness, 4.0F));
		CHECK(close(joint.damping, 0.5F));
		CHECK(close(joint.max_impulse, 8.0F));
		CHECK(close(joint.max_torque, 9.0F));
		CHECK(joint.collide);

		CHECK(close(Joint().stiffness, Joint::RIGID));
		CHECK(close(Joint().damping, Joint::DAMPING));
		CHECK(close(Joint().max_impulse, Joint::NO_CEILING));
		CHECK(close(Joint().max_torque, Joint::NO_CEILING));
		CHECK(!Joint().collide);

		for (std::uint32_t index = 0; index < JOINT_KIND_WORDS.size(); ++index) {
			const auto kind = joint_kind_at(index);
			REQUIRE(kind.has_value());
			CHECK_EQ(joint_kind_index(kind.value_or(JointKind::Rope)), index);
			CHECK_EQ(joint_kind_word(kind.value_or(JointKind::Rope)), JOINT_KIND_WORDS.at(index));
		}
		CHECK(!joint_kind_at(static_cast<std::uint32_t>(JOINT_KIND_WORDS.size())).has_value());

		// NOLINTNEXTLINE(misc-const-correctness) the field table writes through a function pointer
		Joint written;
		for (const Field<Joint>& entry : JOINT_FIELDS) {
			if (entry.kind.tag == KindTag::Word) {
				CHECK(entry.set(written, Value::Word(3)));
				CHECK_EQ(entry.get(written), Value::Word(3));
			} else if (entry.kind.tag == KindTag::Float) {
				CHECK(entry.set(written, Value::Float(0.75F)));
				CHECK_EQ(entry.get(written), Value::Float(0.75F));
			} else if (entry.kind.tag == KindTag::Bool) {
				CHECK(entry.set(written, Value::Bool(true)));
				CHECK_EQ(entry.get(written), Value::Bool(true));
			} else if (entry.kind.tag == KindTag::Vec3) {
				CHECK(entry.set(written, Value::Vec3(Vec3(0.25F, 0.5F, 0.75F))));
				CHECK_EQ(entry.get(written), Value::Vec3(Vec3(0.25F, 0.5F, 0.75F)));
			} else if (entry.kind.tag == KindTag::Quat) {
				CHECK(entry.set(written, Value::Quat(Quat(1.0F, 0.0F, 0.0F, 0.0F))));
				CHECK_EQ(entry.get(written), Value::Quat(Quat(1.0F, 0.0F, 0.0F, 0.0F)));
			}
		}
	}

	TEST_CASE("installed_physics_answers_ray_and_shape_through_their_own_entries") {
		World world;
		TraceCalls calls;
		world.install_physics(Physics::create(&calls, test_ray, test_shape));
		const TraceInfo info = TraceInfo::ray(Vec3(0.0F), Vec3(1.0F, 0.0F, 0.0F));
		const TraceResult ray = world.trace_ray(info);
		const TraceResult shape = world.trace_box(info);
		CHECK(ray.hit);
		CHECK(close(ray.fraction, 0.25F));
		CHECK(shape.hit);
		CHECK(close(shape.fraction, 0.75F));
		CHECK_EQ(calls.rays, 1);
		CHECK_EQ(calls.shapes, 1);
	}

	TEST_CASE("attach_body_impulse_and_teleport_follow_the_world_rules") {
		World world;
		const EntityId entity = world.entities.spawn_at(Transform::at(Vec3(1.0F, 2.0F, 3.0F)));
		const BodyId body = world.attach_body(entity, BodyKind::Dynamic, Shape::UNIT);
		REQUIRE(body.is_some());
		const Body* held = world.bodies.get(body);
		REQUIRE(held != nullptr);
		CHECK_EQ(held->entity, entity);
		CHECK(close(held->transform.position, Vec3(1.0F, 2.0F, 3.0F)));

		world.dt = 0.5F;
		CHECK(world.apply_impulse(body, Vec3(0.0F, 2.0F, 0.0F), Vec3(2.0F, 2.0F, 3.0F)));
		CHECK(close(held->force, Vec3(0.0F, 4.0F, 0.0F)));
		world.dt = 0.0F;
		CHECK(!world.apply_impulse(body, Vec3(1.0F), Vec3(0.0F)));

		const Transform jumped = Transform::at(Vec3(9.0F, 8.0F, 7.0F));
		CHECK(world.teleport_body(body, jumped));
		CHECK(close(held->transform.position, Vec3(9.0F, 8.0F, 7.0F)));
		const auto placed = world.entities.placed(entity);
		REQUIRE(placed.has_value());
		CHECK(close(placed.value_or(Transform::at(Vec3(-1000.0F))).position, Vec3(9.0F, 8.0F, 7.0F)));
		CHECK(!world.teleport_body(BodyId::NONE, jumped));
	}

	TEST_CASE("rotated_bounds_are_bit_exact_with_the_rust_golden_harness") {
		struct Case {
			Quat rotation;
			Vec3 extents;
			Vec3 scale;
			Vec3 position;
			std::array<std::uint32_t, 3> low{};
			std::array<std::uint32_t, 3> high{};
		};

		const Quat identity = quat(0x00000000U, 0x00000000U, 0x00000000U, 0x3f800000U);
		const Quat z90 = quat(0x00000000U, 0x00000000U, 0x3f3504f3U, 0x3f3504f3U);
		const Quat arb = quat(0x3e41e727U, 0xbe41e727U, 0x3f0144c4U, 0x3f520fbeU);
		const Quat neg = quat(0xbf03ef29U, 0x3f03ef29U, 0xbe95443cU, 0x3f1e987fU);
		// NOLINTBEGIN(modernize-use-designated-initializers,readability-trailing-comma)
		// dense positional rows keep the baked rust bit vectors reviewable as data;
		// this table is test evidence rather than an api structure.
		const std::array cases{
			Case{identity,
				 Vec3(0.5F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf000000U, 0xbf000000U, 0xbf000000U},
				 {0x3f000000U, 0x3f000000U, 0x3f000000U}},
			Case{identity,
				 Vec3(1.0F, 0.1F, 1.0F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf800000U, 0xbdcccccdU, 0xbf800000U},
				 {0x3f800000U, 0x3dcccccdU, 0x3f800000U}},
			Case{identity,
				 Vec3(0.75F, 0.25F, 1.5F),
				 Vec3(2.0F, -3.0F, 0.5F),
				 Vec3(4.0F, -2.0F, 7.0F),
				 {0x40200000U, 0xc0300000U, 0x40c80000U},
				 {0x40b00000U, 0xbfa00000U, 0x40f80000U}},
			Case{identity,
				 Vec3(1.25F, 0.125F, 0.625F),
				 Vec3(-0.75F, 1.5F, 2.25F),
				 Vec3(-3.5F, 0.25F, 9.0F),
				 {0xc08e0000U, 0x3d800000U, 0x40f30000U},
				 {0xc0240000U, 0x3ee00000U, 0x41268000U}},
			Case{z90,
				 Vec3(0.5F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf000000U, 0xbf000000U, 0xbf000000U},
				 {0x3f000000U, 0x3f000000U, 0x3f000000U}},
			Case{z90,
				 Vec3(1.0F, 0.1F, 1.0F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbdccccd4U, 0xbf7fffffU, 0xbf800000U},
				 {0x3dccccd4U, 0x3f7fffffU, 0x3f800000U}},
			Case{z90,
				 Vec3(0.75F, 0.25F, 1.5F),
				 Vec3(2.0F, -3.0F, 0.5F),
				 Vec3(4.0F, -2.0F, 7.0F),
				 {0x40500000U, 0xc0600000U, 0x40c80000U},
				 {0x40980000U, 0xbf000002U, 0x40f80000U}},
			Case{z90,
				 Vec3(1.25F, 0.125F, 0.625F),
				 Vec3(-0.75F, 1.5F, 2.25F),
				 Vec3(-3.5F, 0.25F, 9.0F),
				 {0xc06c0000U, 0xbf2fffffU, 0x40f30000U},
				 {0xc0540000U, 0x3f980000U, 0x41268000U}},
			Case{arb,
				 Vec3(0.5F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf56b178U, 0xbf38187aU, 0xbf3d31faU},
				 {0x3f56b178U, 0x3f38187aU, 0x3f3d31faU}},
			Case{arb,
				 Vec3(1.0F, 0.1F, 1.0F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf7efae6U, 0xbf87e786U, 0xbf835da1U},
				 {0x3f7efae6U, 0x3f87e786U, 0x3f835da1U}},
			Case{arb,
				 Vec3(0.75F, 0.25F, 1.5F),
				 Vec3(2.0F, -3.0F, 0.5F),
				 Vec3(4.0F, -2.0F, 7.0F),
				 {0x401b690dU, 0xc0704146U, 0x40b9a84aU},
				 {0x40b24b7aU, 0xbe7beb98U, 0x41032bdbU}},
			Case{arb,
				 Vec3(1.25F, 0.125F, 0.625F),
				 Vec3(-0.75F, 1.5F, 2.25F),
				 Vec3(-3.5F, 0.25F, 9.0F),
				 {0xc097ae68U, 0xbf573404U, 0x40f2db48U},
				 {0xc010a330U, 0x3fab9a02U, 0x4126925cU}},
			Case{neg,
				 Vec3(0.5F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf43bfe8U, 0xbf34343eU, 0xbf2b75adU},
				 {0x3f43bfe8U, 0x3f34343eU, 0x3f2b75adU}},
			Case{neg,
				 Vec3(1.0F, 0.1F, 1.0F),
				 Vec3(1.0F),
				 Vec3(0.0F),
				 {0xbf39e223U, 0xbf91c821U, 0xbf8483eaU},
				 {0x3f39e223U, 0x3f91c821U, 0x3f8483eaU}},
			Case{neg,
				 Vec3(0.75F, 0.25F, 1.5F),
				 Vec3(2.0F, -3.0F, 0.5F),
				 Vec3(4.0F, -2.0F, 7.0F),
				 {0x40284052U, 0xc04bbc63U, 0x40a95065U},
				 {0x40abdfd7U, 0xbf510e74U, 0x410b57cdU}},
			Case{neg,
				 Vec3(1.25F, 0.125F, 0.625F),
				 Vec3(-0.75F, 1.5F, 2.25F),
				 Vec3(-3.5F, 0.25F, 9.0F),
				 {0xc08d8808U, 0xbfa49967U, 0x40fefdc6U},
				 {0xc024efefU, 0x3fe49967U, 0x4120811dU}},
		};

		// NOLINTEND(modernize-use-designated-initializers,readability-trailing-comma)

		for (const Case& one : cases) {
			Transform transform = Transform::IDENTITY;
			transform.rotation = one.rotation;
			transform.scale = one.scale;
			transform.position = one.position;
			const Body body = Body::create(BodyKind::Static, Shape::cuboid(one.extents), transform);
			const auto bounded = body.bounds();
			REQUIRE(bounded.has_value());
			const auto box = bounded.value_or(std::pair{Vec3(0.0F), Vec3(0.0F)});
			check_bits(box.first, one.low.at(0), one.low.at(1), one.low.at(2));
			check_bits(box.second, one.high.at(0), one.high.at(1), one.high.at(2));
		}
	}

	TEST_CASE("quaternion_vector_rotation_and_trace_direction_are_bit_exact_with_rust") {
		const std::array rotations{
			quat(0x00000000U, 0x00000000U, 0x00000000U, 0x3f800000U),
			quat(0x00000000U, 0x00000000U, 0x3f3504f3U, 0x3f3504f3U),
			quat(0x3e41e727U, 0xbe41e727U, 0x3f0144c4U, 0x3f520fbeU),
			quat(0xbf03ef29U, 0x3f03ef29U, 0xbe95443cU, 0x3f1e987fU),
		};
		const std::array expected{
			vec3(0x3e9eb852U, 0xbe2e147bU, 0x3f07ae14U),
			vec3(0xbe2e147bU, 0xbe9eb852U, 0x3f07ae13U),
			vec3(0x3e88bb04U, 0xbe92e391U, 0x3f0094d4U),
			vec3(0x3d857890U, 0xbf19e7a0U, 0x3e4d5e60U),
		};
		for (std::size_t index = 0; index < rotations.size(); ++index) {
			const Vec3 rotated = colby::core::detail::glam_quat_mul_vec3(
				colby::core::detail::glam_quat_inverse(rotations.at(index)), Vec3(0.31F, -0.17F, 0.53F));
			check_bits(rotated, std::bit_cast<std::uint32_t>(expected.at(index).x),
					   std::bit_cast<std::uint32_t>(expected.at(index).y),
					   std::bit_cast<std::uint32_t>(expected.at(index).z));
		}

		const TraceInfo first = TraceInfo::along(Vec3(0.0F), Vec3(0.0F, 0.0F, -3.0F), 10.0F);
		check_bits(first.end, 0x00000000U, 0x00000000U, 0xc1200000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(first.distance()), 0x41200000U);
		const TraceInfo second = TraceInfo::along(Vec3(1.0F, -2.0F, 3.0F), Vec3(0.3F, -0.4F, 0.5F), 2.75F);
		check_bits(second.end, 0x400aaba4U, 0xc0638f86U, 0x409e39b4U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(second.distance()), 0x40300001U);
		const TraceInfo zero = TraceInfo::along(Vec3(-1.0F, 2.0F, -3.0F), Vec3(0.0F), 8.0F);
		check_bits(zero.end, 0xbf800000U, 0x40000000U, 0xc0400000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(zero.distance()), 0x00000000U);
	}

	TEST_CASE("world_join_rest_rotation_shape_around_and_multiplication_are_bit_exact_with_rust") {
		const Quat first = quat(0x3e41e727U, 0xbe41e727U, 0x3f0144c4U, 0x3f520fbeU);
		const Quat second = quat(0xbf03ef29U, 0x3f03ef29U, 0xbe95443cU, 0x3f1e987fU);
		const Quat rest = colby::core::detail::glam_quat_mul(second, colby::core::detail::glam_quat_inverse(first));
		check_bits(rest, 0xbf3ec764U, 0x3eab9a95U, 0xbf0d5306U, 0x3e29ef90U);

		World world;
		const EntityId one = world.entities.spawn();
		const EntityId two = world.entities.spawn();
		REQUIRE(world.entities.transform_mut(one) != nullptr);
		REQUIRE(world.entities.transform_mut(two) != nullptr);
		world.entities.transform_mut(one)->rotation = first;
		world.entities.transform_mut(two)->rotation = second;
		const BodyId first_body = world.attach_body(one, BodyKind::Dynamic, Shape::UNIT);
		const BodyId second_body = world.attach_body(two, BodyKind::Dynamic, Shape::UNIT);
		const JointId joined = world.join(Joint::weld(first_body, second_body, {Vec3(0.0F), Vec3(0.0F)}));
		const Joint* joint = world.joints.get(joined);
		REQUIRE(joint != nullptr);
		check_bits(joint->rest, 0xbf3ec764U, 0x3eab9a95U, 0xbf0d5306U, 0x3e29ef90U);

		const auto [ordinary, ordinary_center] = Shape::around(Vec3(-1.0F, 0.0F, -2.0F), Vec3(3.0F, 4.0F, 2.0F));
		check_bits(ordinary.extents, 0x40000000U, 0x40000000U, 0x40000000U);
		check_bits(ordinary_center, 0x3f800000U, 0x40000000U, 0x00000000U);
		const auto [clamped, clamped_center] = Shape::around(Vec3(2.0F, -3.0F, 0.5F), Vec3(-1.0F, 4.0F, -2.5F));
		check_bits(clamped.extents, 0x00000000U, 0x40600000U, 0x00000000U);
		check_bits(clamped_center, 0x3f000000U, 0x3f000000U, 0xbf800000U);
	}

} // namespace colby::core::abi
