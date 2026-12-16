#include "core/abi/character.hpp"

#include "core/abi/world.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace colby::core::abi {

	namespace {

		[[nodiscard]] bool near(const Vec3& one, const Vec3& two, float epsilon) {
			return std::fabs(one.x - two.x) <= epsilon && std::fabs(one.y - two.y) <= epsilon &&
				   std::fabs(one.z - two.z) <= epsilon;
		}

		/// a move of a small box, one step long.
		[[nodiscard]] Motion moving(const Vec3& velocity) {
			return Motion::create(Vec3(0.0F), velocity, Vec3(0.25F), 1.0F / 60.0F);
		}

		/// a command, with four numbers that are four different numbers.
		[[nodiscard]] net::Command asked(std::uint32_t number, std::uint64_t step) {
			return net::Command{
				.step = step,
				.number = number,
				.buttons = 1U << (number % 5U),
				.yaw = 0.25F,
				.pitch = -0.75F,
			};
		}

		/// what one command's move looked like from inside the wish.
		using Seen = std::pair<float, std::optional<Vec3>>;

		/// where the wall in `walled` stands, along x.
		constexpr float WALL = 6.0F;

		/// a trace that reports a wall across x, so a move is really clipped.
		TraceResult wall(void* /*unused*/, const Bodies* /*unused*/, const TraceInfo* info) {
			const Vec3 from = info->start;
			const Vec3 to = info->end;
			const float face = WALL - info->extents.x;
			const TraceResult miss = TraceResult::miss(from, to);

			if (from.x >= face || to.x <= face) {
				return miss;
			}

			const float along = to.x - from.x;
			const float fraction = colby::core::detail::rust_clamp((face - from.x) / along, 0.0F, 1.0F);
			TraceResult hit = miss;
			hit.hit = true;
			hit.end = from + (to - from) * fraction;
			hit.fraction = fraction;
			hit.normal = -Vec3(1.0F, 0.0F, 0.0F);
			return hit;
		}

		/// a world with that wall in it.
		[[nodiscard]] World walled() {
			World world;
			world.install_physics(Physics::create(nullptr, wall, wall));
			return world;
		}

		/// where every replay in these tests begins.
		[[nodiscard]] Vec3 from() {
			return {4.0F, -2.0F, 7.0F};
		}

		/// a replay whose wish is a fixed velocity, and a note of what it saw.
		[[nodiscard]] std::pair<Moved, std::vector<Seen>> ran(std::span<const net::Command> commands,
															  std::uint64_t since, const Vec3& velocity) {
			const World world;
			const Motion start = Motion::create(from(), Vec3(0.0F), Vec3(0.25F), 1.0F / 60.0F);
			std::vector<Seen> seen;
			const Moved moved =
				replay(world, start, since, commands, [&](const net::Command&, const Moved* before, Motion& motion) {
					if (before == nullptr) {
						seen.emplace_back(motion.dt, std::optional<Vec3>());
					} else {
						seen.emplace_back(motion.dt, before->velocity);
					}
					motion.velocity = velocity;
				});
			return {moved, seen};
		}

	} // namespace

	TEST_CASE("a_run_of_commands_ends_where_the_same_moves_one_at_a_time_would") {
		const std::array commands{asked(4, 100), asked(5, 101), asked(6, 102)};
		const auto [moved, seen] = ran(commands, 99, Vec3(3.0F, 0.0F, -1.5F));

		CHECK_EQ(seen.size(), 3U);
		for (const Seen& entry : seen) {
			CHECK(std::fabs(entry.first - (1.0F / 60.0F)) < 1.0e-7F);
		}
		CHECK(near(moved.position, from() + Vec3(3.0F * 3.0F / 60.0F, 0.0F, -1.5F * 3.0F / 60.0F), 1.0e-5F));
	}

	TEST_CASE("the_result_of_one_command_is_where_the_next_starts_from") {
		const std::array commands{asked(1, 10), asked(2, 11)};
		const auto [moved, seen] = ran(commands, 9, Vec3(6.0F, 0.0F, 0.0F));
		(void)moved;

		REQUIRE_EQ(seen.size(), 2U);
		CHECK(!seen[0].second.has_value());
		REQUIRE(seen[1].second.has_value());
		CHECK(near(seen[1].second.value_or(Vec3(0.0F)), Vec3(6.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("a_command_a_way_past_the_one_before_it_lasts_that_much_longer") {
		const std::array commands{asked(1, 205)};
		const auto [moved, seen] = ran(commands, 201, Vec3(1.0F, 0.0F, 0.0F));

		REQUIRE_EQ(seen.size(), 1U);
		CHECK(std::fabs(seen[0].first - (4.0F / 60.0F)) < 1.0e-7F);
		CHECK(near(moved.position, from() + Vec3(4.0F / 60.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("each_command_of_a_run_is_measured_from_the_one_before_rather_than_the_start") {
		const std::array commands{asked(1, 502), asked(2, 505), asked(3, 506)};
		const auto [moved, seen] = ran(commands, 500, Vec3(1.0F, 0.0F, 0.0F));
		std::vector<float> spans;
		for (const Seen& entry : seen) {
			spans.push_back(entry.first * 60.0F);
		}
		constexpr std::array WANTED{2.0F, 3.0F, 1.0F};

		REQUIRE_EQ(spans.size(), WANTED.size());
		for (std::size_t index = 0; index < WANTED.size(); ++index) {
			CHECK(std::fabs(spans[index] - WANTED[index]) < 1.0e-5F);
		}
		CHECK(near(moved.position, from() + Vec3(6.0F / 60.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("a_step_that_goes_backwards_does_not_stretch_the_command_after_it") {
		const std::array commands{asked(1, 1000), asked(2, 0), asked(3, 1001)};
		const auto [moved, seen] = ran(commands, 999, Vec3(1.0F, 0.0F, 0.0F));
		std::vector<float> spans;
		for (const Seen& entry : seen) {
			spans.push_back(entry.first * 60.0F);
		}
		constexpr std::array WANTED{1.0F, 1.0F, 1.0F};

		REQUIRE_EQ(spans.size(), WANTED.size());
		for (std::size_t index = 0; index < WANTED.size(); ++index) {
			CHECK(std::fabs(spans[index] - WANTED[index]) < 1.0e-5F);
		}
		CHECK(near(moved.position, from() + Vec3(3.0F / 60.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("a_command_claiming_an_hour_is_cut_short_rather_than_believed") {
		CHECK_EQ(MAX_CATCH_UP, 12U);
		CHECK(std::fabs(DECAY - 0.1F) < std::numeric_limits<float>::epsilon());

		const std::array commands{asked(1, std::numeric_limits<std::uint64_t>::max())};
		const auto [moved, seen] = ran(commands, 0, Vec3(1.0F, 0.0F, 0.0F));

		REQUIRE_EQ(seen.size(), 1U);
		CHECK(std::fabs(seen[0].first - (static_cast<float>(MAX_CATCH_UP) / 60.0F)) < 1.0e-7F);
		CHECK(moved.position.x - from().x < 1.0F);

		const std::array big{asked(1, 100)};
		const auto [big_moved, big_seen] = ran(big, 0, Vec3(1.0F, 0.0F, 0.0F));
		(void)big_moved;

		REQUIRE_EQ(big_seen.size(), 1U);
		CHECK(std::fabs(big_seen[0].first - (static_cast<float>(MAX_CATCH_UP) / 60.0F)) < 1.0e-7F);

		for (const std::uint64_t gap :
			 {static_cast<std::uint64_t>(MAX_CATCH_UP) - 1U, static_cast<std::uint64_t>(MAX_CATCH_UP)}) {
			const std::array inside{asked(1, gap)};
			const auto [inside_moved, inside_seen] = ran(inside, 0, Vec3(1.0F, 0.0F, 0.0F));
			(void)inside_moved;
			const float wanted = static_cast<float>(static_cast<std::uint16_t>(gap)) / 60.0F;

			REQUIRE_EQ(inside_seen.size(), 1U);
			CHECK(std::fabs(inside_seen[0].first - wanted) < 1.0e-7F);
		}
	}

	TEST_CASE("the_limits_a_caller_set_are_the_limits_every_command_moves_under") {
		const World world;
		const BodyId mine = BodyId::NONE;
		const Motion start = Motion::create(from(), Vec3(0.0F), Vec3(0.25F), 1.0F / 60.0F)
								 .stepping(0.5F)
								 .standing(0.9F)
								 .layered(Layers::single(3))
								 .ignoring(mine);
		const std::array commands{asked(1, 40), asked(2, 41)};
		int seen = 0;

		const Moved moved = replay(world, start, 9, std::span<const net::Command>(commands),
								   [&](const net::Command&, const Moved*, Motion& motion) {
									   seen += 1;

									   CHECK(std::fabs(motion.step - 0.5F) < std::numeric_limits<float>::epsilon());
									   CHECK(std::fabs(motion.ground - 0.9F) < std::numeric_limits<float>::epsilon());
									   CHECK(motion.layers == Layers::single(3));
									   const std::span<const BodyId> ignored = motion.ignored();
									   REQUIRE_EQ(ignored.size(), 1U);
									   CHECK_EQ(ignored[0], mine);
									   CHECK(near(motion.extents, Vec3(0.25F), 1.0e-6F));
								   });
		(void)moved;

		CHECK_EQ(seen, 2);
	}

	TEST_CASE("a_command_that_did_not_move_the_clock_on_still_lasts_a_step") {
		const std::array commands{asked(1, 50), asked(2, 50), asked(3, 20)};
		const auto [moved, seen] = ran(commands, 50, Vec3(1.0F, 0.0F, 0.0F));
		(void)moved;

		REQUIRE_EQ(seen.size(), 3U);
		for (const Seen& entry : seen) {
			CHECK(std::fabs(entry.first - (1.0F / 60.0F)) < 1.0e-7F);
		}
	}

	TEST_CASE("a_command_is_handed_the_speed_the_last_one_came_to") {
		const World world = walled();
		const Motion start = Motion::create(Vec3(WALL - 1.0F, 0.0F, 0.0F), Vec3(0.0F), Vec3(0.25F), 1.0F / 60.0F);
		const std::array commands{asked(1, 10), asked(2, 11)};
		std::vector<Vec3> carried;
		const Vec3 asking(120.0F, 0.0F, 3.0F);

		const Moved moved = replay(world, start, 9, std::span<const net::Command>(commands),
								   [&](const net::Command&, const Moved* before, Motion& motion) {
									   carried.push_back(motion.velocity);
									   if (before == nullptr) {
										   motion.velocity = asking;
									   } else {
										   motion.velocity += Vec3(0.0F, 0.0F, 1.0F);
									   }
								   });

		REQUIRE_EQ(carried.size(), 2U);
		CHECK(near(carried[0], Vec3(0.0F), 1.0e-6F));
		CHECK(std::fabs(carried[1].x) < 1.0e-5F);
		CHECK(std::fabs(carried[1].z - 3.0F) < 1.0e-5F);
		CHECK(moved.position.x < WALL);
	}

	TEST_CASE("a_run_of_nothing_is_a_move_that_went_nowhere") {
		const World world;
		const Motion start = Motion::create(Vec3(4.0F, 5.0F, 6.0F), Vec3(1.0F, 0.0F, 0.0F), Vec3(0.25F), 1.0F / 60.0F);
		int called = 0;
		const Moved moved = replay(world, start, 7, std::span<const net::Command>{},
								   [&](const net::Command&, const Moved*, Motion&) { called += 1; });

		CHECK_EQ(called, 0);
		CHECK(moved.position == start.position);
		CHECK(moved.velocity == start.velocity);
		CHECK(!moved.grounded);
	}

	TEST_CASE("an_error_fades_rather_than_being_shown_all_at_once") {
		Drift drift = Drift::NONE;

		CHECK(!drift.showing());
		CHECK(drift.offset() == Vec3(0.0F));

		const Vec3 drawn(2.0F, -1.0F, 0.5F);
		const Vec3 predicted(1.0F, 1.0F, -3.5F);

		drift.correct(drawn, predicted);
		CHECK(drift.showing());
		CHECK(near(drift.offset(), Vec3(1.0F, -2.0F, 4.0F), 1.0e-6F));
		CHECK(near(predicted + drift.offset(), drawn, 1.0e-6F));

		drift.advance(DECAY / 4.0F);
		CHECK(near(drift.offset(), Vec3(0.75F, -1.5F, 3.0F), 1.0e-5F));

		drift.advance(DECAY);
		CHECK(!drift.showing());
		CHECK(drift.offset() == Vec3(0.0F));

		drift.advance(DECAY * 10.0F);
		CHECK(drift.offset() == Vec3(0.0F));
	}

	TEST_CASE("a_correction_on_top_of_one_still_fading_absorbs_what_was_left") {
		Drift drift = Drift::NONE;

		drift.correct(Vec3(10.0F, 0.0F, 0.0F), Vec3(0.0F));
		drift.advance(DECAY / 2.0F);

		const Vec3 showing = Vec3(0.0F) + drift.offset();
		CHECK(near(showing, Vec3(5.0F, 0.0F, 0.0F), 1.0e-5F));

		const Vec3 predicted(1.0F, 0.0F, 0.0F);
		drift.correct(showing, predicted);
		CHECK(near(predicted + drift.offset(), showing, 1.0e-5F));
		CHECK(near(drift.offset(), Vec3(4.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("a_drift_is_something_a_game_can_keep_in_its_own_arena") {
		Drift drift = Drift::NONE;

		drift.correct(Vec3(1.0F, 2.0F, 3.0F), Vec3(0.0F));

		std::array<std::byte, sizeof(Drift)> bytes{};
		std::memcpy(bytes.data(), &drift, bytes.size());
		Drift back;
		std::memcpy(&back, bytes.data(), bytes.size());

		CHECK_EQ(bytes.size(), std::size_t{16});
		CHECK(back == drift);
		CHECK(near(back.offset(), Vec3(1.0F, 2.0F, 3.0F), 1.0e-6F));

		std::array<std::byte, sizeof(Drift)> zero_bytes{};
		Drift zeroed;
		std::memcpy(&zeroed, zero_bytes.data(), zero_bytes.size());

		CHECK(zeroed == Drift::NONE);
		CHECK(!zeroed.showing());
	}

	TEST_CASE("a_world_with_no_solver_lets_a_box_go_where_it_asked") {
		const World world;
		const Motion motion = moving(Vec3(3.0F, 0.0F, 0.0F));
		const Moved moved = move_and_slide(world, motion);

		CHECK(near(moved.position, Vec3(0.05F, 0.0F, 0.0F), 1.0e-4F));
		CHECK(!moved.grounded);
		CHECK_EQ(moved.slides, 0U);
	}

	TEST_CASE("clipping_takes_out_what_points_into_a_surface_and_no_more") {
		const Vec3 along = detail::clip(Vec3(1.0F, 0.0F, -1.0F), Vec3(0.0F, 0.0F, 1.0F));

		CHECK(near(along, Vec3(1.0F, 0.0F, 0.0F), 1.0e-5F));
	}

	TEST_CASE("clipping_leaves_alone_what_is_already_leaving") {
		const Vec3 away(1.0F, 0.0F, 2.0F);

		CHECK(near(detail::clip(away, Vec3(0.0F, 0.0F, 1.0F)), away, 1.0e-5F));
	}

	TEST_CASE("a_move_that_asks_for_nothing_reports_where_it_already_was") {
		const World world;
		const Motion motion = moving(Vec3(0.0F));
		const Moved moved = move_and_slide(world, motion);

		CHECK(near(moved.position, Vec3(0.0F), 1.0e-6F));
		CHECK_EQ(moved.slides, 0U);
	}

	TEST_CASE("an_ignore_list_fills_up_rather_than_overflowing") {
		Motion motion = moving(Vec3(1.0F, 0.0F, 0.0F));

		for (std::size_t index = 0; index < MAX_IGNORED + 3U; ++index) {
			motion = motion.ignoring(BodyId::NONE);
		}

		CHECK_EQ(motion.ignored().size(), MAX_IGNORED);
	}

	TEST_CASE("the_limits_are_the_ones_asked_for") {
		const Motion motion = moving(Vec3(1.0F, 0.0F, 0.0F)).stepping(0.5F).standing(0.9F);

		CHECK(std::fabs(motion.step - 0.5F) < std::numeric_limits<float>::epsilon());
		CHECK(std::fabs(motion.ground - 0.9F) < std::numeric_limits<float>::epsilon());
	}

} // namespace colby::core::abi
