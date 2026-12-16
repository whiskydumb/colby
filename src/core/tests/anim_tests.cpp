#include "core/abi/anim.hpp"
#include "core/abi/net.hpp"
#include "core/abi/world.hpp"
#include "core/math.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace colby::core::abi {

	namespace {

		constexpr float PI = std::numbers::pi_v<float>;
		constexpr float TAU = 6.2831855F;
		constexpr float HALF_PI = 1.5707964F;
		constexpr float QUARTER_PI = 0.7853982F;
		constexpr float EIGHTH_PI = 0.3926991F;

		[[nodiscard]] bool near(const Vec3& one, const Vec3& two, float epsilon) {
			return std::fabs(one.x - two.x) <= epsilon && std::fabs(one.y - two.y) <= epsilon &&
				   std::fabs(one.z - two.z) <= epsilon;
		}

		[[nodiscard]] bool near(const Quat& one, const Quat& two, float epsilon) {
			return std::fabs(one.x - two.x) <= epsilon && std::fabs(one.y - two.y) <= epsilon &&
				   std::fabs(one.z - two.z) <= epsilon && std::fabs(one.w - two.w) <= epsilon;
		}

		[[nodiscard]] bool near(const Mat4& one, const Mat4& two, float epsilon) {
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					if (std::fabs(one[column][row] - two[column][row]) > epsilon) {
						return false;
					}
				}
			}
			return true;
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

		[[nodiscard]] Quat qmul(const Quat& one, const Quat& two) {
			return colby::core::detail::glam_quat_mul(one, two);
		}

		[[nodiscard]] Vec3 qvec(const Quat& rotation, const Vec3& vector) {
			return colby::core::detail::glam_quat_mul_vec3(rotation, vector);
		}

		[[nodiscard]] Vec3 flat(const Vec3& point) {
			return {point.x, 0.0F, point.z};
		}

		[[nodiscard]] Vec4 multiply_vec4(const Mat4& matrix, const Vec4& vector) {
			Vec4 held = matrix[0] * vector.x;
			held = held + matrix[1] * vector.y;
			held = held + matrix[2] * vector.z;
			held = held + matrix[3] * vector.w;
			return held;
		}

		[[nodiscard]] Mat4 multiply_mat4(const Mat4& left, const Mat4& right) {
			return {multiply_vec4(left, right[0]), multiply_vec4(left, right[1]), multiply_vec4(left, right[2]),
					multiply_vec4(left, right[3])};
		}

		[[nodiscard]] bool bones_eq(std::span<const std::uint16_t> actual,
									std::initializer_list<std::uint16_t> expected) {
			return actual.size() == expected.size() && std::equal(actual.begin(), actual.end(), expected.begin());
		}

		[[nodiscard]] Node leaf(ClipId clip, float time = 0.0F, float from = 0.0F, bool looping = false) {
			return ClipNode{.clip = clip, .time = time, .from = from, .looping = looping};
		}

		[[nodiscard]] Bone bone(std::string_view name, std::uint16_t parent, float along) {
			Bone held;
			held.name = std::string(name);
			held.parent = parent;
			held.rest = Transform::at(Vec3(along, 0.0F, 0.0F));
			return held;
		}

		[[nodiscard]] SkeletonData arm() {
			return SkeletonData{{bone("shoulder", NO_PARENT, 0.0F), bone("elbow", 0, 1.0F), bone("wrist", 1, 2.0F)}};
		}

		[[nodiscard]] SkeletonData taller_arm() {
			return SkeletonData{
				{
					bone("root", NO_PARENT, 0.0F),
					bone("spine", 0, 0.5F),
					bone("shoulder", 1, 0.0F),
					bone("elbow", 2, 1.0F),
					bone("wrist", 3, 2.0F),
				},
			};
		}

		[[nodiscard]] std::array<float, 4> quarter() {
			const float half = PI * 0.25F;
			return {0.0F, 0.0F, std::sin(half), std::cos(half)};
		}

		[[nodiscard]] ClipData take() {
			const auto turned = quarter();
			Track move;
			move.bone = "elbow";
			move.times = {0.0F, 1.0F, 2.0F};
			move.values = {0.0F, 0.0F, 0.0F, 0.0F, 4.0F, 0.0F, 0.0F, 8.0F, 0.0F};
			Track turn;
			turn.bone = "wrist";
			turn.channel = Channel::Rotation;
			turn.times = {0.0F, 2.0F};
			turn.values = {0.0F, 0.0F, 0.0F, 1.0F, turned[0], turned[1], turned[2], turned[3]};
			return ClipData{{move, turn}};
		}

		[[nodiscard]] std::vector<Transform> blank() {
			return std::vector<Transform>(3, Transform::IDENTITY);
		}

		[[nodiscard]] std::tuple<World, PoseId, ClipId> posed(const SkeletonData& skeleton, const ClipData& clip) {
			World world;
			const SkeletonId rig = world.skeletons.insert("rig", skeleton);
			const ClipId played = world.clips.insert("take", clip);
			const PoseId pose = world.poses.spawn(Pose::resting(rig, world.skeletons.bones(rig)));
			return {std::move(world), pose, played};
		}

		[[nodiscard]] ClipData held(float along) {
			Track track;
			track.bone = "elbow";
			track.times = {0.0F};
			track.values = {0.0F, along, 0.0F};
			return ClipData{{track}};
		}

		[[nodiscard]] ClipData twisted() {
			const auto turned = quarter();
			Track track;
			track.bone = "wrist";
			track.channel = Channel::Rotation;
			track.times = {0.0F};
			track.values = {turned.begin(), turned.end()};
			return ClipData{{track}};
		}

		[[nodiscard]] std::tuple<Clips, Skeletons, SkeletonId, ClipId, ClipId> stage(const ClipData& one,
																					 const ClipData& two) {
			Clips clips;
			Skeletons skeletons;
			const SkeletonId rig = skeletons.insert("rig", arm());
			const ClipId first = clips.insert("one", one);
			const ClipId second = clips.insert("two", two);
			clips.bind(first, rig, skeletons);
			clips.bind(second, rig, skeletons);
			return {std::move(clips), std::move(skeletons), rig, first, second};
		}

		[[nodiscard]] std::vector<Transform> worked(const Tree& tree, const Clips& clips, const Skeletons& skeletons,
													SkeletonId rig) {
			std::vector<Transform> scratch;
			std::vector<Transform> out;
			static_cast<void>(evaluate(tree, clips, rig, skeletons.bones(rig), scratch, out));
			return out;
		}

	} // namespace

	TEST_CASE("a_tree_of_one_clip_is_the_clip") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		Tree tree;
		tree.push(leaf(first));
		const std::vector<Transform> out = worked(tree, clips, skeletons, rig);
		REQUIRE_EQ(out.size(), 3U);
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
		CHECK(near(out[0].position, Vec3(0.0F), 1.0e-6F));
	}

	TEST_CASE("a_blend_is_the_first_at_nothing_the_second_at_one_and_between_them_between") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		for (const auto& [weight, want] : {std::pair{0.0F, 4.0F}, {0.25F, 5.0F}, {0.5F, 6.0F}, {1.0F, 8.0F}}) {
			Tree tree;
			const std::uint16_t one = tree.push(leaf(first));
			const std::uint16_t two = tree.push(leaf(second));
			tree.push(BlendNode{.first = one, .second = two, .weight = weight});
			const std::vector<Transform> out = worked(tree, clips, skeletons, rig);
			CHECK(near(out[1].position, Vec3(0.0F, want, 0.0F), 1.0e-6F));
		}
	}

	TEST_CASE("a_blend_of_a_clip_with_itself_is_the_clip_at_every_weight") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		tree.push(BlendNode{.first = one, .second = one, .weight = 0.5F});
		const std::vector<Transform> out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_bone_only_one_side_moves_blends_against_that_side_s_rest") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), twisted());
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(BlendNode{.first = one, .second = two, .weight = 0.5F});
		const std::vector<Transform> out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(0.5F, 2.0F, 0.0F), 1.0e-6F));
		CHECK(near(out[2].rotation, rotation_z(QUARTER_PI), 1.0e-6F));
	}

	TEST_CASE("a_mask_moves_the_branch_and_leaves_the_rest_of_the_skeleton_alone") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), twisted());
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(MaskNode{.first = one, .second = two, .branch = 1, .weight = 1.0F});
		const auto out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(1.0F, 0.0F, 0.0F), 1.0e-6F));
		CHECK(near(out[2].rotation, rotation_z(HALF_PI), 1.0e-6F));
		CHECK(near(out[0].position, Vec3(0.0F), 1.0e-6F));
	}

	TEST_CASE("a_mask_at_half_weight_takes_the_branch_half_the_way") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), twisted());
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(MaskNode{.first = one, .second = two, .branch = 2, .weight = 0.5F});
		const auto out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
		CHECK(near(out[2].rotation, rotation_z(QUARTER_PI), 1.0e-6F));
	}

	TEST_CASE("a_mask_over_a_bone_the_rig_has_not_leaves_every_bone_as_the_first_input") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), twisted());
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(MaskNode{.first = one, .second = two, .branch = 40, .weight = 1.0F});
		const auto out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
		CHECK(near(out[2].rotation, Quat(1.0F, 0.0F, 0.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_tree_whose_inputs_do_not_come_first_is_refused_rather_than_read") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		Tree backwards;
		backwards.nodes = {BlendNode{.first = 1, .second = 1, .weight = 0.5F}, leaf(first)};
		backwards.root = 0;
		CHECK_FALSE(backwards.is_ordered());
		std::vector<Transform> scratch;
		std::vector<Transform> out;
		CHECK_FALSE(evaluate(backwards, clips, rig, skeletons.bones(rig), scratch, out));
		REQUIRE_EQ(out.size(), 3U);
		CHECK(near(out[1].position, Vec3(1.0F, 0.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_node_that_reads_itself_is_refused_on_either_side") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		const Node clip = leaf(first);
		for (const auto& [one, two] : {std::pair<std::uint16_t, std::uint16_t>{1, 0}, {0, 1}}) {
			Tree looping;
			looping.nodes = {clip, BlendNode{.first = one, .second = two, .weight = 0.5F}};
			looping.root = 1;
			CHECK_FALSE(looping.is_ordered());
			std::vector<Transform> scratch;
			std::vector<Transform> out;
			CHECK_FALSE(evaluate(looping, clips, rig, skeletons.bones(rig), scratch, out));
		}
	}

	TEST_CASE("the_answer_is_the_node_the_root_names_rather_than_the_last_one") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(BlendNode{.first = one, .second = two, .weight = 1.0F});
		tree.root = one;
		const auto out = worked(tree, clips, skeletons, rig);
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("an_empty_tree_and_a_root_that_is_not_a_node_are_both_refused") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		CHECK_FALSE(Tree().is_ordered());
		Tree stray;
		stray.nodes = {leaf(first)};
		stray.root = 7;
		CHECK_FALSE(stray.is_ordered());
		std::vector<Transform> scratch;
		std::vector<Transform> out;
		CHECK_FALSE(evaluate(stray, clips, rig, skeletons.bones(rig), scratch, out));
	}

	TEST_CASE("more_nodes_than_a_tree_may_hold_are_refused") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		const Node clip = leaf(first);
		Tree tree;
		for (std::size_t index = 0; index <= MAX_NODES; ++index) {
			tree.push(clip);
		}
		CHECK(tree.is_ordered());
		std::vector<Transform> scratch;
		std::vector<Transform> out;
		CHECK_FALSE(evaluate(tree, clips, rig, skeletons.bones(rig), scratch, out));
	}

	TEST_CASE("pushing_a_node_makes_it_the_answer") {
		const Node clip = leaf(ClipId::NONE);
		Tree tree;
		CHECK_EQ(tree.push(clip), 0);
		CHECK_EQ(tree.root, 0);
		CHECK_EQ(tree.push(clip), 1);
		CHECK_EQ(tree.root, 1);
		CHECK_EQ(tree.len(), 2U);
		CHECK_FALSE(tree.is_empty());
	}

	TEST_CASE("a_scratch_is_reused_between_two_trees_of_different_sizes") {
		auto [clips, skeletons, rig, first, second] = stage(held(4.0F), held(8.0F));
		std::vector<Transform> scratch;
		std::vector<Transform> out;
		Tree big;
		const std::uint16_t one = big.push(leaf(first));
		const std::uint16_t two = big.push(leaf(second));
		big.push(BlendNode{.first = one, .second = two, .weight = 1.0F});
		CHECK(evaluate(big, clips, rig, skeletons.bones(rig), scratch, out));
		Tree small;
		small.push(leaf(first));
		CHECK(evaluate(small, clips, rig, skeletons.bones(rig), scratch, out));
		CHECK(near(out[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("animating_a_pose_binds_every_clip_the_tree_names_and_writes_the_answer") {
		World world;
		const SkeletonId rig = world.skeletons.insert("rig", arm());
		const ClipId first = world.clips.insert("one", held(4.0F));
		const ClipId second = world.clips.insert("two", held(8.0F));
		const PoseId pose = world.poses.spawn(Pose::resting(rig, world.skeletons.bones(rig)));
		Tree tree;
		const std::uint16_t one = tree.push(leaf(first));
		const std::uint16_t two = tree.push(leaf(second));
		tree.push(BlendNode{.first = one, .second = two, .weight = 0.5F});
		CHECK(world.animate(pose, tree));
		CHECK_EQ(world.clips.bindings(), 2U);
		const Pose* held_pose = world.poses.get(pose);
		REQUIRE(held_pose != nullptr);
		CHECK(near(held_pose->locals[1].position, Vec3(0.0F, 6.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("animating_a_stale_pose_handle_writes_nothing") {
		World world;
		const SkeletonId rig = world.skeletons.insert("rig", arm());
		const PoseId pose = world.poses.spawn(Pose::resting(rig, world.skeletons.bones(rig)));
		Tree tree;
		tree.push(leaf(ClipId::NONE));
		world.poses.despawn(pose);
		CHECK_FALSE(world.animate(pose, tree));
	}

	TEST_CASE("a_key_is_read_exactly_at_the_moment_it_sits_at") {
		const ClipData clip = take();
		auto into = blank();
		clip.sample(1.0F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("between_two_keys_a_position_travels_and_a_turn_goes_round") {
		const ClipData clip = take();
		auto into = blank();
		clip.sample(0.5F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[1].position, Vec3(0.0F, 2.0F, 0.0F), 1.0e-6F));
		CHECK(near(into[2].rotation, rotation_z(EIGHTH_PI), 1.0e-6F));
	}

	TEST_CASE("a_step_track_holds_its_earlier_key_until_the_later_one_is_reached") {
		ClipData clip = take();
		clip.tracks[0].interpolation = Interpolation::Step;
		auto into = blank();
		clip.sample(0.99F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[1].position, Vec3(0.0F), 1.0e-6F));
		clip.sample(1.0F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[1].position, Vec3(0.0F, 4.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("outside_its_keys_the_nearer_end_holds_rather_than_carrying_on") {
		const ClipData clip = take();
		auto early = blank();
		auto late = blank();
		clip.sample(-5.0F, false, std::array<std::uint16_t, 2>{1, 2}, early);
		clip.sample(50.0F, false, std::array<std::uint16_t, 2>{1, 2}, late);
		CHECK(near(early[1].position, Vec3(0.0F), 1.0e-6F));
		CHECK(near(late[1].position, Vec3(0.0F, 8.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_looping_clip_starts_again_and_one_that_does_not_holds_its_end") {
		const ClipData clip = take();
		CHECK(std::fabs(clip.moment(2.5F, true) - 0.5F) < 1.0e-6F);
		CHECK(std::fabs(clip.moment(2.5F, false) - 2.0F) < 1.0e-6F);
		CHECK(std::fabs(clip.moment(-0.5F, true) - 1.5F) < 1.0e-6F);
		CHECK(std::fabs(clip.moment(-0.5F, false) - 0.0F) < 1.0e-6F);
	}

	TEST_CASE("a_clip_of_no_length_is_read_at_its_only_moment") {
		Track track;
		track.bone = "elbow";
		track.times = {0.0F};
		track.values = {0.0F, 3.0F, 0.0F};
		const ClipData clip{{track}};
		auto into = blank();
		CHECK(std::fabs(clip.moment(9.0F, true) - 0.0F) < 1.0e-6F);
		clip.sample(9.0F, true, std::array<std::uint16_t, 1>{1}, into);
		CHECK(near(into[1].position, Vec3(0.0F, 3.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_bone_no_track_names_is_left_exactly_as_it_was_found") {
		const ClipData clip = take();
		auto into = blank();
		into[0].position = Vec3(7.0F);
		clip.sample(1.0F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[0].position, Vec3(7.0F), 1.0e-6F));
	}

	TEST_CASE("a_track_the_skeleton_has_no_bone_for_moves_nothing") {
		const ClipData clip = take();
		auto into = blank();
		clip.sample(1.0F, false, std::array<std::uint16_t, 2>{NO_BONE, 2}, into);
		CHECK(near(into[1].position, Vec3(0.0F), 1.0e-6F));
		CHECK_FALSE(near(into[2].rotation, Quat(1.0F, 0.0F, 0.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_channel_writes_its_own_part_of_a_transform_and_no_other") {
		const ClipData clip = take();
		auto into = blank();
		into[1].scale = Vec3(3.0F);
		into[2].position = Vec3(0.0F, 0.0F, 5.0F);
		clip.sample(2.0F, false, std::array<std::uint16_t, 2>{1, 2}, into);
		CHECK(near(into[1].scale, Vec3(3.0F), 1.0e-6F));
		CHECK(near(into[2].position, Vec3(0.0F, 0.0F, 5.0F), 1.0e-6F));
	}

	TEST_CASE("a_clip_whose_times_run_backwards_still_gives_somewhere_to_stand") {
		Track track;
		track.bone = "elbow";
		track.times = {2.0F, 1.0F};
		track.values = {0.0F, 3.0F, 0.0F, 0.0F, 9.0F, 0.0F};
		const ClipData clip{{track}};
		auto into = blank();
		for (const float moment : {0.0F, 1.5F, 3.0F}) {
			clip.sample(moment, false, std::array<std::uint16_t, 1>{1}, into);
			CHECK(std::isfinite(into[1].position.x));
			CHECK(std::isfinite(into[1].position.y));
			CHECK(std::isfinite(into[1].position.z));
		}
	}

	TEST_CASE("asking_again_for_a_binding_whose_rig_has_moved_works_it_out_again") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig = skeletons.insert("rig", arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		skeletons.insert("rig", taller_arm());
		clips.bind(clip, rig, skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {3, 4}));
		CHECK_EQ(clips.bindings(), 1U);
	}

	TEST_CASE("binding_finds_each_track_the_bone_of_that_name") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig = skeletons.insert("rig", arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {1, 2}));
	}

	TEST_CASE("a_clip_plays_on_a_rig_whose_bones_are_numbered_differently") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId short_rig = skeletons.insert("short", arm());
		const SkeletonId tall_rig = skeletons.insert("tall", taller_arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, short_rig, skeletons);
		clips.bind(clip, tall_rig, skeletons);
		CHECK(bones_eq(clips.bones(clip, short_rig), {1, 2}));
		CHECK(bones_eq(clips.bones(clip, tall_rig), {3, 4}));
		CHECK_EQ(clips.bindings(), 2U);
	}

	TEST_CASE("a_track_naming_a_bone_the_rig_has_not_binds_to_nothing") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig =
			skeletons.insert("rig", SkeletonData{{bone("shoulder", NO_PARENT, 0.0F), bone("elbow", 0, 1.0F)}});
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {1, NO_BONE}));
	}

	TEST_CASE("binding_a_pair_twice_binds_it_once") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig = skeletons.insert("rig", arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		clips.bind(clip, rig, skeletons);
		clips.bind(clip, rig, skeletons);
		CHECK_EQ(clips.bindings(), 1U);
	}

	TEST_CASE("a_pair_that_was_never_bound_moves_nothing_rather_than_the_wrong_bones") {
		const Clips clips;
		CHECK(clips.bones(ClipId(1), SkeletonId(1)).empty());
	}

	TEST_CASE("a_rig_reloaded_with_its_bones_renumbered_takes_its_bindings_with_it") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig = skeletons.insert("rig", arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {1, 2}));
		skeletons.insert("rig", taller_arm());
		clips.relink(skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {3, 4}));
	}

	TEST_CASE("a_clip_reloaded_with_another_track_takes_its_binding_with_it") {
		Clips clips;
		Skeletons skeletons;
		const SkeletonId rig = skeletons.insert("rig", arm());
		const ClipId clip = clips.insert("take", take());
		clips.bind(clip, rig, skeletons);
		ClipData wider = take();
		Track added;
		added.bone = "shoulder";
		added.channel = Channel::Scale;
		added.times = {0.0F};
		added.values = {2.0F, 2.0F, 2.0F};
		wider.tracks.push_back(added);
		clips.insert("take", wider);
		clips.relink(skeletons);
		CHECK(bones_eq(clips.bones(clip, rig), {1, 2, 0}));
	}

	TEST_CASE("playing_a_clip_writes_what_it_names_and_rests_everything_else") {
		auto [world, pose, clip] = posed(arm(), take());
		CHECK(world.play(pose, clip, 2.0F, false));
		const Pose* held_pose = world.poses.get(pose);
		REQUIRE(held_pose != nullptr);
		CHECK(near(held_pose->locals[0].position, Vec3(0.0F), 1.0e-6F));
		CHECK(near(held_pose->locals[1].position, Vec3(0.0F, 8.0F, 0.0F), 1.0e-6F));
		CHECK(near(held_pose->locals[2].rotation, rotation_z(HALF_PI), 1.0e-6F));
	}

	TEST_CASE("playing_puts_a_bone_the_clip_stopped_naming_back_at_its_rest") {
		auto [world, pose, clip] = posed(arm(), take());
		CHECK(world.play(pose, clip, 2.0F, false));
		world.clips.insert("take", ClipData{});
		world.clips.relink(world.skeletons);
		CHECK(world.play(pose, clip, 2.0F, false));
		const Pose* held_pose = world.poses.get(pose);
		REQUIRE(held_pose != nullptr);
		CHECK(near(held_pose->locals[1].position, Vec3(1.0F, 0.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("playing_into_a_handle_nobody_answers_to_writes_nothing") {
		auto [world, pose, clip] = posed(arm(), take());
		world.poses.despawn(pose);
		CHECK_FALSE(world.play(pose, clip, 1.0F, false));
	}

	TEST_CASE("playing_a_clip_that_is_not_there_rests_the_pose_rather_than_failing") {
		auto [world, pose, clip] = posed(arm(), take());
		CHECK(world.play(pose, ClipId::NONE, 1.0F, false));
		const Pose* held_pose = world.poses.get(pose);
		REQUIRE(held_pose != nullptr);
		REQUIRE_EQ(held_pose->locals.size(), 3U);
		CHECK(near(held_pose->locals[1].position, Vec3(1.0F, 0.0F, 0.0F), 1.0e-6F));
	}

	namespace {
		[[nodiscard]] Track track(Channel channel, std::initializer_list<float> times) {
			Track held;
			held.bone = "spine";
			held.channel = channel;
			held.times = times;
			held.values.assign(times.size() * channel_lanes(channel), 0.0F);
			return held;
		}
	} // namespace

	TEST_CASE("a_rotation_is_four_numbers_and_the_others_are_three") {
		CHECK_EQ(channel_lanes(Channel::Rotation), 4U);
		CHECK_EQ(channel_lanes(Channel::Position), 3U);
		CHECK_EQ(channel_lanes(Channel::Scale), 3U);
	}

	TEST_CASE("every_channel_and_rule_survives_the_trip_through_a_file") {
		for (const Channel channel : {Channel::Position, Channel::Rotation, Channel::Scale}) {
			CHECK(channel_from_code(channel_code(channel)) == channel);
		}
		for (const Interpolation rule : {Interpolation::Linear, Interpolation::Step}) {
			CHECK(interpolation_from_code(interpolation_code(rule)) == rule);
		}
		CHECK_FALSE(channel_from_code(3).has_value());
		CHECK_FALSE(interpolation_from_code(2).has_value());
	}

	TEST_CASE("times_that_do_not_ascend_are_refused_and_ones_that_do_are_not") {
		CHECK(track(Channel::Position, {0.0F, 0.5F, 1.0F}).is_ordered());
		CHECK_FALSE(track(Channel::Position, {0.0F, 1.0F, 0.5F}).is_ordered());
		CHECK_FALSE(track(Channel::Position, {0.0F, 0.5F, 0.5F}).is_ordered());
		CHECK_FALSE(track(Channel::Position, {0.0F, std::numeric_limits<float>::quiet_NaN()}).is_ordered());
		CHECK_FALSE(track(Channel::Position, {std::numeric_limits<float>::quiet_NaN()}).is_ordered());
		CHECK(track(Channel::Position, {}).is_ordered());
	}

	TEST_CASE("a_track_holds_as_many_numbers_as_its_keys_and_channel_say") {
		CHECK(track(Channel::Rotation, {0.0F, 1.0F}).is_whole());
		CHECK_FALSE(track(Channel::Position, {}).is_whole());
		Track short_track = track(Channel::Rotation, {0.0F, 1.0F});
		short_track.values.pop_back();
		CHECK_FALSE(short_track.is_whole());
		Track widened = track(Channel::Position, {0.0F, 1.0F});
		widened.channel = Channel::Rotation;
		CHECK_FALSE(widened.is_whole());
	}

	TEST_CASE("a_clip_is_as_long_as_its_latest_last_key") {
		const ClipData clip{
			{
				track(Channel::Position, {0.0F, 0.25F}),
				track(Channel::Rotation, {0.0F, 0.5F, 1.75F}),
				track(Channel::Scale, {0.0F, 1.0F}),
			},
		};
		CHECK(std::fabs(clip.duration() - 1.75F) < FLT_EPSILON);
		CHECK_EQ(clip.len(), 3U);
		CHECK_EQ(clip.keys(), 7U);
		CHECK(clip.is_ordered());
		CHECK(clip.is_whole());
	}

	TEST_CASE("a_clip_with_no_tracks_is_empty_and_lasts_no_time") {
		const ClipData clip;
		CHECK(clip.is_empty());
		CHECK(std::fabs(clip.duration() - 0.0F) < FLT_EPSILON);
	}

	namespace {
		[[nodiscard]] SkeletonData walker() {
			Bone root;
			root.name = "root";
			root.rest = Transform{
				.position = Vec3(0.25F, 0.9F, -0.5F),
				.rotation = qmul(rotation_y(0.5F), rotation_x(0.3F)),
				.scale = Vec3(1.0F),
			};
			return SkeletonData{{root, bone("foot", 0, 0.1F), bone("spine", 0, -0.2F)}};
		}

		[[nodiscard]] Transform rooted() {
			return walker().bones[0].rest;
		}

		[[nodiscard]] Track stride() {
			Track held;
			held.bone = "root";
			held.times = {0.0F, 0.25F, 0.5F, 0.75F, 1.0F};
			held.values = {
				0.0F,	0.9F,	 -0.5F, 0.1875F, 0.95F, -0.42F, 0.75F, 0.88F,
				-0.41F, 1.6875F, 0.93F, -0.45F,	 3.0F,	0.9F,	-0.4F,
			};
			return held;
		}

		[[nodiscard]] ClipData striding() {
			return ClipData{{stride()}};
		}

		[[nodiscard]] std::array<float, 4> quat_array(const Quat& quat) {
			return {quat.x, quat.y, quat.z, quat.w};
		}

		[[nodiscard]] Track turning(std::initializer_list<float> times, std::initializer_list<float> degrees) {
			const Quat rest = rooted().rotation;
			Track held;
			held.bone = "root";
			held.channel = Channel::Rotation;
			held.times = times;
			for (const float angle : degrees) {
				const auto xyzw = quat_array(qmul(rotation_y(angle * (PI / 180.0F)), rest));
				held.values.insert(held.values.end(), xyzw.begin(), xyzw.end());
			}
			return held;
		}

		[[nodiscard]] ClipData sliding(float far) {
			Track held;
			held.bone = "root";
			held.times = {0.0F, 1.0F};
			held.values = {0.0F, 0.9F, -0.5F, far, 0.9F, -0.5F};
			return ClipData{{held}};
		}

		[[nodiscard]] ClipData curving() {
			const Transform rest = rooted();
			std::vector<float> times;
			times.reserve(9);
			for (int key = 0; key < 9; ++key) {
				times.push_back(static_cast<float>(key) / 8.0F);
			}
			std::vector<float> places;
			std::vector<float> turns;
			for (const float time : times) {
				const float facing = std::fma(0.6F, time * time, std::fma(1.2F, time, 0.4F));
				const Quat rock = rotation_x(0.1F * std::sin(5.0F * time));
				places.insert(places.end(), {
												std::fma(1.5F, std::sin(facing), rest.position.x),
												std::fma(0.05F, std::sin(6.0F * time), rest.position.y),
												std::fma(1.5F, 1.0F - std::cos(facing), rest.position.z),
											});
				const auto xyzw = quat_array(qmul(qmul(rotation_y(facing), rock), rest.rotation));
				turns.insert(turns.end(), xyzw.begin(), xyzw.end());
			}
			Track move;
			move.bone = "root";
			move.times = times;
			move.values = std::move(places);
			Track turn;
			turn.bone = "root";
			turn.channel = Channel::Rotation;
			turn.times = std::move(times);
			turn.values = std::move(turns);
			return ClipData{{move, turn}};
		}

		[[nodiscard]] std::tuple<Clips, Skeletons, SkeletonId> walking(const std::vector<ClipData>& taken) {
			Clips clips;
			Skeletons skeletons;
			const SkeletonId rig = skeletons.insert("walker", walker());
			for (std::size_t index = 0; index < taken.size(); ++index) {
				const ClipId clip = clips.insert("clip" + std::to_string(index), taken[index]);
				clips.bind(clip, rig, skeletons);
			}
			return {std::move(clips), std::move(skeletons), rig};
		}

		[[nodiscard]] Tree carried_by_root(ClipId clip, float from, float time, bool looping) {
			Tree tree;
			tree.push(leaf(clip, time, from, looping));
			tree.motion = 0;
			return tree;
		}

		[[nodiscard]] Mat4 foot_at(const Tree& tree, const Clips& clips, SkeletonId rig, std::span<const Bone> bones) {
			std::vector<Transform> scratch;
			std::vector<Transform> out;
			REQUIRE(evaluate(tree, clips, rig, bones, scratch, out));
			return multiply_mat4(out[0].matrix(), out[1].matrix());
		}

		[[nodiscard]] Travel stepwise(const ClipData& clip, std::uint16_t rate, std::uint16_t steps) {
			Travel went = Travel::NONE;
			for (std::uint16_t step = 0; step < steps; ++step) {
				const float from = static_cast<float>(step) / static_cast<float>(rate);
				const float to = static_cast<float>(step + 1) / static_cast<float>(rate);
				went = went.then(clip.travel("root", rooted(), from, to, true));
			}
			return went;
		}
	} // namespace

	TEST_CASE("a_tree_names_no_bone_to_travel_unless_it_is_told_one") {
		CHECK_EQ(Tree().motion, NO_BONE);
	}

	TEST_CASE("a_clip_carries_its_character_as_far_as_its_root_crosses_the_ground") {
		const Travel went = striding().travel("root", rooted(), 0.25F, 0.75F, false);
		CHECK(near(went.moved, Vec3(1.5F, 0.0F, -0.03F), 1.0e-5F));
		CHECK(std::fabs(went.turned) < 1.0e-6F);
	}

	TEST_CASE("a_step_across_the_seam_is_the_end_of_one_lap_and_the_start_of_the_next") {
		const ClipData clip = striding();
		const Travel went = clip.travel("root", rooted(), 0.75F, 1.25F, true);
		CHECK(near(went.moved, Vec3(1.5F, 0.0F, 0.13F), 1.0e-5F));
		const Travel back = clip.travel("root", rooted(), 1.25F, 0.75F, true);
		CHECK(near(back.moved, Vec3(-1.5F, 0.0F, -0.13F), 1.0e-5F));
	}

	TEST_CASE("a_step_over_several_seams_counts_every_lap_it_crossed") {
		const Travel went = striding().travel("root", rooted(), 0.25F, 3.25F, true);
		CHECK(near(went.moved, Vec3(9.0F, 0.0F, 0.3F), 1.0e-4F));
	}

	TEST_CASE("a_clip_that_does_not_loop_stops_carrying_its_character_at_its_end") {
		const ClipData clip = striding();
		CHECK(near(clip.travel("root", rooted(), 0.75F, 1.5F, false).moved, Vec3(1.3125F, 0.0F, 0.05F), 1.0e-5F));
		CHECK(near(clip.travel("root", rooted(), 1.2F, 2.0F, false).moved, Vec3(0.0F), 1.0e-6F));
	}

	TEST_CASE("inside_one_lap_a_looping_clip_says_exactly_what_one_that_does_not_would") {
		const ClipData clip{{stride(), turning({0.0F, 0.5F, 1.0F}, {20.0F, 25.0F, 40.0F})}};
		const Travel looping = clip.travel("root", rooted(), 0.3F, 0.9F, true);
		const Travel once = clip.travel("root", rooted(), 0.3F, 0.9F, false);
		CHECK(looping.moved == once.moved);
		CHECK(looping.turned == once.turned);
	}

	TEST_CASE("the_steps_of_a_walk_add_up_to_the_walk_at_every_rate") {
		const Travel whole = striding().travel("root", rooted(), 0.0F, 2.5F, true);
		CHECK(near(whole.moved, Vec3(6.75F, 0.0F, 0.29F), 1.0e-4F));
		for (const std::uint16_t rate : {30, 60, 144}) {
			const Travel went = stepwise(striding(), rate, static_cast<std::uint16_t>(rate * 5 / 2));
			CHECK(near(went.moved, whole.moved, 1.0e-4F));
		}
	}

	TEST_CASE("a_turn_in_place_turns_the_character_about_its_root_and_not_its_middle") {
		const ClipData clip{{turning({0.0F, 0.5F, 1.0F}, {0.0F, 30.0F, 90.0F})}};
		const Travel went = clip.travel("root", rooted(), 0.0F, 1.0F, false);
		CHECK(std::fabs(went.turned - HALF_PI) < 1.0e-5F);
		CHECK(near(went.moved, Vec3(0.75F, 0.0F, -0.25F), 1.0e-5F));
		const Transform there = went.applied(Transform::IDENTITY);
		const Vec3 ground = qvec(there.rotation, flat(rooted().position)) + there.position;
		CHECK(near(ground, flat(rooted().position), 1.0e-5F));
	}

	TEST_CASE("a_clip_that_turns_a_whole_circle_turns_its_character_a_whole_circle") {
		const ClipData clip{{turning({0.0F, 0.25F, 0.5F, 0.75F, 1.0F}, {0.0F, 90.0F, 180.0F, 270.0F, 360.0F})}};
		const Travel once = clip.travel("root", rooted(), 0.0F, 1.0F, false);
		const Travel twice = clip.travel("root", rooted(), 0.0F, 2.0F, true);
		CHECK(std::fabs(once.turned - TAU) < 1.0e-4F);
		CHECK(std::fabs(std::fma(2.0F, -TAU, twice.turned)) < 1.0e-4F);
	}

	TEST_CASE("the_root_that_carries_the_character_is_pinned_over_its_rest_keeping_its_height_and_tilt") {
		const Quat tilt = rotation_z(0.2F);
		const Transform rest = rooted();
		Track turn;
		turn.bone = "root";
		turn.channel = Channel::Rotation;
		turn.times = {0.0F};
		const auto xyzw = quat_array(qmul(qmul(rotation_y(0.7F), tilt), rest.rotation));
		turn.values = {xyzw.begin(), xyzw.end()};
		auto [clips, skeletons, rig] = walking({ClipData{{stride(), turn}}});
		const Tree tree = carried_by_root(clips.find("clip0"), 0.0F, 0.5F, false);
		std::vector<Transform> scratch;
		std::vector<Transform> out;
		REQUIRE(evaluate(tree, clips, rig, skeletons.bones(rig), scratch, out));
		CHECK(near(out[0].position, Vec3(0.25F, 0.88F, -0.5F), 1.0e-6F));
		const Quat want = qmul(tilt, rest.rotation);
		for (const Vec3 axis : {Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F)}) {
			CHECK(near(qvec(out[0].rotation, axis), qvec(want, axis), 1.0e-5F));
		}
		CHECK(near(out[1].position, Vec3(0.1F, 0.0F, 0.0F), 1.0e-6F));
	}

	TEST_CASE("a_tree_with_no_bone_to_travel_pins_nothing_and_carries_nothing") {
		auto [clips, skeletons, rig] = walking({striding()});
		const auto bones = skeletons.bones(rig);
		for (const std::uint16_t motion : {NO_BONE, static_cast<std::uint16_t>(40)}) {
			Tree tree = carried_by_root(clips.find("clip0"), 0.0F, 0.5F, false);
			tree.motion = motion;
			std::vector<Transform> scratch;
			std::vector<Transform> out;
			CHECK(evaluate(tree, clips, rig, bones, scratch, out));
			CHECK(near(out[0].position, Vec3(0.75F, 0.88F, -0.41F), 1.0e-6F));
			CHECK(travel(tree, clips, bones) == Travel::NONE);
		}
	}

	TEST_CASE("a_bone_that_answers_to_a_name_an_earlier_bone_holds_carries_nothing") {
		SkeletonData skeleton = walker();
		Clips clips;
		const ClipId clip = clips.insert("stride", striding());
		Tree tree = carried_by_root(clip, 0.25F, 0.75F, false);
		skeleton.bones[2].name = "root";
		tree.motion = 2;
		CHECK(travel(tree, clips, skeleton.bones) == Travel::NONE);
		tree.motion = 0;
		CHECK(travel(tree, clips, skeleton.bones) != Travel::NONE);
		skeleton.bones[0].name.clear();
		CHECK(travel(tree, clips, skeleton.bones) == Travel::NONE);
		tree.motion = 2;
		CHECK(travel(tree, clips, skeleton.bones) != Travel::NONE);
	}

	TEST_CASE("a_blend_carries_its_character_between_its_two_clips_by_its_weight") {
		auto [clips, skeletons, rig] = walking({striding(), sliding(6.0F)});
		Tree tree;
		const std::uint16_t one = tree.push(leaf(clips.find("clip0"), 0.75F, 0.25F, false));
		const std::uint16_t two = tree.push(leaf(clips.find("clip1"), 0.75F, 0.25F, false));
		tree.push(BlendNode{.first = one, .second = two, .weight = 0.25F});
		tree.motion = 0;
		const Travel went = travel(tree, clips, skeletons.bones(rig));
		CHECK(std::fabs(went.moved.x - 1.875F) < 1.0e-5F);
	}

	TEST_CASE("a_mask_carries_its_character_by_its_layer_only_when_the_root_is_inside_its_branch") {
		auto [clips, skeletons, rig] = walking({striding(), sliding(6.0F)});
		for (const auto& [branch, want] : {std::pair<std::uint16_t, float>{0, 3.0F}, {2, 1.5F}}) {
			Tree tree;
			const std::uint16_t one = tree.push(leaf(clips.find("clip0"), 0.75F, 0.25F, false));
			const std::uint16_t two = tree.push(leaf(clips.find("clip1"), 0.75F, 0.25F, false));
			tree.push(MaskNode{.first = one, .second = two, .branch = branch, .weight = 1.0F});
			tree.motion = 0;
			const Travel went = travel(tree, clips, skeletons.bones(rig));
			CHECK(std::fabs(went.moved.x - want) < 1.0e-5F);
		}
	}

	TEST_CASE("of_two_tracks_turning_the_root_the_later_one_turns_the_character") {
		const ClipData clip{{turning({0.0F, 1.0F}, {0.0F, 30.0F}), turning({0.0F, 1.0F}, {0.0F, 60.0F})}};
		const Travel went = clip.travel("root", rooted(), 0.0F, 1.0F, false);
		CHECK(std::fabs(went.turned - (60.0F * (PI / 180.0F))) < 1.0e-5F);
	}

	TEST_CASE("a_tree_that_cannot_be_worked_out_carries_nothing_as_it_poses_nothing") {
		auto [clips, skeletons, rig] = walking({striding()});
		const auto bones = skeletons.bones(rig);
		const Node clip = leaf(clips.find("clip0"), 0.75F, 0.25F, false);
		Tree crowded;
		for (std::size_t index = 0; index <= MAX_NODES; ++index) {
			crowded.push(clip);
		}
		crowded.root = 0;
		crowded.motion = 0;
		CHECK(travel(crowded, clips, bones) == Travel::NONE);
		Tree backwards;
		backwards.nodes = {BlendNode{.first = 1, .second = 1, .weight = 0.5F}, clip};
		backwards.root = 1;
		backwards.motion = 0;
		CHECK(travel(backwards, clips, bones) == Travel::NONE);
	}

	TEST_CASE("a_clock_that_is_no_number_carries_nothing") {
		const ClipData clip = striding();
		CHECK(clip.travel("root", rooted(), std::numeric_limits<float>::quiet_NaN(), 0.5F, true) == Travel::NONE);
		CHECK(clip.travel("root", rooted(), 0.25F, std::numeric_limits<float>::infinity(), true) == Travel::NONE);
		ClipData nameless = striding();
		nameless.tracks[0].bone.clear();
		CHECK(nameless.travel("", rooted(), 0.25F, 0.75F, true) == Travel::NONE);
		CHECK(ClipData().travel("root", rooted(), 0.25F, 0.75F, true) == Travel::NONE);
	}

	TEST_CASE("a_clock_set_a_thousand_laps_on_counts_no_more_laps_than_the_bound") {
		const Travel went = striding().travel("root", rooted(), 0.25F, 1000.25F, true);
		const auto bound = static_cast<float>(MAX_LAPS);
		CHECK(near(went.moved, Vec3(3.0F * bound, 0.0F, 0.1F * bound), 1.0e-2F));
	}

	TEST_CASE("travels_follow_one_another_undo_and_carry_what_they_are_laid_inside") {
		const Travel one{.moved = Vec3(1.0F, 0.0F, 2.0F), .turned = 0.5F};
		const Travel two{.moved = Vec3(-0.5F, 0.0F, 0.25F), .turned = -1.25F};
		const Travel both = one.then(two);
		const Vec3 want = Vec3(1.0F, 0.0F, 2.0F) + qvec(rotation_y(0.5F), Vec3(-0.5F, 0.0F, 0.25F));
		CHECK(near(both.moved, want, 1.0e-6F));
		CHECK(std::fabs(both.turned + 0.75F) < 1.0e-6F);
		const Travel undone = both.then(both.inverse());
		CHECK(near(undone.moved, Vec3(0.0F), 1.0e-6F));
		CHECK(std::fabs(undone.turned) < 1.0e-6F);
		const Transform at{.position = Vec3(3.0F, 1.0F, -2.0F), .rotation = rotation_y(1.0F), .scale = Vec3(2.0F)};
		const Transform there = one.applied(at);
		CHECK(near(there.position, at.position + qvec(at.rotation, Vec3(2.0F, 0.0F, 4.0F)), 1.0e-5F));
		for (const Vec3 axis : {Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F)}) {
			CHECK(near(qvec(there.rotation, axis), qvec(rotation_y(1.5F), axis), 1.0e-5F));
		}
		CHECK(one.lerp(two, 0.0F) == one);
		CHECK(one.lerp(two, 1.0F) == two);
		const Travel near_end{.moved = Vec3(1.0F, 0.0F, 0.0F), .turned = 0.2F};
		const Travel far_end{.moved = Vec3(0.0F, 0.0F, 1.0F), .turned = -0.4F};
		CHECK(near_end.lerp(far_end, 1.0F) == far_end);
		CHECK(std::fabs(one.lerp(two, 0.5F).turned + 0.375F) < 1.0e-6F);
	}

	TEST_CASE("a_character_carried_by_its_root_moves_exactly_as_the_clip_does_in_place") {
		auto [clips, skeletons, rig] = walking({curving()});
		const auto bones = skeletons.bones(rig);
		const ClipId clip = clips.find("clip0");
		Transform standing = Transform::IDENTITY;
		std::optional<Mat4> first;
		for (std::uint16_t step = 0; step <= 60; ++step) {
			const float from = static_cast<float>(step == 0 ? 0 : step - 1) / 60.0F;
			const float time = static_cast<float>(step) / 60.0F;
			const Tree pinning = carried_by_root(clip, from, time, false);
			Tree in_place = pinning;
			in_place.motion = NO_BONE;
			standing = travel(pinning, clips, bones).applied(standing);
			const Mat4 gap =
				multiply_mat4(multiply_mat4(standing.matrix(), foot_at(pinning, clips, rig, bones)),
							  colby::core::detail::glam_mat4_inverse(foot_at(in_place, clips, rig, bones)));
			if (!first.has_value()) {
				first = gap;
			}
			CHECK(near(gap, *first, 1.0e-4F));
		}
		CHECK(colby::core::detail::glam_length(standing.position) > 1.0F);
	}

	TEST_CASE("a_world_says_how_far_a_tree_carries_a_pose_without_binding_anything") {
		World world;
		const SkeletonId rig = world.skeletons.insert("walker", walker());
		const ClipId clip = world.clips.insert("stride", striding());
		const PoseId pose = world.poses.spawn(Pose::resting(rig, world.skeletons.bones(rig)));
		const Tree tree = carried_by_root(clip, 0.25F, 0.75F, false);
		const Travel went = world.travel(pose, tree);
		CHECK(near(went.moved, Vec3(1.5F, 0.0F, -0.03F), 1.0e-5F));
		CHECK_EQ(world.clips.bindings(), 0U);
		CHECK(world.animate(pose, tree));
		const Pose* held_pose = world.poses.get(pose);
		REQUIRE(held_pose != nullptr);
		CHECK(near(held_pose->locals[0].position, Vec3(0.25F, 0.93F, -0.5F), 1.0e-6F));
		world.poses.despawn(pose);
		CHECK(world.travel(pose, tree) == Travel::NONE);
	}

	namespace {
		struct Motion {
			Vec3 position = Vec3(0.0F);
			Vec3 velocity = Vec3(0.0F);
			Vec3 extents = Vec3(0.0F);
			float dt = 0.0F;

			[[nodiscard]] static Motion create(const Vec3& position, const Vec3& velocity, const Vec3& extents,
											   float dt) {
				return Motion{.position = position, .velocity = velocity, .extents = extents, .dt = dt};
			}
		};

		struct Moved {
			Vec3 position = Vec3(0.0F);
			Vec3 velocity = Vec3(0.0F);

			[[nodiscard]] static Moved none(const Motion& motion) {
				return Moved{.position = motion.position, .velocity = motion.velocity};
			}
		};

		[[nodiscard]] Moved move_and_slide(const Motion& motion) {
			// the replay test's world uses the physics stub, where every sweep is
			// a miss. in that case slide's exact arithmetic is the one move below.
			return Moved{.position = motion.position + motion.velocity * motion.dt, .velocity = motion.velocity};
		}

		template <class Wish>
		[[nodiscard]] Moved replay([[maybe_unused]] const World& world, const Motion& start, std::uint64_t since,
								   const std::vector<net::Command>& commands, Wish wish) {
			Motion motion = start;
			std::optional<Moved> before;
			std::uint64_t previous = since;
			for (const net::Command& command : commands) {
				const std::uint64_t difference = command.step > previous ? command.step - previous : 0;
				std::uint16_t span = 12U;
				if (difference < 1U) {
					span = 1U;
				} else if (difference <= 12U) {
					span = static_cast<std::uint16_t>(difference);
				}
				motion.dt = start.dt * static_cast<float>(span);
				if (before.has_value()) {
					motion.velocity = before->velocity;
				}
				wish(command, before.has_value() ? &*before : nullptr, motion);
				const Moved moved = move_and_slide(motion);
				motion.position = moved.position;
				before = moved;
				previous = std::max(previous, command.step);
			}
			return before.value_or(Moved::none(start));
		}
	} // namespace

	TEST_CASE("a_prediction_replaying_its_commands_twice_is_carried_the_same_way_twice") {
		World world;
		const SkeletonId rig = world.skeletons.insert("walker", walker());
		const ClipId clip = world.clips.insert("curve", curving());
		const PoseId pose = world.poses.spawn(Pose::resting(rig, world.skeletons.bones(rig)));
		std::vector<net::Command> commands;
		commands.reserve(48);
		for (std::uint32_t number = 0; number < 48U; ++number) {
			commands.push_back(net::Command{
				.step = 100U + (static_cast<std::uint64_t>(number) * 2U),
				.number = number,
				.buttons = 0U,
				.yaw = 0.0F,
				.pitch = 0.0F,
			});
		}
		const Motion start = Motion::create(Vec3(4.0F, 0.0F, -3.0F), Vec3(0.0F), Vec3(0.3F), 1.0F / 60.0F);
		const Quat facing = rotation_y(0.4F);
		const auto run = [&] {
			float clock = 0.1F;
			Quat toward = facing;
			const Moved moved =
				replay(world, start, 98U, commands, [&](const net::Command&, const Moved*, Motion& motion) {
					const Travel went = world.travel(pose, carried_by_root(clip, clock, clock + motion.dt, true));
					const Transform there =
						went.applied(Transform{.position = Vec3(0.0F), .rotation = toward, .scale = Vec3(1.0F)});
					motion.velocity = there.position / motion.dt;
					toward = there.rotation;
					clock += motion.dt;
				});
			return std::tuple{moved.position, toward, clock};
		};
		const auto once = run();
		const auto twice = run();
		CHECK(std::get<0>(once) == std::get<0>(twice));
		CHECK(std::get<1>(once) == std::get<1>(twice));
		CHECK(std::get<2>(once) > 1.0F);
		const Travel whole = world.travel(pose, carried_by_root(clip, 0.1F, std::get<2>(once), true));
		const Transform there =
			whole.applied(Transform{.position = start.position, .rotation = facing, .scale = Vec3(1.0F)});
		CHECK(near(std::get<0>(once), there.position, 1.0e-3F));
	}

} // namespace colby::core::abi
