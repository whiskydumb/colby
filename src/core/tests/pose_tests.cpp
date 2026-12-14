#include "core/abi/pose.hpp"
#include "core/abi/world.hpp"
#include "core/math.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <limits>

namespace colby::core::abi {

	namespace {

		[[nodiscard]] float bits_to_float(std::uint32_t bits) {
			return std::bit_cast<float>(bits);
		}

		[[nodiscard]] Quat rotation_z_07() {
			return {bits_to_float(0x3f707abbU), 0.0F, 0.0F, bits_to_float(0x3eaf904dU)};
		}

		[[nodiscard]] Quat rotation_y_n035() {
			return {bits_to_float(0x3f7c170aU), 0.0F, bits_to_float(0xbe324967U), 0.0F};
		}

		[[nodiscard]] Quat rotation_x_11() {
			return {bits_to_float(0x3f5a3f0cU), bits_to_float(0x3f05ced5U), 0.0F, 0.0F};
		}

		[[nodiscard]] SkeletonData arm() {
			SkeletonData data;
			data.bones.push_back(Bone{.name = "shoulder"});
			data.bones.push_back(Bone{.name = "elbow", .parent = 0, .rest = Transform::at(Vec3(1.0F, 0.0F, 0.0F))});
			data.bones.push_back(Bone{.name = "wrist", .parent = 1, .rest = Transform::at(Vec3(1.0F, 0.0F, 0.0F))});

			std::vector<Mat4> model;
			rests(data.bones, model);
			for (std::size_t index = 0; index < data.bones.size(); ++index) {
				data.bones[index].inverse_bind = colby::core::detail::glam_mat4_inverse(model[index]);
			}
			return data;
		}

		[[nodiscard]] std::array<std::uint32_t, 16> matrix_bits(const Mat4& matrix) {
			std::array<std::uint32_t, 16> out{};
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					out[(static_cast<std::size_t>(column) * 4U) + static_cast<std::size_t>(row)] =
						std::bit_cast<std::uint32_t>(matrix[column][row]);
				}
			}
			return out;
		}

		void check_bits(const Mat4& matrix, std::initializer_list<std::uint32_t> expected) {
			const std::array<std::uint32_t, 16> actual = matrix_bits(matrix);
			std::size_t index = 0;
			for (const std::uint32_t bits : expected) {
				REQUIRE(index < actual.size());
				CHECK_EQ(actual[index], bits);
				++index;
			}
			CHECK_EQ(index, actual.size());
		}

		[[nodiscard]] Pose bent_pose(const SkeletonData& data, Poses& poses, PoseId& id) {
			id = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
			poses.advance();
			Pose* pose = poses.get_mut(id);
			REQUIRE(pose != nullptr);
			pose->set(0, Transform{
							 .position = Vec3(0.125F, -0.5F, 0.25F),
							 .rotation = rotation_z_07(),
							 .scale = Vec3(1.25F, 0.75F, 1.5F),
						 });
			pose->set(1, Transform{
							 .position = Vec3(1.25F, 0.125F, -0.5F),
							 .rotation = rotation_y_n035(),
							 .scale = Vec3(0.875F, 1.125F, 0.625F),
						 });
			pose->set(2, Transform{
							 .position = Vec3(0.75F, 0.5F, 0.25F),
							 .rotation = rotation_x_11(),
							 .scale = Vec3(1.5F, 1.0F, 0.75F),
						 });
			return *pose;
		}

	} // namespace

	TEST_CASE("pose table slots are generational bounded and reusable") {
		const SkeletonData data = arm();
		Poses poses;
		CHECK(poses.is_empty());
		const PoseId first = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		CHECK(first.is_some());
		CHECK_EQ(first.slot(), 0U);
		CHECK_EQ(first.generation(), 1U);
		CHECK(poses.alive(first));
		CHECK_EQ(poses.size(), 1U);
		CHECK_EQ(poses.slots(), 1U);

		CHECK(poses.despawn(first));
		CHECK_FALSE(poses.alive(first));
		CHECK_EQ(poses.get(first), nullptr);
		const PoseId second = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		CHECK_EQ(second.slot(), 0U);
		CHECK_EQ(second.generation(), 2U);
		CHECK_FALSE(poses.despawn(first));
		CHECK(poses.despawn(second));
	}

	TEST_CASE("the pose table runs out of slots rather than memory") {
		Poses poses;
		std::size_t handed = 0;
		while (poses.spawn(Pose{}).is_some()) {
			++handed;
		}
		CHECK_EQ(handed, MAX_POSES);
		CHECK_EQ(poses.size(), MAX_POSES);
	}

	TEST_CASE("model matrices append rather than clearing and a stale handle writes none") {
		const SkeletonData data = arm();
		Poses poses;
		const PoseId id = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		std::vector<Mat4> out(2, Mat4(7.0F));
		CHECK_EQ(poses.model(id, data.bones, 1.0F, out), 3U);
		CHECK_EQ(out.size(), 5U);
		CHECK_EQ(out[0], Mat4(7.0F));
		CHECK_EQ(poses.model(PoseId::NONE, data.bones, 1.0F, out), 0U);
		CHECK_EQ(out.size(), 5U);
		poses.despawn(id);
		CHECK_EQ(poses.model(id, data.bones, 1.0F, out), 0U);
	}

	TEST_CASE("a resting pose is an exact identity skinning matrix for every bone") {
		const SkeletonData data = arm();
		Poses poses;
		const PoseId id = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		std::vector<Mat4> out;
		CHECK_EQ(poses.skinning(id, data.bones, 1.0F, out), 3U);
		REQUIRE_EQ(out.size(), 3U);
		for (const Mat4& matrix : out) {
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					const float expected = column == row ? 1.0F : 0.0F;
					CHECK_EQ(std::bit_cast<std::uint32_t>(matrix[column][row]), std::bit_cast<std::uint32_t>(expected));
				}
			}
		}
	}

	TEST_CASE("model and skinning matrices are bit exact with the rust core") {
		const SkeletonData data = arm();
		Poses poses;
		PoseId id;
		(void)bent_pose(data, poses, id);

		std::vector<Mat4> model;
		CHECK_EQ(poses.model(id, data.bones, 0.375F, model), 3U);
		REQUIRE_EQ(model.size(), 3U);
		check_bits(model[0], {
								 0x3f873446U,
								 0x3e91514fU,
								 0x00000000U,
								 0x00000000U,
								 0xbe70cfe2U,
								 0x3f600d7cU,
								 0x00000000U,
								 0x00000000U,
								 0x00000000U,
								 0x00000000U,
								 0x3f980000U,
								 0x00000000U,
								 0x3d400000U,
								 0xbe400000U,
								 0x3dc00000U,
								 0x3f800000U,
							 });
		check_bits(model[1], {
								 0x3f7f8429U,
								 0x3e895087U,
								 0x3e17aeb0U,
								 0x00000000U,
								 0xbe7c19a1U,
								 0x3f6a8e1eU,
								 0x00000000U,
								 0x00000000U,
								 0xbdf34d26U,
								 0xbd02c013U,
								 0x3f818062U,
								 0x00000000U,
								 0x3f9877f5U,
								 0x3e27e464U,
								 0xbe040000U,
								 0x3f800000U,
							 });
		check_bits(model[2], {
								 0x3f97b678U,
								 0x3ea30fa0U,
								 0x3e341f71U,
								 0x00000000U,
								 0xbe8bdcb2U,
								 0x3f539ad9U,
								 0x3ecfab47U,
								 0x00000000U,
								 0xbc168138U,
								 0xbeb80131U,
								 0x3f57088bU,
								 0x00000000U,
								 0x40027525U,
								 0x3f13681cU,
								 0x3dcd2d34U,
								 0x3f800000U,
							 });

		std::vector<Mat4> skinning;
		CHECK_EQ(poses.skinning(id, data.bones, 0.375F, skinning), 3U);
		REQUIRE_EQ(skinning.size(), 3U);
		check_bits(skinning[0], {
									0x3f873446U,
									0x3e91514fU,
									0x00000000U,
									0x00000000U,
									0xbe70cfe2U,
									0x3f600d7cU,
									0x00000000U,
									0x00000000U,
									0x00000000U,
									0x00000000U,
									0x3f980000U,
									0x00000000U,
									0x3d400000U,
									0xbe400000U,
									0x3dc00000U,
									0x3f800000U,
								});
		check_bits(skinning[1], {
									0x3f7f8429U,
									0x3e895087U,
									0x3e17aeb0U,
									0x00000000U,
									0xbe7c19a1U,
									0x3f6a8e1eU,
									0x00000000U,
									0x00000000U,
									0xbdf34d26U,
									0xbd02c013U,
									0x3f818062U,
									0x00000000U,
									0x3e45af04U,
									0xbdd57954U,
									0xbe8dd758U,
									0x3f800000U,
								});
		check_bits(skinning[2], {
									0x3f97b678U,
									0x3ea30fa0U,
									0x3e341f71U,
									0x00000000U,
									0xbe8bdcb2U,
									0x3f539ad9U,
									0x3ecfab47U,
									0x00000000U,
									0xbc168138U,
									0xbeb80131U,
									0x3f57088bU,
									0x00000000U,
									0xbeaa0a98U,
									0xbd7a7840U,
									0xbe80d424U,
									0x3f800000U,
								});
	}

	TEST_CASE("the picture is drawn between the two steps it sits in") {
		const SkeletonData data = arm();
		Poses poses;
		const PoseId id = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		poses.advance();
		poses.get_mut(id)->set(1, Transform::at(Vec3(2.0F, 0.0F, 0.0F)));
		std::vector<Mat4> out;
		poses.model(id, data.bones, 0.5F, out);
		CHECK_EQ(out[1][3][0], doctest::Approx(1.5F));
		poses.model(id, data.bones, 0.0F, out);
		CHECK_EQ(out[4][3][0], doctest::Approx(1.0F));
		poses.model(id, data.bones, 2.0F, out);
		CHECK_EQ(out[7][3][0], doctest::Approx(2.0F));
	}

	TEST_CASE("snapping a pose holds until the end of the step") {
		const SkeletonData data = arm();
		Poses poses;
		const PoseId id = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		poses.advance();
		poses.get_mut(id)->set(1, Transform::at(Vec3(2.0F, 0.0F, 0.0F)));
		CHECK(poses.snap(id));
		std::vector<Mat4> out;
		poses.model(id, data.bones, 0.5F, out);
		CHECK_EQ(out[1][3][0], doctest::Approx(1.5F));
		poses.settle();
		out.clear();
		poses.model(id, data.bones, 0.5F, out);
		CHECK_EQ(out[1][3][0], doctest::Approx(2.0F));
		CHECK_FALSE(poses.snap(PoseId::at(99, 1)));
	}

	TEST_CASE("two poses appended to one buffer do not read each others bones") {
		const SkeletonData data = arm();
		Poses poses;
		const PoseId first = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		const PoseId second = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		poses.advance();
		poses.get_mut(second)->set(0, Transform::at(Vec3(4.0F, 0.0F, 0.0F)));
		std::vector<Mat4> out;
		CHECK_EQ(poses.model(first, data.bones, 1.0F, out), 3U);
		CHECK_EQ(poses.model(second, data.bones, 1.0F, out), 3U);
		CHECK_EQ(out[0][3][0], doctest::Approx(0.0F));
		CHECK_EQ(out[3][3][0], doctest::Approx(4.0F));
	}

	TEST_CASE("a pose with fewer bones than its skeleton falls back to the rest") {
		const SkeletonData data = arm();
		Poses poses;
		Pose pose = Pose::resting(SkeletonId(1), data.bones);
		pose.locals.resize(1);
		pose.previous.resize(1);
		const PoseId id = poses.spawn(pose);
		std::vector<Mat4> out;
		CHECK_EQ(poses.model(id, data.bones, 1.0F, out), 3U);
		CHECK_EQ(out[1][3][0], doctest::Approx(1.0F));
		CHECK_EQ(out[2][3][0], doctest::Approx(2.0F));
	}

	TEST_CASE("restore puts slots and generations back and hands free slots highest first") {
		const SkeletonData data = arm();
		Poses poses;
		const std::array<std::uint32_t, 5> generations{4, 0, 7, 0, 2};
		const std::array entries{
			PoseRestoreEntry{.slot = 2, .pose = Pose::resting(SkeletonId(1), data.bones)},
			PoseRestoreEntry{.slot = 4, .pose = Pose::resting(SkeletonId(1), data.bones)},
		};
		const std::vector<PoseId> restored = poses.restore(generations, entries);
		REQUIRE_EQ(restored.size(), 2U);
		CHECK_EQ(restored[0], PoseId::at(2, 7));
		CHECK_EQ(restored[1], PoseId::at(4, 2));
		CHECK_EQ(poses.slots(), 5U);
		const PoseId third = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		CHECK_EQ(third, PoseId::at(3, 1));
		const PoseId fourth = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		CHECK_EQ(fourth, PoseId::at(1, 1));
		const PoseId fifth = poses.spawn(Pose::resting(SkeletonId(1), data.bones));
		CHECK_EQ(fifth, PoseId::at(0, 5));
	}

	TEST_CASE("resting a pose moves locals but not their past") {
		const SkeletonData data = arm();
		Pose pose = Pose::resting(SkeletonId(1), data.bones);
		pose.locals[1].position.x = 4.0F;
		pose.rest(data.bones);
		CHECK_EQ(pose.locals[1].position.x, doctest::Approx(1.0F));
		CHECK_FALSE(pose.set(90, Transform::IDENTITY));
		CHECK(pose.set(1, Transform::at(Vec3(2.0F, 0.0F, 0.0F))));
		CHECK_EQ(pose.locals[1].position.x, doctest::Approx(2.0F));
	}

	TEST_CASE("world advance and settle carry pose interpolation") {
		World world;
		const SkeletonId skeleton = world.skeletons.insert("rig", arm());
		const SkeletonData* data = &world.skeletons.get(skeleton)->value();
		const PoseId pose = world.poses.spawn(Pose::resting(skeleton, data->bones));
		world.advance();
		world.poses.get_mut(pose)->set(1, Transform::at(Vec3(2.0F, 0.0F, 0.0F)));
		world.settle();
		world.set_interpolation(0.5F);
		std::vector<Mat4> out;
		CHECK_EQ(world.render_skinning(pose, world.skeletons, out), 3U);
		CHECK_EQ(out[1][3][0], doctest::Approx(0.5F));
	}

} // namespace colby::core::abi
