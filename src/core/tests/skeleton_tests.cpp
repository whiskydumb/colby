#include "core/abi/skeleton.hpp"
#include "core/math.hpp"

#include <doctest/doctest.h>

#include <bit>

namespace colby::core::abi {

	namespace {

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

		[[nodiscard]] SkeletonData arm() {
			SkeletonData data;
			data.bones.push_back(Bone{.name = "shoulder"});
			data.bones.push_back(Bone{.name = "elbow", .parent = 0, .rest = Transform::at(Vec3(1.0F, 0.0F, 0.0F))});
			data.bones.push_back(Bone{.name = "wrist", .parent = 1, .rest = Transform::at(Vec3(1.0F, 0.0F, 0.0F))});
			return data;
		}

	} // namespace

	TEST_CASE("a bone is found by the name the file gave it") {
		const SkeletonData data = arm();
		CHECK_EQ(data.find("elbow"), std::optional<std::uint16_t>(1));
		CHECK_EQ(data.find("hand"), std::nullopt);
		CHECK_EQ(data.find(""), std::nullopt);
	}

	TEST_CASE("a parent before its child is what ordered means") {
		SkeletonData data = arm();
		CHECK(data.is_ordered());
		std::swap(data.bones[0], data.bones[1]);
		CHECK_FALSE(data.is_ordered());
		data = arm();
		data.bones[1].parent = 1;
		CHECK_FALSE(data.is_ordered());
		data.bones[1].parent = 20;
		CHECK_FALSE(data.is_ordered());
		data.bones.clear();
		data.bones.push_back(Bone{.name = "first"});
		data.bones.push_back(Bone{.name = "second"});
		CHECK(data.is_ordered());
	}

	TEST_CASE("the skeleton registry keeps handles across a reload") {
		Skeletons skeletons;
		CHECK_EQ(skeletons.find("rig"), SkeletonId::NONE);
		CHECK(skeletons.bones(SkeletonId::NONE).empty());
		CHECK(skeletons.bones(SkeletonId(42)).empty());

		const SkeletonId id = skeletons.insert("rig", arm());
		CHECK_NE(id, SkeletonId::NONE);
		CHECK_EQ(skeletons.find("rig"), id);
		REQUIRE_EQ(skeletons.bones(id).size(), 3U);

		SkeletonData shorter;
		shorter.bones.push_back(Bone{.name = "root"});
		CHECK_EQ(skeletons.insert("rig", shorter), id);
		CHECK_EQ(skeletons.bones(id).size(), 1U);
	}

	TEST_CASE("the bind pose is the one where nothing moves") {
		SkeletonData data = arm();
		std::vector<Mat4> model;
		rests(data.bones, model);
		REQUIRE_EQ(model.size(), data.bones.size());
		for (std::size_t index = 0; index < data.bones.size(); ++index) {
			data.bones[index].inverse_bind = colby::core::detail::glam_mat4_inverse(model[index]);
		}

		for (std::size_t index = 0; index < model.size(); ++index) {
			const Mat4 skinned = multiply_mat4(model[index], data.bones[index].inverse_bind);
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					const float expected = column == row ? 1.0F : 0.0F;
					CHECK_EQ(std::bit_cast<std::uint32_t>(skinned[column][row]),
							 std::bit_cast<std::uint32_t>(expected));
				}
			}
		}
	}

	TEST_CASE("rests composes down the chain and clears what it is given") {
		const SkeletonData data = arm();
		std::vector<Mat4> model(7, Mat4(3.0F));
		rests(data.bones, model);
		REQUIRE_EQ(model.size(), 3U);
		CHECK_EQ(model[0][3][0], doctest::Approx(0.0F));
		CHECK_EQ(model[1][3][0], doctest::Approx(1.0F));
		CHECK_EQ(model[2][3][0], doctest::Approx(2.0F));

		const SkeletonData empty;
		rests(empty.bones, model);
		CHECK(model.empty());
	}

} // namespace colby::core::abi
