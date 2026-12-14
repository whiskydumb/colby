#include "core/abi/skeleton.hpp"

namespace colby::core::abi {

	namespace {

		/// glam's column-major matrix-vector multiplication, with its exact accumulation order.
		[[nodiscard]] Vec4 multiply_vec4(const Mat4& matrix, const Vec4& vector) {
			Vec4 held = matrix[0] * vector.x;
			held = held + matrix[1] * vector.y;
			held = held + matrix[2] * vector.z;
			held = held + matrix[3] * vector.w;
			return held;
		}

		/// glam's matrix multiplication: every column of the right side through the left.
		[[nodiscard]] Mat4 multiply_mat4(const Mat4& left, const Mat4& right) {
			return {multiply_vec4(left, right[0]), multiply_vec4(left, right[1]), multiply_vec4(left, right[2]),
					multiply_vec4(left, right[3])};
		}

	} // namespace

	std::optional<std::uint16_t> SkeletonData::find(std::string_view name) const {
		if (name.empty()) {
			return std::nullopt;
		}

		for (std::size_t index = 0; index < bones.size(); ++index) {
			if (bones[index].name == name) {
				if (index > UINT16_MAX) {
					return std::nullopt;
				}
				return static_cast<std::uint16_t>(index);
			}
		}
		return std::nullopt;
	}

	bool SkeletonData::is_ordered() const {
		for (std::size_t index = 0; index < bones.size(); ++index) {
			const std::uint16_t parent = bones[index].parent;
			if (parent != NO_PARENT && static_cast<std::size_t>(parent) >= index) {
				return false;
			}
		}
		return true;
	}

	void rests(std::span<const Bone> bones, std::vector<Mat4>& out) {
		out.clear();
		out.reserve(bones.size());

		for (const Bone& bone : bones) {
			const Mat4 local = bone.rest.matrix();
			Mat4 model = local;
			if (bone.parent != NO_PARENT) {
				const Mat4 parent = bone.parent < out.size() ? out[bone.parent] : Mat4(1.0F);
				model = multiply_mat4(parent, local);
			}
			out.push_back(model);
		}
	}

	Skeletons::Skeletons(): entries_(SkeletonData{}) { }

	SkeletonId Skeletons::find(std::string_view name) const {
		return SkeletonId(entries_.find(name));
	}

	SkeletonId Skeletons::insert(std::string_view name, SkeletonData data) {
		return SkeletonId(entries_.insert(name, std::move(data)));
	}

	const Skeleton* Skeletons::get(SkeletonId id) const {
		return entries_.entry(id.index());
	}

	std::span<const Bone> Skeletons::bones(SkeletonId id) const {
		const Skeleton* skeleton = get(id);
		if (skeleton == nullptr) {
			return {};
		}
		return skeleton->value().bones;
	}

	SkeletonId Skeletons::find_by_id(Id id) const {
		return SkeletonId(entries_.find_by_id(id));
	}

	SkeletonId Skeletons::adopt(std::string_view name, Id id) {
		return SkeletonId(entries_.adopt(name, id));
	}

} // namespace colby::core::abi
