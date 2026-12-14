#include "core/abi/pose.hpp"

#include <algorithm>
#include <optional>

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

		/// rust's `f32::clamp`: outside the range folds to its end and nan is left alone.
		[[nodiscard]] float clamp_f32(float value, float low, float high) {
			if (value < low) {
				return low;
			}
			if (value > high) {
				return high;
			}
			return value;
		}

		void catch_up(std::vector<Pose>& poses, const std::vector<bool>& alive) {
			const std::size_t count = std::min(poses.size(), alive.size());
			for (std::size_t slot = 0; slot < count; ++slot) {
				if (alive[slot]) {
					poses[slot].previous = poses[slot].locals;
				}
			}
		}

	} // namespace

	Pose Pose::resting(SkeletonId skeleton, std::span<const Bone> bones) {
		Pose pose;
		pose.skeleton = skeleton;
		pose.locals.reserve(bones.size());
		for (const Bone& bone : bones) {
			pose.locals.push_back(bone.rest);
		}
		pose.previous = pose.locals;
		return pose;
	}

	bool Pose::set(std::uint16_t bone, const Transform& local) {
		if (bone >= locals.size()) {
			return false;
		}

		locals[bone] = local;
		return true;
	}

	void Pose::rest(std::span<const Bone> bones) {
		locals.clear();
		locals.reserve(bones.size());
		for (const Bone& bone : bones) {
			locals.push_back(bone.rest);
		}
	}

	PoseId Poses::spawn(const Pose& pose) {
		const std::optional<std::size_t> slot = take_slot();
		if (!slot.has_value() || *slot > UINT32_MAX) {
			return PoseId::NONE;
		}

		generations_[*slot] = generations_[*slot] == UINT32_MAX ? UINT32_MAX : generations_[*slot] + 1;
		alive_[*slot] = true;
		poses_[*slot] = pose;
		++live_;
		return PoseId::at(static_cast<std::uint32_t>(*slot), generations_[*slot]);
	}

	bool Poses::despawn(PoseId id) {
		const std::optional<std::size_t> slot = this->slot(id);
		if (!slot.has_value()) {
			return false;
		}

		alive_[*slot] = false;
		poses_[*slot] = Pose{};
		free_.push_back(id.index());
		--live_;
		return true;
	}

	void Poses::clear() {
		for (std::size_t slot = 0; slot < alive_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}

			alive_[slot] = false;
			poses_[slot] = Pose{};
			if (slot <= UINT32_MAX) {
				free_.push_back(static_cast<std::uint32_t>(slot));
			}
		}
		live_ = 0;
		pending_.clear();
		pending_all_ = false;
	}

	const Pose* Poses::get(PoseId id) const {
		const std::optional<std::size_t> slot = this->slot(id);
		return slot.has_value() ? &poses_[*slot] : nullptr;
	}

	Pose* Poses::get_mut(PoseId id) {
		const std::optional<std::size_t> slot = this->slot(id);
		return slot.has_value() ? &poses_[*slot] : nullptr;
	}

	bool Poses::alive(PoseId id) const {
		return this->slot(id).has_value();
	}

	std::uint32_t Poses::generation(std::size_t slot) const {
		return slot < generations_.size() ? generations_[slot] : 0;
	}

	std::vector<Poses::Item> Poses::iter() const {
		std::vector<Item> out;
		for (std::size_t slot = 0; slot < poses_.size() && slot < alive_.size(); ++slot) {
			if (alive_[slot] && slot <= UINT32_MAX) {
				out.push_back(
					{.id = PoseId::at(static_cast<std::uint32_t>(slot), generations_[slot]), .pose = &poses_[slot]});
			}
		}
		return out;
	}

	void Poses::advance() {
		catch_up(poses_, alive_);
		pending_.clear();
		pending_all_ = false;
	}

	void Poses::settle() {
		if (pending_all_) {
			catch_up(poses_, alive_);
			pending_.clear();
			pending_all_ = false;
			return;
		}

		for (const std::size_t slot : pending_) {
			if (slot < alive_.size() && alive_[slot] && slot < poses_.size()) {
				poses_[slot].previous = poses_[slot].locals;
			}
		}
		pending_.clear();
	}

	bool Poses::snap(PoseId id) {
		const std::optional<std::size_t> slot = this->slot(id);
		if (!slot.has_value()) {
			return false;
		}

		pending_.push_back(*slot);
		return true;
	}

	std::vector<PoseId> Poses::restore(std::span<const std::uint32_t> generations,
									   std::span<const PoseRestoreEntry> entries) {
		const std::size_t slots = std::min(generations.size(), MAX_POSES);
		poses_.assign(slots, Pose{});
		generations_.assign(generations.begin(), generations.begin() + static_cast<std::ptrdiff_t>(slots));
		alive_.assign(slots, false);
		free_.clear();
		pending_.clear();
		pending_all_ = false;
		live_ = 0;

		std::vector<PoseId> handles;
		handles.reserve(entries.size());
		for (const PoseRestoreEntry& entry : entries) {
			handles.push_back(put(entry.slot, entry.pose));
		}

		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!alive_[slot] && slot <= UINT32_MAX) {
				free_.push_back(static_cast<std::uint32_t>(slot));
			}
		}
		return handles;
	}

	std::size_t Poses::skinning(PoseId id, std::span<const Bone> bones, float t, std::vector<Mat4>& out) const {
		const std::size_t base = out.size();
		const std::size_t written = model(id, bones, t, out);
		const std::size_t count = std::min(written, bones.size());

		for (std::size_t index = 0; index < count; ++index) {
			out[base + index] = multiply_mat4(out[base + index], bones[index].inverse_bind);
		}
		return written;
	}

	std::size_t Poses::model(PoseId id, std::span<const Bone> bones, float t, std::vector<Mat4>& out) const {
		const Pose* pose = get(id);
		if (pose == nullptr) {
			return 0;
		}

		const std::size_t base = out.size();
		const float blend = clamp_f32(t, 0.0F, 1.0F);

		for (std::size_t index = 0; index < bones.size(); ++index) {
			const Bone& bone = bones[index];
			Transform local_transform = bone.rest;
			if (index < pose->locals.size() && index < pose->previous.size()) {
				local_transform = pose->previous[index].lerp(pose->locals[index], blend);
			} else if (index < pose->locals.size()) {
				// a pose narrower than its skeleton, and a bone with no past,
				// is drawn where it is rather than not at all.
				local_transform = pose->locals[index];
			}

			const Mat4 local = local_transform.matrix();
			Mat4 model = local;
			if (bone.parent != NO_PARENT) {
				const std::size_t parent = base + static_cast<std::size_t>(bone.parent);
				const Mat4 parent_matrix = parent < out.size() ? out[parent] : Mat4(1.0F);
				model = multiply_mat4(parent_matrix, local);
			}
			out.push_back(model);
		}
		return bones.size();
	}

	PoseId Poses::put(std::size_t slot, const Pose& pose) {
		if (slot >= alive_.size() || alive_[slot] || slot > UINT32_MAX) {
			return PoseId::NONE;
		}

		alive_[slot] = true;
		poses_[slot] = pose;
		generations_[slot] = std::max(generations_[slot], 1U);
		++live_;
		return PoseId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	std::optional<std::size_t> Poses::slot(PoseId id) const {
		if (!id.is_some()) {
			return std::nullopt;
		}

		const std::size_t slot = id.slot();
		if (slot < alive_.size() && alive_[slot] && slot < generations_.size() &&
			generations_[slot] == id.generation()) {
			return slot;
		}
		return std::nullopt;
	}

	std::optional<std::size_t> Poses::take_slot() {
		if (!free_.empty()) {
			const std::uint32_t index = free_.back();
			free_.pop_back();
			return static_cast<std::size_t>(index);
		}

		if (alive_.size() >= MAX_POSES) {
			return std::nullopt;
		}

		poses_.emplace_back();
		generations_.push_back(0);
		alive_.push_back(false);
		return alive_.size() - 1;
	}

} // namespace colby::core::abi
