#pragma once

// poses: where a skeleton's bones are this step, with the same interpolation
// discipline as the entity table. resolving is two forward passes over one
// buffer because a skeleton is ordered parents first.

#include "core/abi/entity.hpp"
#include "core/abi/handles.hpp"
#include "core/abi/skeleton.hpp"
#include "core/api.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace colby::core::abi {

	/// the most poses that may exist at once.
	inline constexpr std::size_t MAX_POSES = 256;

	/// where one skeleton's bones are.
	struct Pose {
		/// which skeleton these are the bones of.
		SkeletonId skeleton;

		/// each bone's transform relative to its parent, this step.
		std::vector<Transform> locals;

		/// the same at the previous step, which the picture is drawn between.
		std::vector<Transform> previous;

		/// a pose of a skeleton, with every bone left where the skeleton put it.
		///
		/// @param skeleton - the handle this poses
		/// @param bones - that skeleton's bones, for their rests
		[[nodiscard]] COLBY_CORE_API static Pose resting(SkeletonId skeleton, std::span<const Bone> bones);

		/// how many bones it holds.
		[[nodiscard]] std::size_t size() const {
			return locals.size();
		}

		/// whether it holds none.
		[[nodiscard]] bool is_empty() const {
			return locals.empty();
		}

		/// moves one bone, doing nothing if there is no such bone.
		///
		/// @param bone - its index in the skeleton
		/// @param local - where to put it, relative to its parent
		/// @return true if the bone was there
		COLBY_CORE_API bool set(std::uint16_t bone, const Transform& local);

		/// puts every bone back where its skeleton has it.
		///
		/// @param bones - the skeleton's bones
		COLBY_CORE_API void rest(std::span<const Bone> bones);

		[[nodiscard]] bool operator==(const Pose&) const = default;
	};

	/// one `(slot, pose)` entry of a table restore.
	struct PoseRestoreEntry {
		std::size_t slot = 0;
		Pose pose;
	};

	/// every pose in the world.
	class Poses {
	public:
		/// one living pose, with its handle.
		struct Item {
			PoseId id;
			const Pose* pose = nullptr;
		};

		/// creates a pose, resting.
		///
		/// @param pose - what to create; Pose::resting is the usual argument
		/// @return its handle, or PoseId::NONE if the table is full
		COLBY_CORE_API PoseId spawn(const Pose& pose);

		/// destroys a pose.
		///
		/// @param id - the handle to destroy
		/// @return true if it existed, false if the handle was stale
		COLBY_CORE_API bool despawn(PoseId id);

		/// destroys everything.
		COLBY_CORE_API void clear();

		/// a pose.
		[[nodiscard]] COLBY_CORE_API const Pose* get(PoseId id) const;

		/// a pose, to move.
		[[nodiscard]] COLBY_CORE_API Pose* get_mut(PoseId id);

		/// whether a handle refers to a living pose.
		[[nodiscard]] COLBY_CORE_API bool alive(PoseId id) const;

		/// how many poses exist.
		[[nodiscard]] std::size_t size() const {
			return live_;
		}

		/// whether there are none at all.
		[[nodiscard]] bool is_empty() const {
			return live_ == 0;
		}

		/// how many slots the table has ever handed out.
		[[nodiscard]] std::size_t slots() const {
			return alive_.size();
		}

		/// which occupant of a slot the table is on, or zero for one never used.
		[[nodiscard]] COLBY_CORE_API std::uint32_t generation(std::size_t slot) const;

		/// every living pose, with its handle, in slot order.
		[[nodiscard]] COLBY_CORE_API std::vector<Item> iter() const;

		/// moves every pose's present into its past, ready for another step.
		COLBY_CORE_API void advance();

		/// applies everything that asked not to be interpolated this step.
		COLBY_CORE_API void settle();

		/// declares that a pose changed discontinuously.
		///
		/// @param id - the pose that jumped
		/// @return true if the handle resolved
		COLBY_CORE_API bool snap(PoseId id);

		/// the same for every pose, for when a scene is replaced rather than moved.
		void snap_all() {
			pending_all_ = true;
		}

		/// rebuilds the whole table from a description, slot for slot.
		///
		/// @param generations - the generation of every slot, dead ones included
		/// @param entries - one `(slot, pose)` for each living pose
		/// @return one handle per entry, in order, PoseId::NONE where the slot would not hold it
		COLBY_CORE_API std::vector<PoseId> restore(std::span<const std::uint32_t> generations,
												   std::span<const PoseRestoreEntry> entries);

		/// the matrices one pose hands the vertex stage, appended to a buffer.
		///
		/// one per bone, `model_of(bone) * inverse_bind`; the first pass writes
		/// model matrices and the second turns them into skinning matrices in
		/// place because children need the unbound parent matrix.
		///
		/// @param id - the pose to resolve
		/// @param bones - its skeleton's bones, parents first
		/// @param t - how far past the previous step this frame sits
		/// @param out - the buffer to append to
		/// @return how many matrices were appended
		COLBY_CORE_API std::size_t skinning(PoseId id, std::span<const Bone> bones, float t,
											std::vector<Mat4>& out) const;

		/// where every bone of one pose is, in the model's own space.
		///
		/// @param id - the pose to resolve
		/// @param bones - its skeleton's bones, parents first
		/// @param t - how far past the previous step this sits
		/// @param out - the buffer to append to
		/// @return how many matrices were appended
		COLBY_CORE_API std::size_t model(PoseId id, std::span<const Bone> bones, float t, std::vector<Mat4>& out) const;

	private:
		[[nodiscard]] std::optional<std::size_t> slot(PoseId id) const;
		[[nodiscard]] std::optional<std::size_t> take_slot();
		COLBY_CORE_API PoseId put(std::size_t slot, const Pose& pose);

		std::vector<Pose> poses_;
		std::vector<std::uint32_t> generations_;
		std::vector<bool> alive_;
		std::vector<std::uint32_t> free_;
		std::size_t live_ = 0;
		std::vector<std::size_t> pending_;
		bool pending_all_ = false;
	};

} // namespace colby::core::abi
