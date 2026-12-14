#pragma once

// skeletons: the bones a skinned mesh is moved by, and the host's registry of
// them. a parent always comes before its child, so a pose resolves in one
// forward pass with no recursion and no scratch.

#include "core/abi/entity.hpp"
#include "core/abi/registry.hpp"
#include "core/api.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	/// the most bones one skeleton may have.
	inline constexpr std::size_t MAX_BONES = 256;

	/// what Bone::parent holds when a bone is the top of its tree.
	inline constexpr std::uint16_t NO_PARENT = UINT16_MAX;

	/// one bone.
	struct Bone {
		/// what the file called it; animation matches bones by this text.
		std::string name;
		/// which bone this one hangs off, or NO_PARENT.
		std::uint16_t parent = NO_PARENT;
		/// the mesh's own space into this bone's, as the mesh was authored.
		Mat4 inverse_bind = Mat4(1.0F);
		/// where it sits relative to its parent when nothing has moved it.
		Transform rest = Transform::IDENTITY;

		[[nodiscard]] bool operator==(const Bone&) const = default;
	};

	/// a skeleton as the world holds it.
	struct SkeletonData {
		/// every bone, parents before children.
		std::vector<Bone> bones;

		/// looks a bone up by name.
		[[nodiscard]] COLBY_CORE_API std::optional<std::uint16_t> find(std::string_view name) const;

		/// whether every bone's parent comes before it.
		[[nodiscard]] COLBY_CORE_API bool is_ordered() const;

		/// how many bones there are.
		[[nodiscard]] std::size_t size() const {
			return bones.size();
		}

		/// whether it has no bones at all, which is what the null skeleton is.
		[[nodiscard]] bool is_empty() const {
			return bones.empty();
		}

		[[nodiscard]] bool operator==(const SkeletonData&) const = default;
	};

	/// every bone's model-space matrix with nothing animating it.
	///
	/// @param bones - the skeleton, parents before children
	/// @param out - cleared and filled, one matrix a bone
	COLBY_CORE_API void rests(std::span<const Bone> bones, std::vector<Mat4>& out);

	/// one entry of the skeleton registry.
	using Skeleton = Entry<SkeletonData>;

	/// every skeleton the host has loaded, addressed by SkeletonId.
	class Skeletons {
	public:
		using const_iterator = Registry<SkeletonData>::const_iterator;

		/// a registry holding the null skeleton and nothing else.
		COLBY_CORE_API Skeletons();

		/// looks a skeleton up by name.
		[[nodiscard]] COLBY_CORE_API SkeletonId find(std::string_view name) const;

		/// registers a skeleton under a name, replacing whatever was there.
		COLBY_CORE_API SkeletonId insert(std::string_view name, SkeletonData data);

		/// one skeleton, by handle.
		[[nodiscard]] COLBY_CORE_API const Skeleton* get(SkeletonId id) const;

		/// the bones of one skeleton, by handle; the null or a wild one has none.
		[[nodiscard]] COLBY_CORE_API std::span<const Bone> bones(SkeletonId id) const;

		/// which of these an identity belongs to, or nothing.
		[[nodiscard]] COLBY_CORE_API SkeletonId find_by_id(Id id) const;

		/// files a name against an identity, moving an entry that already has it.
		COLBY_CORE_API SkeletonId adopt(std::string_view name, Id id);

		/// how many skeletons there are, counting the null one.
		[[nodiscard]] std::size_t size() const {
			return entries_.size();
		}

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return entries_.is_empty();
		}

		/// every skeleton, in slot order, starting with the null one.
		[[nodiscard]] const_iterator begin() const {
			return entries_.begin();
		}

		/// the end of the skeletons.
		[[nodiscard]] const_iterator end() const {
			return entries_.end();
		}

	private:
		Registry<SkeletonData> entries_;
	};

} // namespace colby::core::abi
