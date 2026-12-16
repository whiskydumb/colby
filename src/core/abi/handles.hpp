#pragma once

// generational and indexed handles, shared by the abi tables.
//
// every handle is plain data of one or two four-byte words. a zeroed handle
// refers to nothing, which is what makes a memset world-safe default possible
// here exactly as it is in rust. the types deliberately do not convert to or
// from integers: a mesh slot and a texture slot are different answers even
// when their numbers agree.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace colby::core::abi {

	/// a generational handle into one fixed table.
	///
	/// the tag type makes every instantiation a distinct type. generation zero
	/// is reserved for nothing, so a slot's first occupant is generation one.
	template <class Tag>
	struct GenerationalHandle {
		/// refers to nothing, and always will.
		static const GenerationalHandle NONE;

		/// which occupant of that slot this handle names.
		[[nodiscard]] constexpr std::uint32_t generation() const {
			return generation_;
		}

		/// whether it could refer to anything at all.
		[[nodiscard]] constexpr bool is_some() const {
			return generation_ != 0;
		}

		/// whether it refers to nothing.
		[[nodiscard]] constexpr bool is_none() const {
			return generation_ == 0;
		}

		/// the slot this addresses, whatever lives there now.
		[[nodiscard]] constexpr std::size_t slot() const {
			return static_cast<std::size_t>(index_);
		}

		/// the raw slot number this addresses.
		[[nodiscard]] constexpr std::uint32_t index() const {
			return index_;
		}

		/// a handle naming one occupant of one slot.
		[[nodiscard]] static constexpr GenerationalHandle at(std::uint32_t index, std::uint32_t generation) {
			GenerationalHandle held;
			held.index_ = index;
			held.generation_ = generation;
			return held;
		}

		[[nodiscard]] constexpr bool operator==(const GenerationalHandle&) const = default;

	private:
		std::uint32_t index_ = 0;
		std::uint32_t generation_ = 0;
	};

	template <class Tag>
	inline constexpr GenerationalHandle<Tag> GenerationalHandle<Tag>::NONE{};

	struct EntityTag;
	struct BodyTag;
	struct JointTag;
	struct PoseTag;

	/// a handle to an entity.
	using EntityId = GenerationalHandle<EntityTag>;

	/// a handle to a physics body.
	using BodyId = GenerationalHandle<BodyTag>;

	/// a handle to a physics joint.
	using JointId = GenerationalHandle<JointTag>;

	/// a handle to a skeleton pose.
	using PoseId = GenerationalHandle<PoseTag>;

	/// a non-generational index into one grow-only resource registry.
	template <class Tag>
	struct RegistryHandle {
		/// refers to nothing. what anything unset holds.
		static const RegistryHandle NONE;

		// built-in slots. only some apply to any one table, but they are part
		// of the handle type because c++ cannot add per-specialization static
		// members without giving the handles different storage types.
		static const RegistryHandle CUBE;
		static const RegistryHandle QUAD;
		static const RegistryHandle SPHERE;
		static const RegistryHandle DEFAULT;
		static const RegistryHandle FLAT_NORMAL;

		constexpr RegistryHandle() = default;

		/// a handle to a slot.
		explicit constexpr RegistryHandle(std::uint32_t index): index_(index) { }

		/// the slot this addresses.
		[[nodiscard]] constexpr std::uint32_t index() const {
			return index_;
		}

		/// the same slot, as an index into a vector.
		[[nodiscard]] constexpr std::size_t slot() const {
			return static_cast<std::size_t>(index_);
		}

		/// whether it refers to anything at all.
		[[nodiscard]] constexpr bool is_some() const {
			return index_ != 0;
		}

		[[nodiscard]] constexpr bool operator==(const RegistryHandle&) const = default;

	private:
		std::uint32_t index_ = 0;
	};

	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::NONE{};
	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::CUBE{1};
	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::QUAD{2};
	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::SPHERE{3};
	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::DEFAULT{1};
	template <class Tag>
	inline const RegistryHandle<Tag> RegistryHandle<Tag>::FLAT_NORMAL{2};

	struct MeshTag;
	struct MaterialTag;
	struct TextureTag;
	struct SkeletonTag;
	struct ClipTag;

	/// a handle to a mesh in the mesh registry.
	using MeshId = RegistryHandle<MeshTag>;

	/// a handle to a material in the material registry.
	using MaterialId = RegistryHandle<MaterialTag>;

	/// a handle to a texture in the texture registry.
	using TextureId = RegistryHandle<TextureTag>;

	/// a handle to a skeleton in the skeleton registry.
	using SkeletonId = RegistryHandle<SkeletonTag>;

	/// a handle to an animation clip in the clip registry.
	using ClipId = RegistryHandle<ClipTag>;

	static_assert(sizeof(EntityId) == 8);
	static_assert(sizeof(BodyId) == 8);
	static_assert(sizeof(JointId) == 8);
	static_assert(sizeof(PoseId) == 8);
	static_assert(sizeof(MeshId) == 4);
	static_assert(sizeof(MaterialId) == 4);
	static_assert(sizeof(TextureId) == 4);
	static_assert(sizeof(SkeletonId) == 4);
	static_assert(sizeof(ClipId) == 4);
	static_assert(std::is_trivially_copyable_v<EntityId>);
	static_assert(std::is_trivially_copyable_v<BodyId>);
	static_assert(std::is_trivially_copyable_v<JointId>);
	static_assert(std::is_trivially_copyable_v<PoseId>);
	static_assert(std::is_trivially_copyable_v<MeshId>);
	static_assert(std::is_trivially_copyable_v<MaterialId>);
	static_assert(std::is_trivially_copyable_v<TextureId>);
	static_assert(std::is_trivially_copyable_v<SkeletonId>);
	static_assert(std::is_trivially_copyable_v<ClipId>);
	static_assert(std::is_standard_layout_v<EntityId>);
	static_assert(std::is_standard_layout_v<MeshId>);

} // namespace colby::core::abi
