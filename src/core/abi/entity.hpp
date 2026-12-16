#pragma once

// the host's entity table: fixed-capacity plain data, generational handles,
// hierarchy, interpolation, visibility and type-erased records.
//
// lookups are by handle every time. a handle whose generation no longer
// matches its slot resolves to nothing, whatever now lives there.

#include "core/abi/decal.hpp"
#include "core/abi/light.hpp"
#include "core/abi/particles.hpp"
#include "core/abi/record.hpp"
#include "core/abi/strew.hpp"
#include "core/abi/terrain.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace colby::core::abi {

	/// how many entities can exist at once.
	inline constexpr std::size_t MAX_ENTITIES = 1024;

	namespace detail {

		[[nodiscard]] inline float quat_dot(const Quat& one, const Quat& two) {
			return (one.x * two.x + one.z * two.z) + (one.y * two.y + one.w * two.w);
		}

		[[nodiscard]] inline Quat quat_normalized(const Quat& held) {
			const float length = std::sqrt(quat_dot(held, held));
			return Quat(held.w / length, held.x / length, held.y / length, held.z / length);
		}

		/// glam's sse2 scalar-angle round, used by its sine approximation.
		[[nodiscard]] inline float glam_round(float value) {
			const float sign = std::signbit(value) ? -0.0F : 0.0F;
			const float magic =
				std::bit_cast<float>(std::bit_cast<std::uint32_t>(8388608.0F) | std::bit_cast<std::uint32_t>(sign));
			float rounded = value + magic;
			rounded = rounded - magic;
			return std::abs(value) <= 8388608.0F ? rounded : value;
		}

		/// glam's sse2 sine approximation, lane for lane and without fma.
		[[nodiscard]] inline float glam_sin_approx(float angle) {
			constexpr float PI = 3.1415927F;
			constexpr float TWO_PI = 6.2831855F;
			constexpr float HALF_PI = 1.5707964F;
			float turned = angle * 0.15915494F;
			turned = glam_round(turned);
			float x = angle - TWO_PI * turned;

			const float sign = std::bit_cast<float>(std::bit_cast<std::uint32_t>(x) & 0x80000000U);
			const float toward =
				std::bit_cast<float>(std::bit_cast<std::uint32_t>(PI) | std::bit_cast<std::uint32_t>(sign));
			const float absolute = std::abs(x);
			const float reflected = toward - x;
			x = absolute <= HALF_PI ? x : reflected;
			const float square = x * x;

			float result = -2.3889859e-8F;
			result = result * square + 2.7525562e-6F;
			result = result * square + -0.00019840874F;
			result = result * square + 0.0083333310F;
			result = result * square + -0.16666667F;
			result = result * square + 1.0F;
			return result * x;
		}

		/// glam's scalar acos approximation, used by quaternion slerp.
		[[nodiscard]] inline float glam_acos_approx(float value) {
			const bool nonnegative = value >= 0.0F;
			const float x = std::abs(value);
			float omx = 1.0F - x;
			if (omx < 0.0F) {
				omx = 0.0F;
			}
			const float root = std::sqrt(omx);
			float result = -0.0012624911F;
			result = result * x + 0.00667009F;
			result = result * x - 0.017088126F;
			result = result * x + 0.03089188F;
			result = result * x - 0.050174303F;
			result = result * x + 0.08897899F;
			result = result * x - 0.2145988F;
			result = result * x + 1.5707963F;
			result *= root;
			return nonnegative ? result : 3.1415927F - result;
		}

		/// spherical interpolation following glam's sse2 implementation exactly.
		[[nodiscard]] inline Quat quat_slerp(Quat from, Quat end, float share) {
			float dot = quat_dot(from, end);
			if (dot < 0.0F) {
				end = Quat(-end.w, -end.x, -end.y, -end.z);
				dot = -dot;
			}

			constexpr float DOT_THRESHOLD = 1.0F - FLT_EPSILON;
			if (dot > DOT_THRESHOLD) {
				return quat_normalized(
					Quat(from.w * (1.0F - share) + end.w * share, from.x * (1.0F - share) + end.x * share,
						 from.y * (1.0F - share) + end.y * share, from.z * (1.0F - share) + end.z * share));
			}

			const float theta = glam_acos_approx(dot);
			const float scale1 = glam_sin_approx(theta * (1.0F - share));
			const float scale2 = glam_sin_approx(theta * share);
			const float theta_sine = glam_sin_approx(theta);
			return Quat(
				(from.w * scale1 + end.w * scale2) / theta_sine, (from.x * scale1 + end.x * scale2) / theta_sine,
				(from.y * scale1 + end.y * scale2) / theta_sine, (from.z * scale1 + end.z * scale2) / theta_sine);
		}

	} // namespace detail

	/// where an entity is, how it is turned, and how big it is.
	///
	/// @note: not pod and not repr(c). it never crosses as raw bytes; quat
	/// member order inside glm is w,x,y,z, but record serialization writes
	/// xyzw explicitly.
	struct Transform {
		Vec3 position = Vec3(0.0F);
		Quat rotation = Quat(1.0F, 0.0F, 0.0F, 0.0F);
		Vec3 scale = Vec3(1.0F);

		static const Transform IDENTITY;

		/// a transform at a position, with everything else left alone.
		[[nodiscard]] static Transform at(Vec3 position) {
			Transform held = IDENTITY;
			held.position = position;
			return held;
		}

		/// the transform a model matrix stands for.
		[[nodiscard]] COLBY_CORE_API static Transform from_matrix(const Mat4& matrix);

		/// the model matrix this transform stands for.
		[[nodiscard]] COLBY_CORE_API Mat4 matrix() const;

		/// sets every axis of the scale at once.
		void set_scale(float scale) {
			this->scale = Vec3(scale);
		}

		/// this transform with another applied inside it.
		[[nodiscard]] Transform then(const Transform& child) const {
			return {
				position + colby::core::detail::glam_quat_mul_vec3(rotation, scale * child.position),
				colby::core::detail::glam_quat_mul(rotation, child.rotation),
				scale * child.scale,
			};
		}

		/// the transform that, applied inside parent, lands at world.
		[[nodiscard]] static Transform local_of(const Transform& world, const Transform& parent) {
			const Quat undo = glm::conjugate(parent.rotation);
			Vec3 scale = parent.scale;
			if (scale.x == 0.0F) {
				scale.x = 1.0F;
			}
			if (scale.y == 0.0F) {
				scale.y = 1.0F;
			}
			if (scale.z == 0.0F) {
				scale.z = 1.0F;
			}

			return {
				(undo * (world.position - parent.position)) / scale,
				undo * world.rotation,
				world.scale / scale,
			};
		}

		/// this transform part of the way towards another one.
		///
		/// both ends are exact rather than merely close, because quaternion
		/// slerp's final normalize otherwise changes the endpoint by an ulp.
		[[nodiscard]] Transform lerp(const Transform& other, float t) const {
			if (t <= 0.0F || *this == other) {
				return *this;
			}
			if (t >= 1.0F) {
				return other;
			}
			return {
				colby::core::detail::glam_lerp(position, other.position, t),
				detail::quat_slerp(rotation, other.rotation, t),
				colby::core::detail::glam_lerp(scale, other.scale, t),
			};
		}

		[[nodiscard]] bool operator==(const Transform&) const = default;
	};

	inline const Transform Transform::IDENTITY{};

	/// a transform's fields, for an inspector, a reader and a writer.
	inline const Field<Transform> TRANSFORM_FIELDS[]{
		COLBY_ABI_FIELD(Transform, position, Kind::Vec3(), "position",
						"where it is: in the world on its own, inside its parent when it hangs off one"),
		COLBY_ABI_FIELD(Transform, rotation, Kind::Quat(), "rotation", "which way it is turned"),
		COLBY_ABI_FIELD(Transform, scale, Kind::Vec3(), "scale", "how big it is along each axis"),
	};

	/// what an entity looks like: a shape, what it is made of, and a tint.
	struct Renderable {
		MeshId mesh = MeshId::NONE;
		MaterialId material = MaterialId::DEFAULT;
		Vec3 color = Vec3(1.0F);
		PoseId pose = PoseId::NONE;

		static const Renderable NOTHING;

		/// a shape in a color, made of the default material.
		[[nodiscard]] static Renderable create(MeshId mesh, Vec3 color) {
			Renderable held;
			held.mesh = mesh;
			held.color = color;
			return held;
		}

		/// the same, made of something in particular.
		[[nodiscard]] static Renderable of(MeshId mesh, MaterialId material, Vec3 color) {
			Renderable held;
			held.mesh = mesh;
			held.material = material;
			held.color = color;
			return held;
		}

		/// the same, moved by a pose.
		[[nodiscard]] Renderable posed(PoseId pose) const {
			Renderable held = *this;
			held.pose = pose;
			return held;
		}

		[[nodiscard]] bool operator==(const Renderable&) const = default;
	};

	inline const Renderable Renderable::NOTHING{};

	inline const Field<Renderable> RENDERABLE_FIELDS[]{
		COLBY_ABI_FIELD(Renderable, mesh, Kind::Mesh(), "mesh", "the shape to draw"),
		COLBY_ABI_FIELD(Renderable, material, Kind::Material(), "material", "what it is made of"),
		COLBY_ABI_FIELD(Renderable, color, Kind::Color(), "color", "its own tint, multiplied into the material"),
		COLBY_ABI_FIELD(Renderable, pose, Kind::Pose(), "pose", "the bones that move it, or none"),
	};

	/// how the renderer treats an entity beyond what it looks like.
	struct Drawing {
		std::uint32_t covers = 0;
		static const Drawing NONE;
		[[nodiscard]] bool does_cover() const {
			return covers != 0;
		}
		[[nodiscard]] bool operator==(const Drawing&) const = default;
	};
	inline const Drawing Drawing::NONE{};

	inline constexpr Row DRAWING_ROWS[]{
		COLBY_ABI_ROW_BOOL(Drawing, covers,
						   "drawn into the pass before the scene ahead of the cover test, whatever its size"),
	};
	inline const Record<Drawing> DRAWING{"drawing", "how the renderer treats the entity beyond what it looks like",
										 std::span<const Row>(DRAWING_ROWS), Drawing::NONE};

	/// how the editor treats an entity.
	struct Editing {
		std::uint32_t group = 0;
		static const Editing NONE;
		[[nodiscard]] bool is_group() const {
			return group != 0;
		}
		[[nodiscard]] bool operator==(const Editing&) const = default;
	};
	inline const Editing Editing::NONE{};

	inline constexpr Row EDITING_ROWS[]{
		COLBY_ABI_ROW_BOOL(Editing, group, "a click in the picture on anything hanging off it selects it instead"),
	};
	inline const Record<Editing> EDITING{"editing", "how the editor treats the entity",
										 std::span<const Row>(EDITING_ROWS), Editing::NONE};

	/// where an entity's baked light is, and whether a bake reaches it at all.
	struct Baking {
		std::uint32_t skip = 0;
		std::int32_t left = 0;
		std::int32_t top = 0;
		std::int32_t width = 0;
		std::int32_t height = 0;

		static const Baking NONE;
		[[nodiscard]] bool is_skipped() const {
			return skip != 0;
		}
		[[nodiscard]] bool is_baked() const {
			return width > 0 && height > 0;
		}
		[[nodiscard]] bool operator==(const Baking&) const = default;
	};
	inline const Baking Baking::NONE{};

	inline constexpr Row BAKING_ROWS[]{
		COLBY_ABI_ROW_BOOL(Baking, skip, "left out of every bake: neither lit by it nor lighting anything in it"),
		COLBY_ABI_ROW_INT(Baking, left,
						  "where its light starts on the lightmap, in texels from the left; a bake writes it"),
		COLBY_ABI_ROW_INT(Baking, top,
						  "where its light starts on the lightmap, in texels from the top; a bake writes it"),
		COLBY_ABI_ROW_INT(Baking, width, "how many texels across its light takes, nought for none; a bake writes it"),
		COLBY_ABI_ROW_INT(Baking, height, "how many texels down its light takes; a bake writes it"),
	};
	inline const Record<Baking> BAKING{
		"baking", "where the entity's baked light is on the world's lightmap, and whether a bake leaves it out",
		std::span<const Row>(BAKING_ROWS), Baking::NONE};

	/// one entry of a restore description.
	struct RestoreEntry {
		std::size_t slot = 0;
		Transform transform;
		Renderable renderable;
	};

	/// one living entity yielded by Entities::iter.
	struct EntityEntry {
		EntityId id;
		const Transform* transform;
		const Renderable* renderable;
	};

	/// the host's entity table.
	class Entities {
	public:
		Entities() = default;

		/// creates an entity at the origin.
		EntityId spawn() {
			return spawn_at(Transform::IDENTITY);
		}

		/// creates an entity with a transform.
		[[nodiscard]] COLBY_CORE_API EntityId spawn_at(const Transform& transform);

		/// destroys an entity.
		COLBY_CORE_API bool despawn(EntityId id);

		/// destroys everything.
		COLBY_CORE_API void clear();

		/// whether a handle refers to a living entity.
		[[nodiscard]] bool alive(EntityId id) const {
			return resolve(id).has_value();
		}

		/// how many entities are alive.
		[[nodiscard]] std::size_t size() const {
			return live_;
		}

		/// whether there are no entities at all.
		[[nodiscard]] bool is_empty() const {
			return live_ == 0;
		}

		/// how many more entities can be created.
		[[nodiscard]] std::size_t capacity_left() const {
			return MAX_ENTITIES - alive_.size() + free_.size();
		}

		[[nodiscard]] COLBY_CORE_API const Transform* transform(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Transform* transform_mut(EntityId id);
		[[nodiscard]] COLBY_CORE_API const Renderable* renderable(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Renderable* renderable_mut(EntityId id);
		COLBY_CORE_API bool set_renderable(EntityId id, const Renderable& renderable);
		[[nodiscard]] COLBY_CORE_API const Light* light(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Light* light_mut(EntityId id);
		COLBY_CORE_API bool set_light(EntityId id, const Light& light);
		[[nodiscard]] COLBY_CORE_API const Emitter* emitter(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Emitter* emitter_mut(EntityId id);
		COLBY_CORE_API bool set_emitter(EntityId id, const Emitter& emitter);
		[[nodiscard]] COLBY_CORE_API const Terrain* terrain(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Terrain* terrain_mut(EntityId id);
		COLBY_CORE_API bool set_terrain(EntityId id, const Terrain& terrain);
		[[nodiscard]] COLBY_CORE_API const Decal* decal(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Decal* decal_mut(EntityId id);
		COLBY_CORE_API bool set_decal(EntityId id, const Decal& decal);
		[[nodiscard]] COLBY_CORE_API const Mask* mask(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API Mask* mask_mut(EntityId id);
		COLBY_CORE_API bool set_mask(EntityId id, std::optional<Mask> mask);
		[[nodiscard]] COLBY_CORE_API std::string_view name(EntityId id) const;
		COLBY_CORE_API bool set_name(EntityId id, std::string_view name);
		[[nodiscard]] COLBY_CORE_API EntityId parent(EntityId id) const;
		COLBY_CORE_API bool set_parent(EntityId id, EntityId parent);
		[[nodiscard]] COLBY_CORE_API std::optional<Transform> placed(EntityId id) const;
		COLBY_CORE_API bool set_placed(EntityId id, const Transform& world);
		[[nodiscard]] COLBY_CORE_API bool hidden(EntityId id) const;
		COLBY_CORE_API bool set_hidden(EntityId id, bool hidden);
		[[nodiscard]] COLBY_CORE_API bool shown(EntityId id) const;
		[[nodiscard]] COLBY_CORE_API bool takes_decals(EntityId id) const;
		COLBY_CORE_API bool set_takes_decals(EntityId id, bool takes);

		/// declares a record every entity carries, or declares it again.
		template <class T>
		[[nodiscard]] core::Result<Declared> declare(const Record<T>& record) {
			return records_.declare(record);
		}

		/// one entity's copy of a record.
		template <class T>
		[[nodiscard]] const T* record(const Record<T>& record, EntityId id) const {
			const auto slot = resolve(id);
			return slot ? records_.view(record, *slot) : nullptr;
		}

		/// one entity's copy of a record, to change.
		template <class T>
		[[nodiscard]] T* record_mut(const Record<T>& record, EntityId id) {
			const auto slot = resolve(id);
			return slot ? records_.view_mut(record, *slot) : nullptr;
		}

		/// every slot's copy of a record, in slot order, dead slots included.
		template <class T>
		[[nodiscard]] std::span<const T> column(const Record<T>& record) const {
			return records_.column(record);
		}

		[[nodiscard]] const Records& records() const {
			return records_;
		}
		[[nodiscard]] Records& records_mut() {
			return records_;
		}

		[[nodiscard]] COLBY_CORE_API std::optional<Value> field(EntityId id, std::size_t table,
																std::size_t column) const;
		COLBY_CORE_API bool set_field(EntityId id, std::size_t table, std::size_t column, const Value& value);
		[[nodiscard]] COLBY_CORE_API std::vector<Noted> noted(EntityId id) const;
		COLBY_CORE_API std::vector<Refused> note(EntityId id, std::span<const Noted> noted);
		[[nodiscard]] COLBY_CORE_API std::span<const Noted> waiting(EntityId id) const;

		/// moves the present into the past, ready for another step.
		COLBY_CORE_API void advance();

		/// applies everything that asked not to be interpolated this step.
		COLBY_CORE_API void settle();

		/// declares that an entity's transform changed discontinuously.
		COLBY_CORE_API bool snap(EntityId id);

		/// the same for the whole table, for when a scene cuts rather than moves.
		void snap_all() {
			pending_all_ = true;
		}

		[[nodiscard]] COLBY_CORE_API std::optional<Transform> interpolated(EntityId id, float t) const;
		[[nodiscard]] COLBY_CORE_API std::optional<Transform> blended(EntityId id, float t) const;

		/// every living entity, with pointers valid until the table changes.
		[[nodiscard]] COLBY_CORE_API std::vector<EntityEntry> iter() const;

		/// rebuilds the whole table from a description, slot for slot.
		COLBY_CORE_API std::vector<EntityId> restore(std::span<const std::uint32_t> generations,
													 std::span<const RestoreEntry> entries);

		/// puts one entity into a named slot of a table already in use.
		COLBY_CORE_API EntityId graft(std::size_t slot, std::uint32_t generation, const Transform& transform,
									  const Renderable& renderable);

		/// how many slots the table has ever handed out.
		[[nodiscard]] std::size_t slots() const {
			return alive_.size();
		}

		/// who is in one slot, if anybody.
		[[nodiscard]] COLBY_CORE_API EntityId at(std::size_t slot) const;

		/// which occupant of a slot the table is on.
		[[nodiscard]] std::uint32_t generation(std::size_t slot) const {
			return slot < generations_.size() ? generations_[slot] : 0;
		}

	private:
		[[nodiscard]] COLBY_CORE_API std::optional<std::size_t> resolve(EntityId id) const;
		[[nodiscard]] std::optional<std::size_t> take_slot();
		EntityId put(std::size_t slot, const Transform& transform, const Renderable& renderable);
		void push_slot();

		std::vector<Transform> transforms_;
		std::vector<Transform> previous_;
		std::vector<Renderable> renderables_;
		std::vector<Light> lights_;
		std::vector<Emitter> emitters_;
		std::vector<Terrain> terrains_;
		std::vector<Decal> decals_;
		std::vector<std::optional<Mask>> masks_;
		std::vector<EntityId> parents_;
		std::vector<bool> hidden_;
		std::vector<bool> undecaled_;
		Names names_;
		Records records_;
		std::vector<std::uint32_t> generations_;
		std::vector<bool> alive_;
		std::vector<std::uint32_t> free_;
		std::vector<std::size_t> pending_;
		bool pending_all_ = false;
		std::size_t live_ = 0;
	};

	/// whether an entity strews its mesh rather than drawing it where it stands.
	[[nodiscard]] inline bool strews(const Entities& entities, EntityId id) {
		const Strewing* held = entities.record(STREWING, id);
		return held != nullptr && held->does_strew();
	}

} // namespace colby::core::abi
