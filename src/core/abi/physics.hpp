#pragma once

// physics: the plain data the host owns and a solver is handed.
//
// this is the authoritative body table, the trace vocabulary, and the two
// function pointers a host installs. it is deliberately not the solver: a
// saved scene, the editor and a hot-reloaded game all read these records
// without knowing how collisions are integrated.

#include "core/abi/entity.hpp"
#include "core/abi/names.hpp"
#include "core/abi/net.hpp"
#include "core/abi/water.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace colby::core::abi {

	/// how many bodies can exist at once.
	inline constexpr std::size_t MAX_BODIES = 1024;

	/// how many bodies one trace can pretend are not there.
	inline constexpr std::size_t MAX_IGNORED = 8;

	/// which layers a body is on, and which layers it interacts with.
	struct Layers {
		std::uint32_t layer = 1;
		std::uint32_t mask = std::numeric_limits<std::uint32_t>::max();

		/// on every layer, interacting with every layer.
		static const Layers ALL;

		/// on layer zero, interacting with every layer.
		static const Layers DEFAULT;

		/// on no layer, interacting with none.
		static const Layers NONE;

		/// the bit that stands for one layer. the shift wraps at thirty-two,
		/// exactly as the rust implementation's masked shift does.
		[[nodiscard]] static constexpr std::uint32_t bit(std::uint32_t index) {
			return 1U << (index % 32U);
		}

		/// one layer, interacting with everything.
		[[nodiscard]] static constexpr Layers single(std::uint32_t index) {
			return Layers{bit(index), std::numeric_limits<std::uint32_t>::max()};
		}

		/// a layer set and an interaction mask. named `of` rather than rust's
		/// `new`, which is a c++ keyword.
		[[nodiscard]] static constexpr Layers of(std::uint32_t layer, std::uint32_t mask) {
			return Layers{layer, mask};
		}

		/// the same layers, interacting with something else.
		[[nodiscard]] constexpr Layers interacting(std::uint32_t with) const {
			return Layers{layer, with};
		}

		/// whether either side can see the other. the test is symmetric.
		[[nodiscard]] constexpr bool meets(Layers other) const {
			return (layer & other.mask) != 0U && (other.layer & mask) != 0U;
		}

		[[nodiscard]] bool operator==(const Layers&) const = default;
	};

	inline constexpr Layers Layers::ALL{std::numeric_limits<std::uint32_t>::max(),
										std::numeric_limits<std::uint32_t>::max()};
	inline constexpr Layers Layers::DEFAULT{1, std::numeric_limits<std::uint32_t>::max()};
	inline constexpr Layers Layers::NONE{0, 0};

	/// which of the three shapes a body is.
	enum class ShapeKind : std::uint32_t {
		/// a box, `extents` half-wide on each axis.
		Box = 0,
		/// a ball of `radius`.
		Sphere = 1,
		/// the triangles of `mesh`.
		Mesh = 2,
	};

	inline constexpr std::array SHAPE_KIND_WORDS{
		std::string_view("box"),
		std::string_view("sphere"),
		std::string_view("mesh"),
	};

	/// the spellings a shape kind may take, in declaration order.
	[[nodiscard]] constexpr Words shape_kind_words() {
		return Words{SHAPE_KIND_WORDS.data(), SHAPE_KIND_WORDS.size()};
	}

	/// the kind at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<ShapeKind> shape_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return ShapeKind::Box;
		case 1:
			return ShapeKind::Sphere;
		case 2:
			return ShapeKind::Mesh;
		default:
			return std::nullopt;
		}
	}

	/// where this kind is in the word list.
	[[nodiscard]] constexpr std::uint32_t shape_kind_index(ShapeKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	/// the word this kind is written as.
	[[nodiscard]] constexpr std::string_view shape_kind_word(ShapeKind kind) {
		return SHAPE_KIND_WORDS[shape_kind_index(kind)];
	}

	/// what a body is shaped like. one record covers all three kinds; the
	/// fields a kind does not use are left zero.
	struct Shape {
		ShapeKind kind = ShapeKind::Box;
		float radius = 0.0F;
		Vec3 extents = Vec3(0.5F);
		MeshId mesh;

		/// a unit cube, one wide on every axis.
		static const Shape UNIT;

		/// a ball.
		[[nodiscard]] static Shape ball(float radius) {
			Shape held;
			held.kind = ShapeKind::Sphere;
			held.radius = radius;
			held.extents = Vec3(0.0F);
			return held;
		}

		/// a box, extents half-wide on each axis.
		[[nodiscard]] static Shape cuboid(const Vec3& extents) {
			Shape held;
			held.kind = ShapeKind::Box;
			held.extents = extents;
			return held;
		}

		/// the triangles of a mesh, exactly as they are.
		[[nodiscard]] static Shape mesh_shape(MeshId mesh) {
			Shape held;
			held.kind = ShapeKind::Mesh;
			held.extents = Vec3(0.0F);
			held.mesh = mesh;
			return held;
		}

		/// a box around a mesh, from the bounds the mesh reports.
		/// @return the box, and where its middle sits relative to the mesh's origin
		[[nodiscard]] static std::pair<Shape, Vec3> around(const Vec3& min, const Vec3& max) {
			const Vec3 extents = colby::core::detail::glam_max((max - min) * 0.5F, Vec3(0.0F));
			return {Shape::cuboid(extents), (min + max) * 0.5F};
		}

		/// the half-extents of the smallest axis-aligned box holding this
		/// shape, before any rotation. a mesh reports nothing.
		[[nodiscard]] Vec3 local_extents() const {
			switch (kind) {
			case ShapeKind::Box:
				return extents;
			case ShapeKind::Sphere:
				return Vec3(radius);
			case ShapeKind::Mesh:
				return Vec3(0.0F);
			}
			return Vec3(0.0F);
		}

		[[nodiscard]] bool operator==(const Shape&) const = default;
	};

	inline const Shape Shape::UNIT{};

	/// what the solver is allowed to do with a body.
	enum class BodyKind : std::uint32_t {
		/// never moves. the world, and everything bolted to it.
		Static = 0,
		/// moves only when something writes its transform.
		Kinematic = 1,
		/// moved by the solver.
		Dynamic = 2,
	};

	inline constexpr std::array BODY_KIND_WORDS{
		std::string_view("static"),
		std::string_view("kinematic"),
		std::string_view("dynamic"),
	};

	/// the spellings a body kind may take, in declaration order.
	[[nodiscard]] constexpr Words body_kind_words() {
		return Words{BODY_KIND_WORDS.data(), BODY_KIND_WORDS.size()};
	}

	/// the kind at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<BodyKind> body_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return BodyKind::Static;
		case 1:
			return BodyKind::Kinematic;
		case 2:
			return BodyKind::Dynamic;
		default:
			return std::nullopt;
		}
	}

	/// where this kind is in the word list.
	[[nodiscard]] constexpr std::uint32_t body_kind_index(BodyKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	/// the word this kind is written as.
	[[nodiscard]] constexpr std::string_view body_kind_word(BodyKind kind) {
		return BODY_KIND_WORDS[body_kind_index(kind)];
	}

	namespace detail {

		/// writes a whole number into a bit mask, if it is one a mask can hold.
		[[nodiscard]] inline bool put_bits(std::uint32_t& mask, const Value& value) {
			const auto* held = std::get_if<std::int64_t>(&value.storage());
			if (held == nullptr || *held < 0 ||
				static_cast<std::uint64_t>(*held) > std::numeric_limits<std::uint32_t>::max()) {
				return false;
			}

			mask = static_cast<std::uint32_t>(*held);
			return true;
		}

		/// the half-extents of the axis-aligned box holding a rotated box.
		/// the absolute value of the rotation matrix applied to the extents.
		[[nodiscard]] inline Vec3 rotated_extents(const Vec3& extents, const Quat& rotation) {
			const Mat3 matrix = colby::core::detail::glam_mat3_from_quat(rotation);
			const Vec3 positive = colby::core::detail::glam_abs(extents);
			return Vec3(colby::core::detail::glam_dot(colby::core::detail::glam_abs(matrix[0]), positive),
						colby::core::detail::glam_dot(colby::core::detail::glam_abs(matrix[1]), positive),
						colby::core::detail::glam_dot(colby::core::detail::glam_abs(matrix[2]), positive));
		}

	} // namespace detail

	/// one body: a shape, where it is, how it is moving, and what its surface
	/// is like. everything a solver needs and nothing it does not.
	struct Body {
		BodyKind kind = BodyKind::Static;
		Shape shape;
		Transform transform;
		Vec3 velocity = Vec3(0.0F);
		Vec3 angular = Vec3(0.0F);
		float mass = 1.0F;
		float restitution = 0.2F;
		float friction = 0.5F;
		bool sensor = false;
		Layers layers;
		bool weightless = false;
		bool sleeping = false;
		EntityId entity;
		Vec3 force = Vec3(0.0F);
		Vec3 torque = Vec3(0.0F);
		net::PeerId owner = net::PeerId::NONE;
		Water water;

		/// how much a body grips unless it says otherwise.
		static constexpr float FRICTION = 0.5F;
		/// how heavy a body is unless it says otherwise.
		static constexpr float MASS = 1.0F;
		/// how bouncy a body is unless it says otherwise.
		static constexpr float RESTITUTION = 0.2F;

		/// a body of a shape, at a transform, driving nothing. named `create`
		/// rather than rust's `new`, which is a c++ keyword.
		[[nodiscard]] static Body create(BodyKind kind, const Shape& shape, const Transform& transform) {
			Body held;
			held.kind = kind;
			held.shape = shape;
			held.transform = transform;
			return held;
		}

		/// a body the solver moves.
		[[nodiscard]] static Body dynamic(const Shape& shape, const Transform& transform, float mass) {
			Body held = create(BodyKind::Dynamic, shape, transform);
			held.mass = mass;
			return held;
		}

		/// the same body, thrown.
		[[nodiscard]] Body moving(const Vec3& velocity, const Vec3& angular) const {
			Body held = *this;
			held.velocity = velocity;
			held.angular = angular;
			return held;
		}

		/// whether the solver integrates this body at all. a mesh is never
		/// movable however it is declared.
		[[nodiscard]] constexpr bool movable() const {
			return kind == BodyKind::Dynamic && shape.kind != ShapeKind::Mesh;
		}

		/// what part one peer plays in this body.
		[[nodiscard]] net::Role role(net::PeerId peer) const {
			return net::role_of(peer, owner);
		}

		/// one over the mass, or zero for anything the solver does not move.
		[[nodiscard]] float inverse_mass() const {
			if (!movable()) {
				return 0.0F;
			}
			return 1.0F / (mass > 0.0F ? mass : MASS);
		}

		/// the same body, driving an entity.
		[[nodiscard]] Body driving(EntityId entity) const {
			Body held = *this;
			held.entity = entity;
			return held;
		}

		/// the same body, with a surface.
		[[nodiscard]] Body surfaced(float restitution, float friction) const {
			Body held = *this;
			held.restitution = restitution;
			held.friction = friction;
			return held;
		}

		/// the same body, noticing rather than pushing.
		[[nodiscard]] Body sensing() const {
			Body held = *this;
			held.sensor = true;
			return held;
		}

		/// the same body, on other layers.
		[[nodiscard]] Body layered(Layers layers) const {
			Body held = *this;
			held.layers = layers;
			return held;
		}

		/// whether this body pushes what it overlaps. water answers no as
		/// surely as a sensor does.
		[[nodiscard]] constexpr bool solid() const {
			return !sensor && !water.is_wet();
		}

		/// whether a point is inside this body's shape, exactly rather than
		/// against its axis-aligned bounds. a mesh has no inside.
		[[nodiscard]] bool holds(const Vec3& point) const {
			const Vec3 local = colby::core::detail::glam_quat_mul_vec3(
				colby::core::detail::glam_quat_inverse(transform.rotation), point - transform.position);

			switch (shape.kind) {
			case ShapeKind::Box: {
				const Vec3 reaches =
					colby::core::detail::glam_abs(shape.extents) * colby::core::detail::glam_abs(transform.scale);
				const Vec3 positive = colby::core::detail::glam_abs(local);
				return positive.x <= reaches.x && positive.y <= reaches.y && positive.z <= reaches.z;
			}
			case ShapeKind::Sphere: {
				const float reach = std::abs(shape.radius) * colby::core::detail::glam_max_element(
																 colby::core::detail::glam_abs(transform.scale));
				return colby::core::detail::glam_length_squared(local) <= reach * reach;
			}
			case ShapeKind::Mesh:
				return false;
			}
			return false;
		}

		/// the height of the fluid this body holds, if it holds one.
		[[nodiscard]] std::optional<float> surface() const {
			if (!water.is_wet()) {
				return std::nullopt;
			}
			const auto bounded = bounds();
			if (!bounded.has_value()) {
				return std::nullopt;
			}
			return bounded->second.y;
		}

		/// the smallest axis-aligned box in world space that holds this body,
		/// or nothing for a mesh whose size this record does not know.
		[[nodiscard]] std::optional<std::pair<Vec3, Vec3>> bounds() const {
			if (shape.kind == ShapeKind::Mesh) {
				return std::nullopt;
			}

			const Vec3 extents = shape.local_extents() * colby::core::detail::glam_abs(transform.scale);
			const Vec3 spread = detail::rotated_extents(extents, transform.rotation);
			return std::pair{transform.position - spread, transform.position + spread};
		}

		[[nodiscard]] bool operator==(const Body&) const = default;
	};

	/// a body's fields, for an inspector, a reader and a writer. the transform
	/// and the two force accumulators are deliberately not here.
	inline const Field<Body> BODY_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Body, kind, body_kind_words(), body_kind_at, body_kind_index, "kind",
							 "what the solver may do with it"),
		COLBY_ABI_WORD_FIELD(Body, shape.kind, shape_kind_words(), shape_kind_at, shape_kind_index, "shape.kind",
							 "what it is shaped like"),
		COLBY_ABI_FIELD(Body, shape.radius, Kind::Float(), "shape.radius", "the radius of a sphere"),
		COLBY_ABI_FIELD(Body, shape.extents, Kind::Vec3(), "shape.extents", "the half-extents of a box"),
		COLBY_ABI_FIELD(Body, shape.mesh, Kind::Mesh(), "shape.mesh", "the geometry of a mesh shape"),
		COLBY_ABI_FIELD(Body, velocity, Kind::Vec3(), "velocity", "how fast it is moving, in units a second"),
		COLBY_ABI_FIELD(Body, angular, Kind::Vec3(), "angular", "how fast it is turning, in radians a second"),
		COLBY_ABI_FIELD(Body, mass, Kind::Float(), "mass", "how heavy it is; read only for a dynamic body"),
		COLBY_ABI_FIELD(Body, restitution, Kind::Float(), "restitution",
						"how much of an impact comes back, zero to one"),
		COLBY_ABI_FIELD(Body, friction, Kind::Float(), "friction", "how hard it is to slide along"),
		COLBY_ABI_FIELD(Body, sensor, Kind::Bool(), "sensor", "whether it notices what it overlaps instead of pushing"),
		COLBY_ABI_FIELD(Body, weightless, Kind::Bool(), "weightless", "whether gravity leaves it alone"),
		COLBY_ABI_FIELD(Body, sleeping, Kind::Bool(), "sleeping",
						"whether the solver has stopped it; clear to wake it"),
		Field<Body>{
			"layers.layer",
			"the layers it is on, one bit each",
			Kind::Int(),
			[](const Body& body) -> Value { return Value::Int(static_cast<std::int64_t>(body.layers.layer)); },
			[](Body& body, Value value) -> bool { return detail::put_bits(body.layers.layer, value); },
		},
		Field<Body>{
			"layers.mask",
			"the layers it interacts with, one bit each",
			Kind::Int(),
			[](const Body& body) -> Value { return Value::Int(static_cast<std::int64_t>(body.layers.mask)); },
			[](Body& body, Value value) -> bool { return detail::put_bits(body.layers.mask, value); },
		},
		COLBY_ABI_FIELD(Body, entity, Kind::Entity(), "entity", "the entity it drives, or none"),
		COLBY_ABI_WORD_FIELD(Body, water.kind, water_kind_words(), water_kind_at, water_kind_index, "water.kind",
							 "what fluid fills it, or none"),
		COLBY_ABI_FIELD(Body, water.density, Kind::Float(), "water.density",
						"how heavy the fluid is, in mass per cubic unit"),
		COLBY_ABI_FIELD(Body, water.damp, Kind::Float(), "water.damp", "how hard the fluid stops something bobbing"),
		COLBY_ABI_FIELD(Body, water.linear_drag, Kind::Float(), "water.linear_drag",
						"how hard the fluid resists being moved through"),
		COLBY_ABI_FIELD(Body, water.angular_drag, Kind::Float(), "water.angular_drag",
						"how hard the fluid resists being turned in"),
		COLBY_ABI_FIELD(Body, water.flow, Kind::Vec3(), "water.flow", "which way the fluid runs, in units a second"),
	};

	/// how many bodies a step will report starting or stopping touching.
	inline constexpr std::size_t MAX_TOUCHES = 256;

	/// what happened between two bodies.
	enum class TouchKind : std::uint32_t {
		/// they were not touching last step and are now.
		Began = 0,
		/// they were touching last step and are not now.
		Ended = 1,
	};

	/// one thing that happened between two bodies during a step.
	struct Touch {
		BodyId first;
		BodyId second;
		TouchKind kind = TouchKind::Began;
		Vec3 point = Vec3(0.0F);
		Vec3 normal = Vec3(0.0F);

		/// whether this names a body, in either position.
		[[nodiscard]] bool names(BodyId body) const {
			return first == body || second == body;
		}

		/// the other body of the pair, given one of them.
		[[nodiscard]] BodyId other(BodyId body) const {
			if (first == body) {
				return second;
			}
			if (second == body) {
				return first;
			}
			return BodyId::NONE;
		}

		[[nodiscard]] bool operator==(const Touch&) const = default;
	};

	/// how many sensor overlaps a step will report.
	inline constexpr std::size_t MAX_OVERLAPS = 256;

	/// one body inside one sensor, for the whole of a step.
	struct Overlap {
		BodyId sensor;
		BodyId body;

		[[nodiscard]] bool operator==(const Overlap&) const = default;
	};

	/// one entry of a body restore description. named unlike the entity
	/// table's RestoreEntry because both types live in the flat abi namespace.
	struct BodyRestoreEntry {
		std::size_t slot = 0;
		Body body;
	};

	/// one living body yielded by Bodies::iter.
	struct BodyEntry {
		BodyId id;
		const Body* body;
	};

	/// the host's body table. generational slots, bounded growth, no solver
	/// state hidden beside the authoritative records.
	class Bodies {
	public:
		Bodies() = default;

		/// what started and stopped touching during this step.
		[[nodiscard]] std::span<const Touch> touches() const {
			return touches_;
		}

		/// notes that two bodies started or stopped touching, dropping extras
		/// past MAX_TOUCHES.
		COLBY_CORE_API void touched(const Touch& touch);

		/// pushes on a body through its middle.
		COLBY_CORE_API bool apply_force(BodyId id, const Vec3& force);

		/// pushes on a body somewhere other than its middle.
		COLBY_CORE_API bool apply_force_at(BodyId id, const Vec3& force, const Vec3& at);

		/// turns a body without pushing it anywhere.
		COLBY_CORE_API bool apply_torque(BodyId id, const Vec3& torque);

		/// forgets what every body was being pushed by.
		COLBY_CORE_API void forget_forces();

		/// forgets the touches of the step that just ended.
		void end_step() {
			touches_.clear();
		}

		/// every raw sensor overlap, including any whose body died mid-step.
		[[nodiscard]] std::span<const Overlap> overlaps() const {
			return overlaps_;
		}

		/// what is inside one sensor, skipping anything that has since died.
		[[nodiscard]] COLBY_CORE_API std::vector<BodyId> inside(BodyId sensor) const;

		/// notes that a body is inside a sensor, dropping extras past
		/// MAX_OVERLAPS.
		COLBY_CORE_API void overlapped(const Overlap& overlap);

		/// what fluid is at a point, and which body holds it. a point in two
		/// fluids answers with the one whose surface is highest.
		[[nodiscard]] COLBY_CORE_API std::optional<std::pair<BodyId, Water>> fluid_at(const Vec3& point) const;

		/// how much of a standing box is under a fluid's surface, nought to one.
		[[nodiscard]] COLBY_CORE_API float submersion(const Vec3& min, const Vec3& max) const;

		/// forgets every overlap, so the solver can say what is true now.
		void forget_overlaps() {
			overlaps_.clear();
		}

		/// creates a body.
		COLBY_CORE_API BodyId spawn(const Body& body);

		/// destroys a body.
		COLBY_CORE_API bool despawn(BodyId id);

		/// destroys everything.
		COLBY_CORE_API void clear();

		/// whether a handle refers to a living body.
		[[nodiscard]] bool alive(BodyId id) const {
			return resolve(id).has_value();
		}

		/// how many bodies exist.
		[[nodiscard]] std::size_t size() const {
			return live_;
		}

		/// whether there are none at all.
		[[nodiscard]] bool is_empty() const {
			return live_ == 0;
		}

		/// how many more bodies can be created.
		[[nodiscard]] std::size_t capacity_left() const {
			return MAX_BODIES - alive_.size() + free_.size();
		}

		/// a body, or null when the handle is stale.
		[[nodiscard]] const Body* get(BodyId id) const {
			const auto slot = resolve(id);
			return slot.has_value() ? &bodies_[*slot] : nullptr;
		}

		/// a body to change, or null when the handle is stale.
		[[nodiscard]] Body* get_mut(BodyId id) {
			const auto slot = resolve(id);
			return slot.has_value() ? &bodies_[*slot] : nullptr;
		}

		/// what a body is called, or the empty string.
		[[nodiscard]] std::string_view name(BodyId id) const {
			const auto slot = resolve(id);
			return slot.has_value() ? names_.at(*slot) : std::string_view{};
		}

		/// names a body, cutting anything past MAX_NAME.
		COLBY_CORE_API bool set_name(BodyId id, std::string_view name);

		/// every living body, with its handle.
		[[nodiscard]] COLBY_CORE_API std::vector<BodyEntry> iter() const;

		/// rebuilds the whole table from a description, slot for slot.
		COLBY_CORE_API std::vector<BodyId> restore(std::span<const std::uint32_t> generations,
												   std::span<const BodyRestoreEntry> entries);

		/// puts one body into a named slot of a table that is already in use.
		COLBY_CORE_API BodyId graft(std::size_t slot, std::uint32_t generation, const Body& body);

		/// who is in one slot, if anybody.
		[[nodiscard]] BodyId at(std::size_t slot) const {
			if (slot >= alive_.size() || !alive_[slot]) {
				return BodyId::NONE;
			}
			return BodyId::at(static_cast<std::uint32_t>(slot), generation(slot));
		}

		/// the generation living in a slot, whether or not it is occupied.
		[[nodiscard]] std::uint32_t generation(std::size_t slot) const {
			return slot < generations_.size() ? generations_[slot] : 0;
		}

		/// how many slots the table has ever handed out.
		[[nodiscard]] std::size_t slots() const {
			return bodies_.size();
		}

	private:
		[[nodiscard]] COLBY_CORE_API std::optional<std::size_t> resolve(BodyId id) const;
		[[nodiscard]] std::optional<std::size_t> take_slot();
		BodyId put(std::size_t slot, const Body& body);

		std::vector<Body> bodies_;
		Names names_;
		std::vector<std::uint32_t> generations_;
		std::vector<bool> alive_;
		std::vector<std::uint32_t> free_;
		std::size_t live_ = 0;
		std::vector<Touch> touches_;
		std::vector<Overlap> overlaps_;
	};

	/// what to ask the world about: a start, an end, an optional box to sweep
	/// along it, and the handles to pretend are not there.
	class TraceInfo {
	public:
		/// a ray between two points.
		[[nodiscard]] static TraceInfo ray(const Vec3& start, const Vec3& end) {
			TraceInfo held;
			held.start = start;
			held.end = end;
			return held;
		}

		/// a ray from a point, in a direction, for a distance. the direction is
		/// normalized here.
		[[nodiscard]] static TraceInfo along(const Vec3& origin, const Vec3& direction, float distance) {
			const Vec3 normalized = colby::core::detail::glam_normalize_or(direction, Vec3(0.0F));
			return ray(origin, origin + normalized * distance);
		}

		/// a box swept between two points. the box stays axis-aligned.
		[[nodiscard]] static TraceInfo swept(const Vec3& start, const Vec3& end, const Vec3& extents) {
			TraceInfo held;
			held.start = start;
			held.end = end;
			held.is_box = true;
			held.extents = extents;
			return held;
		}

		/// the same trace, on other layers.
		[[nodiscard]] TraceInfo layered(Layers layers) const {
			TraceInfo held = *this;
			held.layers = layers;
			return held;
		}

		/// the same trace, blind to one more body. extras past MAX_IGNORED are
		/// dropped rather than overflowing the fixed array.
		[[nodiscard]] TraceInfo ignoring(BodyId body) const {
			TraceInfo held = *this;
			if (held.ignored_count_ < MAX_IGNORED) {
				held.ignore_[static_cast<std::size_t>(held.ignored_count_)] = body;
				if (held.ignored_count_ != std::numeric_limits<std::uint32_t>::max()) {
					++held.ignored_count_;
				}
			}
			return held;
		}

		/// the bodies this trace is blind to.
		[[nodiscard]] std::span<const BodyId> ignored() const {
			const std::size_t count = std::min<std::size_t>(ignored_count_, MAX_IGNORED);
			return std::span<const BodyId>(ignore_.data(), count);
		}

		/// whether this trace is blind to a body.
		[[nodiscard]] bool ignores(BodyId body) const {
			const auto ignored = this->ignored();
			return std::find(ignored.begin(), ignored.end(), body) != ignored.end();
		}

		/// how far the trace reaches.
		[[nodiscard]] float distance() const {
			return colby::core::detail::glam_distance(start, end);
		}

		Vec3 start = Vec3(0.0F);
		Vec3 end = Vec3(0.0F);
		bool is_box = false;
		Vec3 extents = Vec3(0.0F);
		Layers layers = Layers::ALL;

		// public because this is a repr(c) trace record: every non-static data
		// member needs one access level for the type to be standard-layout. the
		// trailing underscores mark what only the builders should write.
		std::array<BodyId, MAX_IGNORED> ignore_{};
		std::uint32_t ignored_count_ = 0;
	};

	/// what the world said.
	struct TraceResult {
		bool hit = false;
		Vec3 start = Vec3(0.0F);
		Vec3 end = Vec3(0.0F);
		float fraction = 1.0F;
		Vec3 normal = Vec3(0.0F);
		bool started_solid = false;
		bool ended_solid = false;
		BodyId body;
		EntityId entity;

		/// a trace that hit nothing, having gone the whole way.
		[[nodiscard]] static TraceResult miss(const Vec3& start, const Vec3& end) {
			TraceResult held;
			held.start = start;
			held.end = end;
			return held;
		}

		[[nodiscard]] bool operator==(const TraceResult&) const = default;
	};

	class Bodies;

	/// one entry point of Physics. context is the host pointer installed with
	/// it; bodies and info are live for the duration of the call.
	using TraceFn = TraceResult (*)(void* context, const Bodies* bodies, const TraceInfo* info);

	/// reports a clean miss. what Physics::STUB is made of.
	[[nodiscard]] inline TraceResult physics_trace_nothing(void*, const Bodies*, const TraceInfo* info) {
		return TraceResult::miss(info->start, info->end);
	}

	/// the queries the host answers, as a table the game calls through.
	class Physics {
	public:
		/// a table that reports a miss for everything.
		static const Physics STUB;

		Physics() = default;

		/// a table over a host's solver. named `create` rather than rust's
		/// `new`, which is a c++ keyword.
		[[nodiscard]] static constexpr Physics create(void* context, TraceFn ray, TraceFn shape) {
			return Physics(context, ray, shape);
		}

		/// traces a ray.
		[[nodiscard]] TraceResult cast_ray(const Bodies& bodies, const TraceInfo& info) const {
			return ray_(context_, &bodies, &info);
		}

		/// sweeps a box.
		[[nodiscard]] TraceResult cast_shape(const Bodies& bodies, const TraceInfo& info) const {
			return shape_(context_, &bodies, &info);
		}

	private:
		constexpr Physics(void* context, TraceFn ray, TraceFn shape): context_(context), ray_(ray), shape_(shape) { }

		void* context_ = nullptr;
		TraceFn ray_ = physics_trace_nothing;
		TraceFn shape_ = physics_trace_nothing;
	};

	inline const Physics Physics::STUB = Physics::create(nullptr, physics_trace_nothing, physics_trace_nothing);

	static_assert(std::is_standard_layout_v<TraceInfo> && std::is_trivially_copyable_v<TraceInfo>);
	static_assert(std::is_standard_layout_v<TraceResult> && std::is_trivially_copyable_v<TraceResult>);
	static_assert(std::is_standard_layout_v<Physics> && std::is_trivially_copyable_v<Physics>);
	static_assert(sizeof(Layers) == 8 && sizeof(Shape) == 24 && sizeof(Touch) == 44 && sizeof(Overlap) == 16);
	static_assert(sizeof(TraceInfo) == 116 && sizeof(TraceResult) == 64);
	static_assert(sizeof(Physics) == sizeof(void*) * 3, "a context and two function pointers, nothing else");
	static_assert(sizeof(BodyId) == sizeof(std::uint64_t), "two words, like an EntityId");

} // namespace colby::core::abi
