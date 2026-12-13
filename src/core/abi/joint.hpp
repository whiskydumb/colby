#pragma once

// joints: the ways two bodies can be told to stay near each other.
//
// shaped exactly like the body table: plain data in the host, a bounded
// table, generational handles, and no knowledge of a solver anywhere in it.
// anchors are held in each body's own space, not in the world.

#include "core/abi/field.hpp"
#include "core/abi/handles.hpp"
#include "core/abi/names.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	/// how many joints can exist at once.
	inline constexpr std::size_t MAX_JOINTS = 1024;

	/// what a joint does to the two bodies it holds. declaration order is the
	/// order a scene file writes them in.
	enum class JointKind : std::uint32_t {
		/// stops them getting further apart than length, and never pushes.
		Rope = 0,
		/// holds them exactly where they were relative to each other.
		Weld = 1,
		/// holds the anchors together and lets them turn about one axis.
		Axis = 2,
		/// holds the anchors together and lets them turn any way at all.
		Ball = 3,
	};

	inline constexpr std::array JOINT_KIND_WORDS{
		std::string_view("rope"),
		std::string_view("weld"),
		std::string_view("axis"),
		std::string_view("ball"),
	};

	/// the spellings a joint kind may take, in declaration order.
	[[nodiscard]] constexpr Words joint_kind_words() {
		return Words{JOINT_KIND_WORDS.data(), JOINT_KIND_WORDS.size()};
	}

	/// the kind at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<JointKind> joint_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return JointKind::Rope;
		case 1:
			return JointKind::Weld;
		case 2:
			return JointKind::Axis;
		case 3:
			return JointKind::Ball;
		default:
			return std::nullopt;
		}
	}

	/// where this kind is in the word list.
	[[nodiscard]] constexpr std::uint32_t joint_kind_index(JointKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	/// the word this kind is written as.
	[[nodiscard]] constexpr std::string_view joint_kind_word(JointKind kind) {
		return JOINT_KIND_WORDS[joint_kind_index(kind)];
	}

	/// one joint.
	struct Joint {
		JointKind kind = JointKind::Rope;
		BodyId first;
		BodyId second;
		Vec3 first_anchor = Vec3(0.0F);
		Vec3 second_anchor = Vec3(0.0F);
		Vec3 axis = Vec3(0.0F, 1.0F, 0.0F);
		float length = 0.0F;
		Quat rest = Quat(1.0F, 0.0F, 0.0F, 0.0F);
		float stiffness = 0.0F;
		float damping = 1.0F;
		float max_impulse = 0.0F;
		float max_torque = 0.0F;
		bool collide = false;

		/// how quickly a spring settles unless it says otherwise.
		static constexpr float DAMPING = 1.0F;
		/// how much a joint may spend unless it says otherwise: zero is no ceiling.
		static constexpr float NO_CEILING = 0.0F;
		/// how stiff a joint is unless it says otherwise: zero is rigid.
		static constexpr float RIGID = 0.0F;

		/// a joint of a kind, between two bodies. named `create` rather than
		/// rust's `new`, which is a c++ keyword.
		[[nodiscard]] static Joint create(JointKind kind, BodyId first, BodyId second,
										  const std::pair<Vec3, Vec3>& anchors) {
			Joint held;
			held.kind = kind;
			held.first = first;
			held.second = second;
			held.first_anchor = anchors.first;
			held.second_anchor = anchors.second;
			return held;
		}

		/// a hinge between two bodies. named `axis_of` because `axis` is also
		/// the field and c++ does not separate the two spellings.
		[[nodiscard]] static Joint axis_of(BodyId first, BodyId second, const std::pair<Vec3, Vec3>& anchors,
										   const Vec3& axis) {
			Joint held = create(JointKind::Axis, first, second, anchors);
			held.axis = axis;
			return held;
		}

		/// a ball and socket between two bodies.
		[[nodiscard]] static Joint ball(BodyId first, BodyId second, const std::pair<Vec3, Vec3>& anchors) {
			return create(JointKind::Ball, first, second, anchors);
		}

		/// a rope between two bodies.
		[[nodiscard]] static Joint rope(BodyId first, BodyId second, const std::pair<Vec3, Vec3>& anchors,
										float length) {
			Joint held = create(JointKind::Rope, first, second, anchors);
			held.length = length;
			return held;
		}

		/// a weld between two bodies.
		[[nodiscard]] static Joint weld(BodyId first, BodyId second, const std::pair<Vec3, Vec3>& anchors) {
			return create(JointKind::Weld, first, second, anchors);
		}

		/// the same joint, held by a spring rather than rigidly.
		[[nodiscard]] Joint sprung(float stiffness, float damping) const {
			Joint held = *this;
			held.stiffness = stiffness;
			held.damping = damping;
			return held;
		}

		/// the same joint, with the two bodies left colliding with each other.
		[[nodiscard]] Joint touching() const {
			Joint held = *this;
			held.collide = true;
			return held;
		}

		/// the same joint, with a limit on what it may spend in one step.
		[[nodiscard]] Joint capped(float max_impulse, float max_torque) const {
			Joint held = *this;
			held.max_impulse = max_impulse;
			held.max_torque = max_torque;
			return held;
		}

		/// how many scalar constraints this joint is.
		[[nodiscard]] constexpr std::size_t constraints() const {
			switch (kind) {
			case JointKind::Rope:
				return 1;
			case JointKind::Weld:
				return 6;
			case JointKind::Axis:
				return 5;
			case JointKind::Ball:
				return 3;
			}
			return 0;
		}

		[[nodiscard]] bool operator==(const Joint&) const = default;
	};

	/// a joint's fields, for an inspector, a reader and a writer.
	inline const Field<Joint> JOINT_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Joint, kind, joint_kind_words(), joint_kind_at, joint_kind_index, "kind",
							 "which of the four it is"),
		COLBY_ABI_FIELD(Joint, first, Kind::Body(), "first", "one of the two bodies it holds"),
		COLBY_ABI_FIELD(Joint, second, Kind::Body(), "second", "the other, or none for a point in the world"),
		COLBY_ABI_FIELD(Joint, first_anchor, Kind::Vec3(), "first_anchor",
						"where it attaches on the first, in its space"),
		COLBY_ABI_FIELD(Joint, second_anchor, Kind::Vec3(), "second_anchor",
						"where it attaches on the second, in its space, or in the world if there is none"),
		COLBY_ABI_FIELD(Joint, axis, Kind::Vec3(), "axis", "what a hinge turns about, in the first body's space"),
		COLBY_ABI_FIELD(Joint, length, Kind::Float(), "length", "how far apart a rope lets them get"),
		COLBY_ABI_FIELD(Joint, rest, Kind::Quat(), "rest", "how the two were turned relative to each other when made"),
		COLBY_ABI_FIELD(Joint, stiffness, Kind::Float(), "stiffness",
						"how stiff its spring is, in hertz; zero is rigid"),
		COLBY_ABI_FIELD(Joint, damping, Kind::Float(), "damping",
						"how quickly that spring stops ringing; one is critical"),
		COLBY_ABI_FIELD(Joint, max_impulse, Kind::Float(), "max_impulse",
						"the most it may pull with; zero is no ceiling"),
		COLBY_ABI_FIELD(Joint, max_torque, Kind::Float(), "max_torque",
						"the most it may turn with; zero is no ceiling"),
		COLBY_ABI_FIELD(Joint, collide, Kind::Bool(), "collide", "whether the two bodies it holds still collide"),
	};

	/// one entry of a joint restore description.
	struct JointRestoreEntry {
		std::size_t slot = 0;
		Joint joint;
	};

	/// one living joint yielded by Joints::iter.
	struct JointEntry {
		JointId id;
		const Joint* joint;
	};

	/// the host's joint table, with the same storage discipline as Bodies.
	class Joints {
	public:
		Joints() = default;

		/// whether a handle refers to a living joint.
		[[nodiscard]] bool alive(JointId id) const {
			return resolve(id).has_value();
		}

		/// rebuilds the whole table from a description, slot for slot.
		COLBY_CORE_API std::vector<JointId> restore(std::span<const std::uint32_t> generations,
													std::span<const JointRestoreEntry> entries);

		/// puts one joint into a named slot of a table that is already in use.
		COLBY_CORE_API JointId graft(std::size_t slot, std::uint32_t generation, const Joint& joint);

		/// how many slots the table has ever handed out.
		[[nodiscard]] std::size_t slots() const {
			return alive_.size();
		}

		/// which occupant of a slot the table is on.
		[[nodiscard]] std::uint32_t generation(std::size_t slot) const {
			return slot < generations_.size() ? generations_[slot] : 0;
		}

		/// destroys everything.
		COLBY_CORE_API void clear();

		/// breaks a joint.
		COLBY_CORE_API bool despawn(JointId id);

		/// breaks every joint holding a body.
		/// @return how many joints were broken
		COLBY_CORE_API std::size_t forget(BodyId body);

		/// a joint, or null when the handle is stale.
		[[nodiscard]] const Joint* get(JointId id) const {
			const auto slot = resolve(id);
			return slot.has_value() ? &joints_[*slot] : nullptr;
		}

		/// a joint to change, or null when the handle is stale.
		[[nodiscard]] Joint* get_mut(JointId id) {
			const auto slot = resolve(id);
			return slot.has_value() ? &joints_[*slot] : nullptr;
		}

		/// what a joint is called, or the empty string.
		[[nodiscard]] std::string_view name(JointId id) const {
			const auto slot = resolve(id);
			return slot.has_value() ? names_.at(*slot) : std::string_view{};
		}

		/// names a joint, cutting anything past MAX_NAME.
		COLBY_CORE_API bool set_name(JointId id, std::string_view name);

		/// whether there are none at all.
		[[nodiscard]] bool is_empty() const {
			return live_ == 0;
		}

		/// every living joint, with its handle.
		[[nodiscard]] COLBY_CORE_API std::vector<JointEntry> iter() const;

		/// how many joints exist.
		[[nodiscard]] std::size_t size() const {
			return live_;
		}

		/// creates a joint.
		COLBY_CORE_API JointId spawn(const Joint& joint);

	private:
		JointId put(std::size_t slot, const Joint& joint);
		[[nodiscard]] COLBY_CORE_API std::optional<std::size_t> resolve(JointId id) const;
		[[nodiscard]] std::optional<std::size_t> take_slot();

		std::vector<Joint> joints_;
		Names names_;
		std::vector<std::uint32_t> generations_;
		std::vector<bool> alive_;
		std::vector<std::uint32_t> free_;
		std::size_t live_ = 0;
	};

} // namespace colby::core::abi
