#pragma once

// the small identity and command half of the networking vocabulary. the ring
// of per-peer input is deferred with the transport itself.

#include "core/math.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace colby::core::abi::net {

	/// a generational handle to one endpoint of a conversation.
	struct PeerId {
		std::uint32_t index = 0;
		std::uint32_t generation = 0;

		/// the peer that simulates the world. slot zero at a generation nothing hands out.
		static const PeerId HOST;

		/// nobody. deliberately the zero value, so zeroed memory owns nothing.
		static const PeerId NONE;

		/// which occupant of that slot this names.
		[[nodiscard]] constexpr std::uint32_t generation_of() const {
			return generation;
		}

		/// whether this is the peer that simulates the world.
		[[nodiscard]] constexpr bool is_host() const {
			return index == 0 && generation == std::numeric_limits<std::uint32_t>::max();
		}

		/// whether this names anybody at all.
		[[nodiscard]] constexpr bool is_some() const {
			return generation != 0;
		}

		/// the slot this addresses, whatever peer sits there now.
		[[nodiscard]] constexpr std::size_t slot() const {
			return index;
		}

		/// the peer at a slot, as the table that hands them out sees it.
		[[nodiscard]] static constexpr PeerId at(std::uint32_t index, std::uint32_t generation) {
			return PeerId{index, generation};
		}

		[[nodiscard]] bool operator==(const PeerId&) const = default;
	};

	/// what part this process plays in one thing, worked out from two peers
	/// rather than stored anywhere.
	enum class Role : std::uint32_t {
		/// this process is told where it went.
		SimulatedProxy = 0,
		/// this process works out where it goes and expects to be corrected.
		AutonomousProxy = 1,
		/// this process decides where it goes, and everybody else is told.
		Authority = 2,
	};

	/// whether a thing in this role is worked out here rather than reported here.
	[[nodiscard]] constexpr bool role_local(Role role) {
		return role == Role::AutonomousProxy || role == Role::Authority;
	}

	/// the part one peer plays in a thing another peer owns.
	[[nodiscard]] constexpr Role role_of(PeerId peer, PeerId owner) {
		if (peer.is_host()) {
			return Role::Authority;
		}
		if (peer.is_some() && peer == owner) {
			return Role::AutonomousProxy;
		}
		return Role::SimulatedProxy;
	}

	/// one step of input as it crosses the wire.
	struct Command {
		/// which step the client believed the world was on when it made this.
		std::uint64_t step = 0;
		/// which command of this peer's this is, counting from one.
		std::uint32_t number = 0;
		/// what was held down, in whatever bits the game gave meaning to.
		std::uint32_t buttons = 0;
		/// which way the person was looking about the vertical, in radians.
		float yaw = 0.0F;
		/// and how far up or down, in radians.
		float pitch = 0.0F;

		/// whether this names a command at all.
		[[nodiscard]] constexpr bool is_some() const {
			return number != 0U;
		}

		[[nodiscard]] bool operator==(const Command&) const = default;
	};

	static_assert(sizeof(Command) == 24, "a command is twenty-four bytes and no more");
	static_assert(alignof(Command) == 8, "a command is aligned like the step it starts with");

	/// a ray from a point, along a direction.
	struct Aim {
		float origin[3] = {};
		float direction[3] = {};

		/// nobody was pointing. deliberately the zero value.
		static const Aim NONE;

		Aim() = default;

		/// a ray from a point, along a direction normalized here.
		Aim(const Vec3& start, const Vec3& forward) {
			const Vec3 normalized = colby::core::detail::glam_normalize_or(forward, Vec3(0.0F));
			origin[0] = start.x;
			origin[1] = start.y;
			origin[2] = start.z;
			direction[0] = normalized.x;
			direction[1] = normalized.y;
			direction[2] = normalized.z;
		}

		/// whether this points anywhere at all.
		[[nodiscard]] bool is_some() const {
			const Vec3 held = this->forward();
			return colby::core::detail::glam_dot(held, held) > 0.0F;
		}

		/// where the ray begins.
		[[nodiscard]] Vec3 start() const {
			return {origin[0], origin[1], origin[2]};
		}

		/// which way it goes.
		[[nodiscard]] Vec3 forward() const {
			return {direction[0], direction[1], direction[2]};
		}

		[[nodiscard]] bool operator==(const Aim&) const = default;
	};

	inline const Aim Aim::NONE{};

	inline constexpr PeerId PeerId::HOST{0, std::numeric_limits<std::uint32_t>::max()};
	inline constexpr PeerId PeerId::NONE{0, 0};

} // namespace colby::core::abi::net
