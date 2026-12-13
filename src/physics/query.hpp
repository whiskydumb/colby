#pragma once

// collision-mesh storage and the bounds transforms the narrow phase needs.
// ray and swept queries are milestone 2; nothing here is a placeholder.

#include "core/abi/physics.hpp"
#include "core/math.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace colby::physics {
	class Simulation;
}

namespace colby::physics::query {

	using core::Mat4;
	using core::Vec3;
	using core::abi::Body;

	/// the smallest world-space axis-aligned box holding a body.
	[[nodiscard]] std::optional<std::pair<Vec3, Vec3>> world_bounds(const Body& body, const class Collider* collider);

	/// a world-space box in a body's own space, made axis-aligned again.
	[[nodiscard]] std::optional<std::pair<Vec3, Vec3>> local_bounds(const Mat4& matrix, const Vec3& low,
																	const Vec3& high);

	inline constexpr std::size_t PER_CELL = 4;
	inline constexpr std::size_t MAX_CELLS = 262144;
	inline constexpr std::uint32_t MAX_AXIS = 256;
	inline constexpr float FLAT = 1.0e-6F;

	/// a body's geometry, baked once and kept in the body's own space.
	class Collider {
	public:
		Collider() = default;

		/// bakes the triangles of a mesh.
		explicit Collider(std::vector<std::array<Vec3, 3>> triangles);

		/// how many triangles this collides with.
		[[nodiscard]] std::size_t count() const {
			return triangles_.size();
		}

		/// every triangle, in the body's own space.
		[[nodiscard]] const std::vector<std::array<Vec3, 3>>& triangles() const {
			return triangles_;
		}

		/// one triangle, by the index candidates handed out.
		[[nodiscard]] std::optional<std::array<Vec3, 3>> triangle(std::uint32_t shard) const;

		/// which triangles could possibly meet a box, in ascending order with no repeats.
		void candidates(const Vec3& low, const Vec3& high, std::vector<std::uint32_t>& into) const;

		/// a segment against the triangles the grid says are near it.
		[[nodiscard]] std::optional<std::pair<float, Vec3>> trace(const Vec3& origin, const Vec3& direction,
																  std::vector<std::uint32_t>& shards) const;

		/// the collider's own-space bounds.
		[[nodiscard]] Vec3 low() const {
			return low_;
		}

		/// the high corner of the collider's own-space bounds.
		[[nodiscard]] Vec3 high() const {
			return high_;
		}

	private:
		std::vector<std::array<Vec3, 3>> triangles_;
		Vec3 low_ = Vec3(0.0F);
		Vec3 high_ = Vec3(0.0F);
		std::array<std::uint32_t, 3> divisions_{1, 1, 1};
		Vec3 scale_ = Vec3(1.0F);
		std::vector<std::uint32_t> starts_;
		std::vector<std::uint32_t> members_;

		void row(std::uint32_t first_x, std::uint32_t last_x, std::uint32_t y, std::uint32_t z,
				 std::vector<std::uint32_t>& into) const;
		[[nodiscard]] std::span<const std::uint32_t> cell(std::size_t at) const;
	};

	/// a whole number out of a float that is already whole and already in range.
	[[nodiscard]] std::uint32_t whole(float value);

	/// a count as a float, through two exact u16 halves as the rust port spells it.
	[[nodiscard]] float fraction(std::size_t count);

	/// the same, for a u32.
	[[nodiscard]] float fraction_of(std::uint32_t count);

	/// traces a ray through every body.
	[[nodiscard]] core::abi::TraceResult ray(const core::abi::Bodies& bodies, const Simulation& simulation,
											 const core::abi::TraceInfo& info);

	/// sweeps an axis-aligned box through every body.
	[[nodiscard]] core::abi::TraceResult swept(const core::abi::Bodies& bodies, const Simulation& simulation,
											   const core::abi::TraceInfo& info);

} // namespace colby::physics::query
