#pragma once

// convex shapes and the separating axis test over a pair of them.

#include "core/abi/entity.hpp"
#include "core/math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace colby::physics::convex {

	using core::Mat3;
	using core::Vec3;
	using core::abi::Transform;

	inline constexpr std::size_t MAX_POINTS = 8;
	inline constexpr std::size_t MAX_FACES = 6;
	inline constexpr std::size_t FACE_POINTS = 4;
	inline constexpr std::size_t MAX_EDGES = 3;
	inline constexpr std::size_t MAX_CONTACTS = 4;
	inline constexpr float EPSILON = 1.0e-6F;
	inline constexpr std::uint32_t CUT = 1U << 8U;

	struct Face {
		Vec3 normal = Vec3(0.0F, 1.0F, 0.0F);
		std::array<std::size_t, FACE_POINTS> corners{};
		std::size_t count = 0;
	};

	/// a convex shape in world space, ready to be tested against another.
	struct Hull {
		std::array<Vec3, MAX_POINTS> points{};
		std::size_t point_count = 0;
		std::array<Face, MAX_FACES> faces{};
		std::size_t face_count = 0;
		std::array<Vec3, MAX_EDGES> edges{};
		std::size_t edge_count = 0;
		Vec3 center = Vec3(0.0F);
		bool one_sided = false;

		/// a box, from a body's transform and the shape's half-extents.
		[[nodiscard]] static Hull cuboid(const Transform& transform, const Vec3& extents);

		/// one triangle, already in world space, or nothing where it is degenerate.
		[[nodiscard]] static std::optional<Hull> triangle(const std::array<Vec3, 3>& corners);

		/// the three corners of a one-sided hull.
		[[nodiscard]] std::array<Vec3, 3> corners() const {
			return {points[0], points[1], points[2]};
		}

		/// which way the hull's first face points.
		[[nodiscard]] Vec3 normal() const {
			return faces[0].normal;
		}

		[[nodiscard]] std::pair<float, float> project(const Vec3& axis) const;
		[[nodiscard]] std::size_t support(const Vec3& axis) const;
		[[nodiscard]] std::pair<Vec3, Vec3> edge(const Vec3& axis, std::size_t direction) const;
		[[nodiscard]] std::size_t incident(const Vec3& normal) const;
	};

	/// one point where two hulls touch.
	struct Touch {
		Vec3 position = Vec3(0.0F);
		float depth = 0.0F;
		std::uint32_t id = 0;

		[[nodiscard]] bool operator==(const Touch&) const = default;
	};

	/// where two hulls touch.
	struct Collision {
		Vec3 normal = Vec3(0.0F);
		std::array<Touch, MAX_CONTACTS> points{};
		std::size_t count = 0;
	};

	/// the separating-axis contact of two hulls, if they touch.
	[[nodiscard]] std::optional<Collision> collide(const Hull& first, const Hull& second);

} // namespace colby::physics::convex
