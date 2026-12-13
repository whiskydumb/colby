#pragma once

// the narrow phase: which bodies touch, where, and how deeply.

#include "core/abi/physics.hpp"
#include "physics/broad.hpp"
#include "physics/convex.hpp"
#include "physics/query.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace colby::physics::contact {

	using core::Mat3;
	using core::Vec3;
	using core::abi::Bodies;
	using core::abi::Body;
	using core::abi::BodyId;

	inline constexpr std::uint32_t ROUND = 0;
	inline constexpr float SKIN = 1.0e-4F;

	/// one place two bodies touch.
	struct Contact {
		Vec3 position = Vec3(0.0F);
		float depth = 0.0F;
		std::uint32_t id = 0;

		[[nodiscard]] bool operator==(const Contact&) const = default;
	};

	/// everything the solver needs about one touching pair.
	struct Manifold {
		BodyId first;
		BodyId second;
		Vec3 normal = Vec3(0.0F);
		std::array<Contact, convex::MAX_CONTACTS> points{};
		std::size_t count = 0;
		float restitution = 0.0F;
		float friction = 0.0F;
		std::uint32_t shard = 0;

		/// the points that are real.
		[[nodiscard]] std::span<const Contact> real_points() const {
			return std::span<const Contact>(points).first(count);
		}
	};

	/// how the narrow phase reaches baked meshes and joint exclusions without
	/// knowing the simulation type. milestone 2 installs this over Simulation.
	struct MeshAccess {
		const void* context = nullptr;
		const query::Collider* (*collider)(const void*, BodyId) = nullptr;
		bool (*excused)(const void*, BodyId, BodyId) = nullptr;
	};

	/// every pair of bodies that touches, split into solids and sensors.
	void find(const Bodies& bodies, const MeshAccess& meshes, broad::Broad& broad,
			  std::vector<std::pair<std::size_t, std::size_t>>& candidates, std::vector<std::uint32_t>& shards,
			  std::vector<Manifold>& into, std::vector<Manifold>& sensed);

	/// tests one pair and appends whatever it finds.
	void pair(const MeshAccess& meshes, BodyId first_id, const Body& first, BodyId second_id, const Body& second,
			  std::vector<std::uint32_t>& shards, std::vector<Manifold>& into);

	/// tests a box or a ball against every triangle of a collision mesh.
	void mesh(const MeshAccess& meshes, BodyId mesh_id, const Body& mesh_body, BodyId solid_id, const Body& solid,
			  bool leading, std::vector<std::uint32_t>& shards, std::vector<Manifold>& into);

	/// whether a triangle is entirely outside a box.
	[[nodiscard]] bool apart(const std::array<Vec3, 3>& corners, const Vec3& low, const Vec3& high);

	/// tests two bodies neither of which is a mesh.
	[[nodiscard]] std::optional<Manifold> solids(BodyId first_id, const Body& first, BodyId second_id,
												 const Body& second);

	/// turns raw touches into a manifold, dropping the ones too shallow to matter.
	[[nodiscard]] Manifold assemble(BodyId first, BodyId second, const Vec3& normal,
									const std::array<convex::Touch, convex::MAX_CONTACTS>& points, std::size_t count,
									float restitution, float friction);

	/// what a pair of surfaces does between them.
	[[nodiscard]] std::pair<float, float> surface_of(const Body& first, const Body& second);

	/// where a ball is.
	[[nodiscard]] Vec3 center(const Body& body);

	/// how big a ball is in world space.
	[[nodiscard]] float radius(const Body& body);

	/// two balls.
	[[nodiscard]] std::optional<std::pair<Vec3, convex::Touch>> sphere_sphere(const Body& first, const Body& second);

	/// a ball against a box.
	[[nodiscard]] std::optional<std::pair<Vec3, convex::Touch>> sphere_box(const Body& ball, const Body& solid,
																		   bool flipped);

	/// a ball against one triangle.
	[[nodiscard]] std::optional<std::pair<Vec3, convex::Touch>>
	sphere_triangle(const Vec3& middle, float reach, const std::array<Vec3, 3>& corners, const Vec3& face);

	/// the point of a triangle nearest another point.
	[[nodiscard]] Vec3 nearest_on(const Vec3& point, const std::array<Vec3, 3>& corners);

	/// the world-space inverse inertia tensor of a body.
	[[nodiscard]] Mat3 inverse_inertia(const Body& body);

} // namespace colby::physics::contact
