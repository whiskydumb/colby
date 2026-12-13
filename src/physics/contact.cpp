#include "physics/contact.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace colby::physics::contact {

	namespace {

		using core::detail::glam_abs;
		using core::detail::glam_clamp;
		using core::detail::glam_dot;
		using core::detail::glam_length;
		using core::detail::glam_mat3_from_diagonal;
		using core::detail::glam_mat3_from_quat;
		using core::detail::glam_mat3_mul;
		using core::detail::glam_mat3_mul_vec3;
		using core::detail::glam_mat3_transpose;
		using core::detail::glam_mat4_inverse;
		using core::detail::glam_mat4_is_finite;
		using core::detail::glam_mat4_transform_point3;
		using core::detail::glam_max;
		using core::detail::glam_max_element;
		using core::detail::glam_min;
		using core::detail::glam_mul_add;
		using core::detail::glam_normalize_or;
		using core::detail::rust_clamp;
		using core::detail::rust_max;
		using core::detail::rust_mul_add;

		constexpr std::array<Vec3, 3> AXES{
			Vec3(1.0F, 0.0F, 0.0F),
			Vec3(0.0F, 1.0F, 0.0F),
			Vec3(0.0F, 0.0F, 1.0F),
		};

		[[nodiscard]] std::tuple<Vec3, std::array<convex::Touch, convex::MAX_CONTACTS>, std::size_t>
		single(const std::pair<Vec3, convex::Touch>& found) {
			std::array<convex::Touch, convex::MAX_CONTACTS> points{};
			points[0] = found.second;
			return {found.first, points, 1};
		}

		/// tests one triangle against a box or a ball.
		[[nodiscard]] std::optional<std::tuple<Vec3, std::array<convex::Touch, convex::MAX_CONTACTS>, std::size_t>>
		against(const convex::Hull& hull, const Body& solid) {
			if (solid.shape.kind == core::abi::ShapeKind::Sphere) {
				const auto found = sphere_triangle(center(solid), radius(solid), hull.corners(), hull.normal());
				if (!found) {
					return std::nullopt;
				}
				const auto wrapped = single(*found);
				return std::tuple{std::get<0>(wrapped), std::get<1>(wrapped), std::get<2>(wrapped)};
			}

			const auto hit = convex::collide(hull, convex::Hull::cuboid(solid.transform, solid.shape.extents));
			if (!hit) {
				return std::nullopt;
			}
			return std::tuple{hit->normal, hit->points, hit->count};
		}

		[[nodiscard]] Vec3 local_extents(const core::abi::Shape& shape, const core::abi::Transform& transform) {
			return glam_abs(shape.local_extents()) * glam_abs(transform.scale);
		}

	} // namespace

	void find(const Bodies& bodies, const MeshAccess& meshes, broad::Broad& broad,
			  std::vector<std::pair<std::size_t, std::size_t>>& candidates, std::vector<std::uint32_t>& shards,
			  std::vector<Manifold>& into, std::vector<Manifold>& sensed) {
		into.clear();
		sensed.clear();

		struct Handle {
			BodyId id;
			const Body* body;
		};
		std::vector<Handle> handles;
		handles.reserve(bodies.size());
		for (const auto [id, body] : bodies.iter()) {
			handles.push_back({.id = id, .body = body});
		}

		std::vector<std::optional<std::pair<Vec3, Vec3>>> bounds;
		bounds.reserve(handles.size());
		for (const auto& [id, body] : handles) {
			const query::Collider* collider =
				meshes.collider == nullptr ? nullptr : meshes.collider(meshes.context, id);
			bounds.push_back(query::world_bounds(*body, collider));
		}
		broad.sweep(bounds, candidates);

		for (const auto [first_at, second_at] : candidates) {
			if (first_at >= handles.size() || second_at >= handles.size()) {
				continue;
			}
			const BodyId first = handles[first_at].id;
			const Body& one = *handles[first_at].body;
			const BodyId second = handles[second_at].id;
			const Body& other = *handles[second_at].body;

			if (!one.solid() && !other.solid()) {
				continue;
			}
			const bool sensing = !one.solid() || !other.solid();
			if (!sensing && !one.movable() && !other.movable()) {
				continue;
			}
			if (one.sleeping && other.sleeping) {
				continue;
			}
			if (!one.layers.meets(other.layers)) {
				continue;
			}
			if (!sensing && meshes.excused != nullptr && meshes.excused(meshes.context, first, second)) {
				continue;
			}

			pair(meshes, first, one, second, other, shards, sensing ? sensed : into);
		}
	}

	void pair(const MeshAccess& meshes, BodyId first_id, const Body& first, BodyId second_id, const Body& second,
			  std::vector<std::uint32_t>& shards, std::vector<Manifold>& into) {
		const bool first_mesh = first.shape.kind == core::abi::ShapeKind::Mesh;
		const bool second_mesh = second.shape.kind == core::abi::ShapeKind::Mesh;

		if (first_mesh && second_mesh) {
			return;
		}
		if (first_mesh) {
			mesh(meshes, first_id, first, second_id, second, true, shards, into);
			return;
		}
		if (second_mesh) {
			mesh(meshes, second_id, second, first_id, first, false, shards, into);
			return;
		}
		if (const auto found = solids(first_id, first, second_id, second)) {
			into.push_back(*found);
		}
	}

	void mesh(const MeshAccess& meshes, BodyId mesh_id, const Body& mesh_body, BodyId solid_id, const Body& solid,
			  bool leading, std::vector<std::uint32_t>& shards, std::vector<Manifold>& into) {
		if (meshes.collider == nullptr) {
			return;
		}
		const query::Collider* collider = meshes.collider(meshes.context, mesh_id);
		if (collider == nullptr) {
			return;
		}

		const auto bounds = query::world_bounds(solid, nullptr);
		if (!bounds) {
			return;
		}
		const auto [low, high] = *bounds;
		const core::Mat4 matrix = mesh_body.transform.matrix();
		const auto surface = surface_of(mesh_body, solid);
		const auto local = query::local_bounds(matrix, low, high);
		if (!local) {
			return;
		}
		const auto [near, far] = *local;

		collider->candidates(near, far, shards);
		for (const std::uint32_t shard : shards) {
			const auto corners = collider->triangle(shard);
			if (!corners) {
				continue;
			}
			const std::array<Vec3, 3> placed{
				glam_mat4_transform_point3(matrix, (*corners)[0]),
				glam_mat4_transform_point3(matrix, (*corners)[1]),
				glam_mat4_transform_point3(matrix, (*corners)[2]),
			};

			if (apart(placed, low, high)) {
				continue;
			}
			const auto hull = convex::Hull::triangle(placed);
			if (!hull) {
				continue;
			}
			const auto found = against(*hull, solid);
			if (!found) {
				continue;
			}

			const auto& [normal, points, count] = *found;
			BodyId first = leading ? mesh_id : solid_id;
			BodyId second = leading ? solid_id : mesh_id;
			const Vec3 oriented = leading ? normal : -normal;
			Manifold manifold = assemble(first, second, oriented, points, count, surface.first, surface.second);
			manifold.shard = shard;
			into.push_back(manifold);
		}
	}

	bool apart(const std::array<Vec3, 3>& corners, const Vec3& low, const Vec3& high) {
		Vec3 least = corners[0];
		Vec3 most = corners[0];
		for (std::size_t index = 1; index < corners.size(); ++index) {
			least = glam_min(least, corners[index]);
			most = glam_max(most, corners[index]);
		}
		const bool below = most.x < low.x || most.y < low.y || most.z < low.z;
		const bool above = least.x > high.x || least.y > high.y || least.z > high.z;
		return below || above;
	}

	std::optional<Manifold> solids(BodyId first_id, const Body& first, BodyId second_id, const Body& second) {
		const auto surface = surface_of(first, second);
		Vec3 normal;
		std::array<convex::Touch, convex::MAX_CONTACTS> points{};
		std::size_t count = 0;

		if (first.shape.kind == core::abi::ShapeKind::Sphere && second.shape.kind == core::abi::ShapeKind::Sphere) {
			const auto found = sphere_sphere(first, second);
			if (!found) {
				return std::nullopt;
			}
			const auto wrapped = single(*found);
			normal = std::get<0>(wrapped);
			points = std::get<1>(wrapped);
			count = std::get<2>(wrapped);
		} else if (first.shape.kind == core::abi::ShapeKind::Sphere) {
			const auto found = sphere_box(first, second, false);
			if (!found) {
				return std::nullopt;
			}
			const auto wrapped = single(*found);
			normal = std::get<0>(wrapped);
			points = std::get<1>(wrapped);
			count = std::get<2>(wrapped);
		} else if (second.shape.kind == core::abi::ShapeKind::Sphere) {
			const auto found = sphere_box(second, first, true);
			if (!found) {
				return std::nullopt;
			}
			const auto wrapped = single(*found);
			normal = std::get<0>(wrapped);
			points = std::get<1>(wrapped);
			count = std::get<2>(wrapped);
		} else {
			const auto hit = convex::collide(convex::Hull::cuboid(first.transform, first.shape.extents),
											 convex::Hull::cuboid(second.transform, second.shape.extents));
			if (!hit) {
				return std::nullopt;
			}
			normal = hit->normal;
			points = hit->points;
			count = hit->count;
		}

		return assemble(first_id, second_id, normal, points, count, surface.first, surface.second);
	}

	Manifold assemble(BodyId first, BodyId second, const Vec3& normal,
					  const std::array<convex::Touch, convex::MAX_CONTACTS>& points, std::size_t count,
					  float restitution, float friction) {
		std::array<Contact, convex::MAX_CONTACTS> contacts{};
		std::size_t found = 0;

		for (std::size_t index = 0; index < count; ++index) {
			const convex::Touch& touch = points[index];
			if (touch.depth <= SKIN) {
				continue;
			}
			contacts[found] = {.position = touch.position, .depth = touch.depth, .id = touch.id};
			++found;
		}

		return {
			.first = first,
			.second = second,
			.normal = normal,
			.points = contacts,
			.count = found,
			.restitution = restitution,
			.friction = friction,
			.shard = 0,
		};
	}

	std::pair<float, float> surface_of(const Body& first, const Body& second) {
		const float restitution = rust_clamp(rust_max(first.restitution, second.restitution), 0.0F, 1.0F);
		const float friction = std::sqrt(rust_max(first.friction, 0.0F) * rust_max(second.friction, 0.0F));
		return {restitution, friction};
	}

	Vec3 center(const Body& body) {
		return body.transform.position;
	}

	float radius(const Body& body) {
		return std::abs(body.shape.radius) * glam_max_element(glam_abs(body.transform.scale));
	}

	std::optional<std::pair<Vec3, convex::Touch>> sphere_sphere(const Body& first, const Body& second) {
		const Vec3 one = center(first);
		const Vec3 other = center(second);
		const float near = radius(first);
		const float far = radius(second);
		const Vec3 between = other - one;
		const float distance = glam_length(between);

		if (distance >= near + far) {
			return std::nullopt;
		}

		const Vec3 normal = distance > SKIN ? between / distance : Vec3(0.0F, 1.0F, 0.0F);
		const float depth = near + far - distance;
		const float along = rust_mul_add(depth, -0.5F, near);
		return std::pair{
			normal, convex::Touch{.position = glam_mul_add(normal, Vec3(along), one), .depth = depth, .id = ROUND}};
	}

	namespace {

		/// which face of a box a point inside it is nearest to.
		[[nodiscard]] std::pair<std::size_t, float> shallowest(const Vec3& local, const Vec3& extents) {
			std::size_t axis = 0;
			float least = std::numeric_limits<float>::infinity();

			for (std::size_t index = 0; index < 3; ++index) {
				const auto component = static_cast<Vec3::length_type>(index);
				const float depth = extents[component] - std::abs(local[component]);
				if (depth < least) {
					least = depth;
					axis = index;
				}
			}

			return {axis, rust_max(least, 0.0F)};
		}

	} // namespace

	std::optional<std::pair<Vec3, convex::Touch>> sphere_box(const Body& ball, const Body& solid, bool flipped) {
		const core::Mat4 matrix = solid.transform.matrix();
		const core::Mat4 inverse = glam_mat4_inverse(matrix);

		if (!glam_mat4_is_finite(inverse)) {
			return std::nullopt;
		}

		const Vec3 extents = glam_abs(solid.shape.extents);
		const Vec3 local = glam_mat4_transform_point3(inverse, center(ball));
		const Vec3 nearest = glam_clamp(local, -extents, extents);
		const Vec3 world = glam_mat4_transform_point3(matrix, nearest);
		const float reach = radius(ball);
		const Vec3 between = center(ball) - world;
		const float distance = glam_length(between);

		if (distance > SKIN) {
			if (distance >= reach) {
				return std::nullopt;
			}
			const Vec3 direction = between / distance;
			const float depth = reach - distance;
			const convex::Touch touch{.position = world, .depth = depth, .id = ROUND};
			return std::pair{flipped ? direction : -direction, touch};
		}

		const auto [axis, depth] = shallowest(local, extents);
		const float sign = local[static_cast<Vec3::length_type>(axis)] < 0.0F ? -1.0F : 1.0F;
		const Mat3 rotation = glam_mat3_from_quat(solid.transform.rotation);
		const Vec3 direction =
			glam_normalize_or(glam_mat3_mul_vec3(rotation, AXES[axis] * sign), Vec3(0.0F, 1.0F, 0.0F));
		const convex::Touch touch{.position = world, .depth = depth + reach, .id = ROUND};
		return std::pair{flipped ? direction : -direction, touch};
	}

	std::optional<std::pair<Vec3, convex::Touch>>
	sphere_triangle(const Vec3& middle, float reach, const std::array<Vec3, 3>& corners, const Vec3& face) {
		if (glam_dot(middle - corners[0], face) < 0.0F) {
			return std::nullopt;
		}

		const Vec3 nearest = nearest_on(middle, corners);
		const Vec3 between = middle - nearest;
		const float distance = glam_length(between);

		if (distance >= reach) {
			return std::nullopt;
		}

		const Vec3 normal = distance > SKIN ? between / distance : face;
		return std::pair{normal, convex::Touch{.position = nearest, .depth = reach - distance, .id = ROUND}};
	}

	Vec3 nearest_on(const Vec3& point, const std::array<Vec3, 3>& corners) {
		const Vec3 first = corners[0];
		const Vec3 second = corners[1];
		const Vec3 third = corners[2];
		const Vec3 along = second - first;
		const Vec3 across = third - first;
		const Vec3 towards = point - first;

		const float d1 = glam_dot(along, towards);
		const float d2 = glam_dot(across, towards);
		if (d1 <= 0.0F && d2 <= 0.0F) {
			return first;
		}

		const Vec3 towards_second = point - second;
		const float d3 = glam_dot(along, towards_second);
		const float d4 = glam_dot(across, towards_second);
		if (d3 >= 0.0F && d4 <= d3) {
			return second;
		}

		const float edge = rust_mul_add(d1, d4, -(d3 * d2));
		if (edge <= 0.0F && d1 >= 0.0F && d3 <= 0.0F) {
			return first + along * (d1 / (d1 - d3));
		}

		const Vec3 towards_third = point - third;
		const float d5 = glam_dot(along, towards_third);
		const float d6 = glam_dot(across, towards_third);
		if (d6 >= 0.0F && d5 <= d6) {
			return third;
		}

		const float other = rust_mul_add(d5, d2, -(d1 * d6));
		if (other <= 0.0F && d2 >= 0.0F && d6 <= 0.0F) {
			return first + across * (d2 / (d2 - d6));
		}

		const float far = rust_mul_add(d3, d6, -(d5 * d4));
		if (far <= 0.0F && (d4 - d3) >= 0.0F && (d5 - d6) >= 0.0F) {
			return second + (third - second) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
		}

		const float total = far + edge + other;
		const float towards_second_edge = edge / total;
		const float towards_third_edge = other / total;

		return first + along * towards_third_edge + across * towards_second_edge;
	}

	Mat3 inverse_inertia(const Body& body) {
		const float inverse_mass = body.inverse_mass();
		if (inverse_mass <= 0.0F) {
			return {0.0F};
		}

		Vec3 diagonal;
		if (body.shape.kind == core::abi::ShapeKind::Sphere) {
			const float reach = rust_max(radius(body), SKIN);
			diagonal = Vec3(inverse_mass / (0.4F * reach * reach));
		} else {
			const Vec3 full = local_extents(body.shape, body.transform) * 2.0F;
			const Vec3 squared = full * full;
			const float scale = inverse_mass * 12.0F;
			diagonal =
				Vec3(scale / rust_max(squared.y + squared.z, SKIN), scale / rust_max(squared.x + squared.z, SKIN),
					 scale / rust_max(squared.x + squared.y, SKIN));
		}

		const Mat3 rotation = glam_mat3_from_quat(body.transform.rotation);
		return glam_mat3_mul(glam_mat3_mul(rotation, glam_mat3_from_diagonal(diagonal)), glam_mat3_transpose(rotation));
	}

} // namespace colby::physics::contact
