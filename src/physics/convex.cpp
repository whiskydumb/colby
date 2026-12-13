#include "physics/convex.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace colby::physics::convex {

	namespace {

		using core::detail::glam_abs;
		using core::detail::glam_cross;
		using core::detail::glam_dot;
		using core::detail::glam_length_squared;
		using core::detail::glam_lerp;
		using core::detail::glam_mat3_from_quat;
		using core::detail::glam_midpoint;
		using core::detail::glam_normalize_or;
		using core::detail::glam_normalized;
		using core::detail::rust_clamp;
		using core::detail::rust_max;
		using core::detail::rust_min;
		using core::detail::rust_mul_add;

		constexpr std::size_t CORNERS = 8;

		constexpr std::array<std::tuple<std::size_t, float, std::array<std::size_t, FACE_POINTS>>, MAX_FACES> BOX_FACES{
			{
				{0, 1.0F, {1, 3, 7, 5}},
				{0, -1.0F, {0, 4, 6, 2}},
				{1, 1.0F, {2, 6, 7, 3}},
				{1, -1.0F, {0, 1, 5, 4}},
				{2, 1.0F, {4, 5, 7, 6}},
				{2, -1.0F, {0, 2, 3, 1}},
			},
		};

		struct Corner {
			Vec3 point = Vec3(0.0F);
			std::uint32_t id = 0;
		};

		// NOLINTNEXTLINE(performance-enum-size) transcribed layout; fidelity beats packing.
		enum class Source {
			first,
			second,
			edges,
		};

		struct Separation {
			Vec3 normal = Vec3(0.0F);
			float depth = 0.0F;
			Source source = Source::first;
			std::size_t one = 0;
			std::size_t other = 0;
		};

		[[nodiscard]] std::pair<std::array<Corner, FACE_POINTS>, std::size_t> polygon(const Hull& hull,
																					  std::size_t index) {
			const Face& face = hull.faces[index];
			std::array<Corner, FACE_POINTS> points{};

			for (std::size_t slot = 0; slot < face.count; ++slot) {
				const std::size_t corner = face.corners[slot];
				points[slot] = {.point = hull.points[corner], .id = static_cast<std::uint32_t>(corner)};
			}

			return {points, face.count};
		}

		[[nodiscard]] bool along_surface(const Hull& hull, const Vec3& axis) {
			return hull.one_sided && std::abs(glam_dot(axis, hull.faces[0].normal)) > 1.0F - 1.0e-3F;
		}

		[[nodiscard]] std::optional<Separation> overlap(const Hull& first, const Hull& second, const Vec3& axis,
														Source source, std::size_t one = 0, std::size_t other = 0) {
			const auto [low_first, high_first] = first.project(axis);
			const auto [low_second, high_second] = second.project(axis);
			const float depth = rust_min(high_first, high_second) - rust_max(low_first, low_second);

			if (depth <= 0.0F) {
				return std::nullopt;
			}

			const Vec3 normal = glam_dot(second.center - first.center, axis) < 0.0F ? -axis : axis;
			return Separation{.normal = normal, .depth = depth, .source = source, .one = one, .other = other};
		}

		[[nodiscard]] std::optional<Separation> plane(const Hull& surface, const Hull& solid, float facing,
													  Source source) {
			const Vec3 normal = surface.faces[0].normal;
			const float offset = glam_dot(surface.points[0], normal);
			const auto [low, high] = solid.project(normal);
			static_cast<void>(high);
			const float depth = offset - low;

			if (depth <= 0.0F) {
				return std::nullopt;
			}

			return Separation{.normal = normal * facing, .depth = depth, .source = source};
		}

		[[nodiscard]] std::optional<Separation> keep(const std::optional<Separation>& best,
													 const Separation& candidate) {
			if (best && best->depth <= candidate.depth) {
				return best;
			}
			return candidate;
		}

		[[nodiscard]] std::optional<Separation> sat(const Hull& first, const Hull& second) {
			std::optional<Separation> best;

			if (first.one_sided) {
				const auto candidate = plane(first, second, 1.0F, Source::first);
				if (!candidate) {
					return std::nullopt;
				}
				best = keep(best, *candidate);
			}

			if (second.one_sided) {
				const auto candidate = plane(second, first, -1.0F, Source::second);
				if (!candidate) {
					return std::nullopt;
				}
				best = keep(best, *candidate);
			}

			for (std::size_t index = 0; index < first.face_count; ++index) {
				const Vec3 axis = first.faces[index].normal;
				if (first.one_sided || along_surface(second, axis)) {
					continue;
				}
				const auto candidate = overlap(first, second, axis, Source::first);
				if (!candidate) {
					return std::nullopt;
				}
				best = keep(best, *candidate);
			}

			for (std::size_t index = 0; index < second.face_count; ++index) {
				const Vec3 axis = second.faces[index].normal;
				if (second.one_sided || along_surface(first, axis)) {
					continue;
				}
				const auto candidate = overlap(first, second, axis, Source::second);
				if (!candidate) {
					return std::nullopt;
				}
				best = keep(best, *candidate);
			}

			for (std::size_t one = 0; one < first.edge_count; ++one) {
				for (std::size_t other = 0; other < second.edge_count; ++other) {
					const Vec3 crossed = glam_cross(first.edges[one], second.edges[other]);
					if (glam_length_squared(crossed) < EPSILON) {
						continue;
					}
					const Vec3 axis = glam_normalized(crossed);
					if (along_surface(first, axis) || along_surface(second, axis)) {
						continue;
					}
					const auto candidate = overlap(first, second, axis, Source::edges, one, other);
					if (!candidate) {
						return std::nullopt;
					}
					best = keep(best, *candidate);
				}
			}

			if (!best) {
				return std::nullopt;
			}

			if (second.one_sided && glam_dot(first.center - second.points[0], second.faces[0].normal) < 0.0F) {
				return std::nullopt;
			}

			if (first.one_sided && glam_dot(second.center - first.points[0], first.faces[0].normal) < 0.0F) {
				return std::nullopt;
			}

			return best;
		}

		[[nodiscard]] Vec3 closest(const Vec3& from_first, const Vec3& to_first, const Vec3& from_second,
								   const Vec3& to_second) {
			const Vec3 first = to_first - from_first;
			const Vec3 second = to_second - from_second;
			const Vec3 between = from_first - from_second;
			const float along_one = glam_dot(first, first);
			const float shared = glam_dot(first, second);
			const float along_other = glam_dot(second, second);
			const float offset_one = glam_dot(first, between);
			const float offset_other = glam_dot(second, between);
			const float determinant = rust_mul_add(along_one, along_other, -(shared * shared));

			if (std::abs(determinant) < EPSILON) {
				return glam_midpoint(from_first, from_second);
			}

			const float along_first = rust_mul_add(shared, offset_other, -(along_other * offset_one)) / determinant;
			const float along_second = rust_mul_add(along_one, offset_other, -(shared * offset_one)) / determinant;
			const Vec3 on_first = from_first + first * rust_clamp(along_first, 0.0F, 1.0F);
			const Vec3 on_second = from_second + second * rust_clamp(along_second, 0.0F, 1.0F);

			return glam_midpoint(on_first, on_second);
		}

		[[nodiscard]] std::array<Touch, MAX_CONTACTS> crossing(const Hull& first, const Hull& second,
															   const Separation& separation) {
			const auto [from_first, to_first] = first.edge(separation.normal, separation.one);
			const auto [from_second, to_second] = second.edge(-separation.normal, separation.other);
			const Vec3 position = closest(from_first, to_first, from_second, to_second);

			std::array<Touch, MAX_CONTACTS> points{};
			points[0] = {
				.position = position,
				.depth = separation.depth,
				.id = CUT | static_cast<std::uint32_t>((separation.one << 4U) | separation.other),
			};
			return points;
		}

		[[nodiscard]] std::pair<std::array<Corner, FACE_POINTS>, std::size_t>
		cut(const std::array<Corner, FACE_POINTS>& polygon, std::size_t count, const Vec3& normal, float offset,
			std::uint32_t plane) {
			std::array<Corner, FACE_POINTS> kept{};
			std::size_t found = 0;
			const auto push = [&kept](const Corner& corner, std::size_t& found_count) {
				if (found_count < FACE_POINTS) {
					kept[found_count] = corner;
					++found_count;
				}
			};

			for (std::size_t index = 0; index < count; ++index) {
				const Corner from = polygon[index];
				const Corner to = polygon[(index + 1) % count];
				const float near = glam_dot(normal, from.point) - offset;
				const float far = glam_dot(normal, to.point) - offset;

				if (near <= 0.0F) {
					push(from, found);
				}

				if ((near > 0.0F) == (far > 0.0F)) {
					continue;
				}

				const float split = near / (near - far);
				push({.point = glam_lerp(from.point, to.point, split), .id = CUT | (from.id << 4U) | plane}, found);
			}

			return {kept, found};
		}

		[[nodiscard]] std::pair<std::array<Touch, MAX_CONTACTS>, std::size_t>
		clipped(const Hull& reference, const Hull& incident_hull, const Vec3& normal) {
			const std::size_t face = reference.incident(-normal);
			const auto [border, border_count] = polygon(reference, face);
			const std::size_t target = incident_hull.incident(normal);
			auto [clipped_polygon, count] = polygon(incident_hull, target);

			for (std::size_t index = 0; index < border_count; ++index) {
				const Vec3 from = border[index].point;
				const Vec3 to = border[(index + 1) % border_count].point;
				const Vec3 side = glam_normalize_or(glam_cross(to - from, normal), Vec3(0.0F));

				if (side == Vec3(0.0F)) {
					continue;
				}

				const auto [kept, left] =
					cut(clipped_polygon, count, side, glam_dot(side, from), static_cast<std::uint32_t>(index));
				clipped_polygon = kept;
				count = left;

				if (count == 0) {
					return {std::array<Touch, MAX_CONTACTS>(), 0};
				}
			}

			const float plane_offset = glam_dot(normal, border[0].point);
			std::array<Touch, MAX_CONTACTS> points{};
			std::size_t found = 0;

			for (std::size_t index = 0; index < count; ++index) {
				const Corner& corner = clipped_polygon[index];
				const float separation = glam_dot(normal, corner.point) - plane_offset;

				if (separation > 0.0F || found == MAX_CONTACTS) {
					continue;
				}

				points[found] = {.position = corner.point, .depth = -separation, .id = corner.id};
				++found;
			}

			return {points, found};
		}

	} // namespace

	Hull Hull::cuboid(const Transform& transform, const Vec3& extents) {
		const Mat3 rotation = glam_mat3_from_quat(transform.rotation);
		const std::array<Vec3, 3> axes{rotation[0], rotation[1], rotation[2]};
		const Vec3 half = glam_abs(extents) * glam_abs(transform.scale);
		const Vec3 center = transform.position;

		std::array<Vec3, MAX_POINTS> points{};
		for (std::size_t index = 0; index < CORNERS; ++index) {
			const auto sign = [index](std::size_t bit) {
				return (index & (std::size_t{1} << bit)) == 0 ? -1.0F : 1.0F;
			};
			points[index] =
				center + axes[0] * (half.x * sign(0)) + axes[1] * (half.y * sign(1)) + axes[2] * (half.z * sign(2));
		}

		std::array<Face, MAX_FACES> faces{};
		for (std::size_t index = 0; index < BOX_FACES.size(); ++index) {
			const auto& [axis, sign, corners] = BOX_FACES[index];
			faces[index] = {.normal = axes[axis] * sign, .corners = corners, .count = FACE_POINTS};
		}

		Hull hull;
		hull.points = points;
		hull.point_count = CORNERS;
		hull.faces = faces;
		hull.face_count = MAX_FACES;
		hull.edges = axes;
		hull.edge_count = MAX_EDGES;
		hull.center = center;
		hull.one_sided = false;
		return hull;
	}

	std::optional<Hull> Hull::triangle(const std::array<Vec3, 3>& corners) {
		const Vec3 first = corners[0];
		const Vec3 second = corners[1];
		const Vec3 third = corners[2];
		const Vec3 cross = glam_cross(second - first, third - first);

		if (glam_length_squared(cross) < EPSILON) {
			return std::nullopt;
		}

		const Vec3 normal = glam_normalized(cross);
		std::array<Vec3, MAX_POINTS> points{};
		points[0] = first;
		points[1] = second;
		points[2] = third;

		std::array<Face, MAX_FACES> faces{};
		faces[0] = {.normal = normal, .corners = {0, 1, 2, 0}, .count = 3};

		std::array<Vec3, MAX_EDGES> edges{};
		constexpr std::array<std::pair<std::size_t, std::size_t>, 3> corner_edges{{{0, 1}, {1, 2}, {2, 0}}};
		for (std::size_t slot = 0; slot < corner_edges.size(); ++slot) {
			const auto [from, to] = corner_edges[slot];
			edges[slot] = glam_normalize_or(points[to] - points[from], Vec3(1.0F, 0.0F, 0.0F));
		}

		Hull hull;
		hull.points = points;
		hull.point_count = 3;
		hull.faces = faces;
		hull.face_count = 1;
		hull.edges = edges;
		hull.edge_count = MAX_EDGES;
		hull.center = (first + second + third) / 3.0F;
		hull.one_sided = true;
		return hull;
	}

	std::pair<float, float> Hull::project(const Vec3& axis) const {
		float low = std::numeric_limits<float>::infinity();
		float high = -std::numeric_limits<float>::infinity();

		for (std::size_t index = 0; index < point_count; ++index) {
			const float along = glam_dot(points[index], axis);
			low = rust_min(low, along);
			high = rust_max(high, along);
		}

		return {low, high};
	}

	std::size_t Hull::support(const Vec3& axis) const {
		std::size_t best = 0;
		float furthest = -std::numeric_limits<float>::infinity();

		for (std::size_t index = 0; index < point_count; ++index) {
			const float along = glam_dot(points[index], axis);
			if (along > furthest) {
				furthest = along;
				best = index;
			}
		}

		return best;
	}

	std::pair<Vec3, Vec3> Hull::edge(const Vec3& axis, std::size_t direction) const {
		if (one_sided) {
			const std::size_t from = std::min(direction, std::size_t{2});
			const std::size_t to = (from + 1) % 3;
			return {points[from], points[to]};
		}

		const std::size_t corner = support(axis);
		const std::size_t other = corner ^ (std::size_t{1} << std::min(direction, std::size_t{2}));
		return {points[corner], points[other]};
	}

	std::size_t Hull::incident(const Vec3& normal) const {
		std::size_t best = 0;
		float lowest = std::numeric_limits<float>::infinity();

		for (std::size_t index = 0; index < face_count; ++index) {
			const float along = glam_dot(faces[index].normal, normal);
			if (along < lowest) {
				lowest = along;
				best = index;
			}
		}

		return best;
	}

	std::optional<Collision> collide(const Hull& first, const Hull& second) {
		const auto separation = sat(first, second);
		if (!separation) {
			return std::nullopt;
		}

		std::array<Touch, MAX_CONTACTS> points{};
		std::size_t count = 0;
		if (separation->source == Source::edges) {
			points = crossing(first, second, *separation);
			count = 1;
		} else if (separation->source == Source::first) {
			const auto [clipped_points, clipped_count] = clipped(first, second, separation->normal);
			points = clipped_points;
			count = clipped_count;
		} else {
			const auto [clipped_points, clipped_count] = clipped(second, first, -separation->normal);
			points = clipped_points;
			count = clipped_count;
		}

		if (count == 0) {
			return std::nullopt;
		}

		return Collision{.normal = separation->normal, .points = points, .count = count};
	}

} // namespace colby::physics::convex
