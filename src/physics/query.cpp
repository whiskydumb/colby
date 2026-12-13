#include "physics/query.hpp"

#include "physics/contact.hpp"
#include "physics/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace colby::physics::query {

	namespace {

		using core::detail::glam_mat4_inverse;
		using core::detail::glam_mat4_is_finite;
		using core::detail::glam_mat4_transform_point3;
		using core::detail::glam_max;
		using core::detail::glam_min;

		[[nodiscard]] bool any_less(const Vec3& one, const Vec3& two) {
			return one.x < two.x || one.y < two.y || one.z < two.z;
		}

		[[nodiscard]] bool any_greater(const Vec3& one, const Vec3& two) {
			return one.x > two.x || one.y > two.y || one.z > two.z;
		}

		[[nodiscard]] std::array<std::uint32_t, 3>
		cell_in(const Vec3& point, const Vec3& low, const std::array<std::uint32_t, 3>& divisions, const Vec3& scale) {
			const Vec3 inside = (point - low) * scale;
			std::array<std::uint32_t, 3> cell{};

			for (std::size_t axis = 0; axis < 3; ++axis) {
				const auto component = static_cast<Vec3::length_type>(axis);
				const float along = core::detail::rust_clamp(std::floor(inside[component]), 0.0F, 65535.0F);
				const std::uint32_t last = divisions[axis] == 0 ? 0 : divisions[axis] - 1;
				cell[axis] = std::min(whole(along), last);
			}

			return cell;
		}

		[[nodiscard]] std::size_t place(const std::array<std::uint32_t, 3>& divisions,
										const std::array<std::uint32_t, 3>& cell) {
			const std::uint64_t across = divisions[0];
			const std::uint64_t up = divisions[1];
			const std::uint64_t index = (static_cast<std::uint64_t>(cell[2]) * across * up) +
										(static_cast<std::uint64_t>(cell[1]) * across) + cell[0];
			return index > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ?
					   0 :
					   static_cast<std::size_t>(index);
		}

		[[nodiscard]] std::size_t cells_in(const std::array<std::uint32_t, 3>& divisions) {
			const std::uint64_t count = static_cast<std::uint64_t>(divisions[0]) * divisions[1] * divisions[2];
			if (count == 0 || count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
				return 1;
			}
			return static_cast<std::size_t>(count);
		}

		template <class Visit>
		void spread(const std::array<Vec3, 3>& corners, const Vec3& low, const std::array<std::uint32_t, 3>& divisions,
					const Vec3& scale, const Visit& visit) {
			const Vec3 least = glam_min(glam_min(corners[0], corners[1]), corners[2]);
			const Vec3 most = glam_max(glam_max(corners[0], corners[1]), corners[2]);
			const auto first = cell_in(least, low, divisions, scale);
			const auto last = cell_in(most, low, divisions, scale);

			for (std::uint32_t z = first[2]; z <= last[2]; ++z) {
				for (std::uint32_t y = first[1]; y <= last[1]; ++y) {
					for (std::uint32_t x = first[0]; x <= last[0]; ++x) {
						visit(place(divisions, {x, y, z}));
					}
				}
			}
		}

		[[nodiscard]] std::pair<std::array<std::uint32_t, 3>, Vec3>
		shape_of(const std::vector<std::array<Vec3, 3>>& triangles, const Vec3& low, const Vec3& high) {
			const Vec3 span = glam_max(high - low, Vec3(0.0F));
			const std::size_t wanted = std::clamp(triangles.size() / PER_CELL, std::size_t{1}, MAX_CELLS);
			float volume = 1.0F;
			std::uint32_t axes = 0;

			for (std::size_t axis = 0; axis < 3; ++axis) {
				const auto component = static_cast<Vec3::length_type>(axis);
				if (span[component] > FLAT) {
					volume *= span[component];
					++axes;
				}
			}

			const float edge =
				std::max(axes == 0 ? 1.0F : std::pow(volume / fraction(wanted), 1.0F / static_cast<float>(axes)), FLAT);
			std::array<std::uint32_t, 3> divisions{1, 1, 1};
			Vec3 scale(1.0F);

			for (std::size_t axis = 0; axis < 3; ++axis) {
				const auto component = static_cast<Vec3::length_type>(axis);
				const float along = span[component];
				if (along <= FLAT) {
					continue;
				}
				const std::uint32_t count = std::clamp(whole(std::ceil(along / edge)), std::uint32_t{1}, MAX_AXIS);
				divisions[axis] = count;
				scale[component] = fraction_of(count) / along;
			}

			return {divisions, scale};
		}

	} // namespace

	std::uint32_t whole(float value) {
		std::uint32_t count = 0;
		float left = core::detail::rust_max(value, 0.0F);

		for (std::uint32_t step = 16;; --step) {
			const std::uint32_t stride = std::uint32_t{1} << step;
			const float width = fraction_of(stride);
			if (left >= width) {
				left -= width;
				count += stride;
			}
			if (step == 0) {
				break;
			}
		}

		return count;
	}

	float fraction(std::size_t count) {
		const auto high = static_cast<std::uint16_t>(std::min<std::size_t>(count >> 16U, 65535));
		const auto low = static_cast<std::uint16_t>(std::min<std::size_t>(count & 0xFFFFU, 65535));
		return (static_cast<float>(high) * 65536.0F) + static_cast<float>(low);
	}

	float fraction_of(std::uint32_t count) {
		return fraction(count);
	}

	namespace {

		[[nodiscard]] std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>
		file(const std::vector<std::array<Vec3, 3>>& triangles, const Vec3& low,
			 const std::array<std::uint32_t, 3>& divisions, const Vec3& scale) {
			const std::size_t cells = cells_in(divisions);
			std::vector<std::uint32_t> counts(cells + 1, 0);

			for (const auto& corners : triangles) {
				spread(corners, low, divisions, scale, [&counts](std::size_t at) {
					if (at + 1 < counts.size()) {
						counts[at + 1] += 1;
					}
				});
			}

			for (std::size_t at = 1; at < counts.size(); ++at) {
				counts[at] += counts[at - 1];
			}

			const std::vector<std::uint32_t> starts = counts;
			const std::size_t total = counts.empty() ? 0 : counts.back();
			std::vector<std::uint32_t> members(total, 0);

			for (std::size_t index = 0; index < triangles.size(); ++index) {
				if (index > std::numeric_limits<std::uint32_t>::max()) {
					continue;
				}
				const auto shard = static_cast<std::uint32_t>(index);
				spread(triangles[index], low, divisions, scale, [&counts, &members, shard](std::size_t at) {
					if (at >= counts.size()) {
						return;
					}
					const std::uint32_t free = counts[at];
					if (free < members.size()) {
						members[free] = shard;
						++counts[at];
					}
				});
			}

			return {starts, members};
		}

	} // namespace

	std::optional<std::pair<Vec3, Vec3>> world_bounds(const Body& body, const Collider* collider) {
		if (body.shape.kind != core::abi::ShapeKind::Mesh) {
			return body.bounds();
		}

		if (collider == nullptr) {
			return std::nullopt;
		}

		const Mat4 matrix = body.transform.matrix();
		Vec3 low(std::numeric_limits<float>::infinity());
		Vec3 high(-std::numeric_limits<float>::infinity());

		for (std::uint32_t index = 0; index < 8; ++index) {
			const Vec3 corner((index & 1U) == 0 ? collider->low().x : collider->high().x,
							  (index & 2U) == 0 ? collider->low().y : collider->high().y,
							  (index & 4U) == 0 ? collider->low().z : collider->high().z);
			const Vec3 placed = glam_mat4_transform_point3(matrix, corner);
			low = glam_min(low, placed);
			high = glam_max(high, placed);
		}

		return std::pair{low, high};
	}

	std::optional<std::pair<Vec3, Vec3>> local_bounds(const Mat4& matrix, const Vec3& low, const Vec3& high) {
		const Mat4 inverse = glam_mat4_inverse(matrix);
		if (!glam_mat4_is_finite(inverse)) {
			return std::nullopt;
		}

		Vec3 near(std::numeric_limits<float>::infinity());
		Vec3 far(-std::numeric_limits<float>::infinity());

		for (std::uint32_t index = 0; index < 8; ++index) {
			const Vec3 corner((index & 1U) == 0 ? low.x : high.x, (index & 2U) == 0 ? low.y : high.y,
							  (index & 4U) == 0 ? low.z : high.z);
			const Vec3 placed = glam_mat4_transform_point3(inverse, corner);
			near = glam_min(near, placed);
			far = glam_max(far, placed);
		}

		return std::pair{near, far};
	}

	Collider::Collider(std::vector<std::array<Vec3, 3>> triangles) {
		Vec3 low(std::numeric_limits<float>::infinity());
		Vec3 high(-std::numeric_limits<float>::infinity());

		for (const auto& corners : triangles) {
			for (const Vec3& corner : corners) {
				low = glam_min(low, corner);
				high = glam_max(high, corner);
			}
		}

		if (triangles.empty()) {
			low = Vec3(0.0F);
			high = Vec3(0.0F);
		}

		const auto [divisions, scale] = shape_of(triangles, low, high);
		const auto [starts, members] = file(triangles, low, divisions, scale);

		triangles_ = std::move(triangles);
		low_ = low;
		high_ = high;
		divisions_ = divisions;
		scale_ = scale;
		starts_ = starts;
		members_ = members;
	}

	std::optional<std::array<Vec3, 3>> Collider::triangle(std::uint32_t shard) const {
		if (shard >= triangles_.size()) {
			return std::nullopt;
		}
		return triangles_[shard];
	}

	void Collider::row(std::uint32_t first_x, std::uint32_t last_x, std::uint32_t y, std::uint32_t z,
					   std::vector<std::uint32_t>& into) const {
		for (std::uint32_t x = first_x; x <= last_x; ++x) {
			for (const std::uint32_t shard : cell(place(divisions_, {x, y, z}))) {
				into.push_back(shard);
			}
		}
	}

	std::span<const std::uint32_t> Collider::cell(std::size_t at) const {
		if (at + 1 >= starts_.size()) {
			return {};
		}
		const std::size_t from = starts_[at];
		const std::size_t to = starts_[at + 1];
		if (from > to || to > members_.size()) {
			return {};
		}
		return std::span<const std::uint32_t>(members_).subspan(from, to - from);
	}

	void Collider::candidates(const Vec3& low, const Vec3& high, std::vector<std::uint32_t>& into) const {
		into.clear();

		if (triangles_.empty() || any_greater(low, high_) || any_less(high, low_)) {
			return;
		}

		const auto first = cell_in(low, low_, divisions_, scale_);
		const auto last = cell_in(high, low_, divisions_, scale_);

		for (std::uint32_t z = first[2]; z <= last[2]; ++z) {
			for (std::uint32_t y = first[1]; y <= last[1]; ++y) {
				row(first[0], last[0], y, z, into);
			}
		}

		std::ranges::sort(into);
		into.erase(std::ranges::unique(into).begin(), into.end());
	}

	namespace {

		using core::Mat3;
		using core::detail::glam_abs;
		using core::detail::glam_clamp;
		using core::detail::glam_cross;
		using core::detail::glam_dot;
		using core::detail::glam_length;
		using core::detail::glam_length_squared;
		using core::detail::glam_mat3_from_mat4;
		using core::detail::glam_mat3_inverse;
		using core::detail::glam_mat3_mul_vec3;
		using core::detail::glam_mat3_transpose;
		using core::detail::glam_mat4_transform_point3;
		using core::detail::glam_normalize_or;
		using core::detail::glam_try_normalize;
		using core::detail::rust_clamp;
		using core::detail::rust_max;
		using core::detail::rust_midpoint;
		using core::detail::rust_min;
		using core::detail::rust_mul_add;

		constexpr float EPSILON = 1.0e-6F;
		constexpr float SWEEP_STEP = 0.1F;
		constexpr std::size_t MAX_SWEEP_SAMPLES = 64;
		constexpr std::size_t SWEEP_REFINEMENTS = 8;

		/// what one body did to a trace.
		struct Hit {
			float fraction = 0.0F;
			Vec3 normal = Vec3(0.0F);
			bool started_solid = false;
			bool ended_solid = false;
		};

		/// the box a sweep moves, and where it moves it.
		struct Sweep {
			Vec3 start = Vec3(0.0F);
			Vec3 direction = Vec3(0.0F);
			Vec3 extents = Vec3(0.0F);

			[[nodiscard]] Vec3 at(float fraction) const {
				return start + direction * fraction;
			}
		};

		/// turns a normal to face back along a segment.
		[[nodiscard]] Vec3 against(const Vec3& normal, const Vec3& direction) {
			return glam_dot(normal, direction) > 0.0F ? -normal : normal;
		}

		/// whether a point is inside an axis-aligned box.
		[[nodiscard]] bool contains(const Vec3& point, const Vec3& low, const Vec3& high) {
			return point.x >= low.x && point.y >= low.y && point.z >= low.z && point.x <= high.x && point.y <= high.y &&
				   point.z <= high.z;
		}

		/// both ends of where a segment is inside an axis-aligned box.
		[[nodiscard]] std::optional<std::tuple<float, float, Vec3>> span_of(const Vec3& origin, const Vec3& direction,
																			const Vec3& low, const Vec3& high) {
			float enter = 0.0F;
			float exit = 1.0F;
			std::size_t axis = 0;
			float sign = 0.0F;

			for (std::size_t index = 0; index < 3; ++index) {
				const auto component = static_cast<Vec3::length_type>(index);
				const float start = origin[component];
				const float step = direction[component];
				const float near = low[component];
				const float far = high[component];

				if (std::abs(step) < EPSILON) {
					if (start < near || start > far) {
						return std::nullopt;
					}
					continue;
				}

				const float low_hit = (near - start) / step;
				const float high_hit = (far - start) / step;
				float first = high_hit;
				float second = low_hit;
				float face = 1.0F;
				if (low_hit <= high_hit) {
					first = low_hit;
					second = high_hit;
					face = -1.0F;
				}

				if (first > enter) {
					enter = first;
					axis = index;
					sign = face;
				}

				exit = rust_min(exit, second);

				if (enter > exit) {
					return std::nullopt;
				}
			}

			if (sign == 0.0F) {
				return std::tuple{enter, exit, -glam_normalize_or(direction, Vec3(0.0F, 1.0F, 0.0F))};
			}

			Vec3 normal(0.0F);
			normal[static_cast<Vec3::length_type>(axis)] = sign;
			return std::tuple{enter, exit, normal};
		}

		/// a segment against an axis-aligned box.
		[[nodiscard]] std::optional<std::pair<float, Vec3>> slab(const Vec3& origin, const Vec3& direction,
																 const Vec3& low, const Vec3& high) {
			const auto hit = span_of(origin, direction, low, high);
			if (!hit.has_value()) {
				return std::nullopt;
			}
			return std::pair{std::get<0>(*hit), std::get<2>(*hit)};
		}

		/// a segment against a box centered on the origin.
		[[nodiscard]] std::optional<std::pair<float, Vec3>> local_box(const Vec3& origin, const Vec3& direction,
																	  const Vec3& extents) {
			return slab(origin, direction, -extents, extents);
		}

		/// a segment against a ball centered on the origin.
		[[nodiscard]] std::optional<std::pair<float, Vec3>> local_sphere(const Vec3& origin, const Vec3& direction,
																		 float radius) {
			const float a = glam_length_squared(direction);
			if (a < EPSILON) {
				return std::nullopt;
			}

			const float b = 2.0F * glam_dot(origin, direction);
			const float c = rust_mul_add(radius, -radius, glam_length_squared(origin));
			const float discriminant = rust_mul_add(b, b, -(4.0F * a * c));

			if (discriminant < 0.0F) {
				return std::nullopt;
			}

			const float root = std::sqrt(discriminant);
			const float first = (-b - root) / (2.0F * a);
			const float second = (-b + root) / (2.0F * a);
			const float t = first >= 0.0F ? first : second;

			if (t < 0.0F || t > 1.0F) {
				return std::nullopt;
			}

			const Vec3 point = origin + direction * t;
			return std::pair{t, glam_normalize_or(point, Vec3(0.0F, 1.0F, 0.0F))};
		}

		/// a segment against one triangle, two-sided.
		[[nodiscard]] std::optional<std::pair<float, Vec3>> triangle_hit(const Vec3& origin, const Vec3& direction,
																		 const std::array<Vec3, 3>& corners) {
			const Vec3 anchor = corners[0];
			const Vec3 first_edge = corners[1] - anchor;
			const Vec3 second_edge = corners[2] - anchor;
			const Vec3 across = glam_cross(direction, second_edge);
			const float determinant = glam_dot(first_edge, across);

			if (std::abs(determinant) < EPSILON) {
				return std::nullopt;
			}

			const float inverse = 1.0F / determinant;
			const Vec3 to_origin = origin - anchor;
			const float first_weight = glam_dot(to_origin, across) * inverse;

			if (first_weight < 0.0F || first_weight > 1.0F) {
				return std::nullopt;
			}

			const Vec3 along = glam_cross(to_origin, first_edge);
			const float second_weight = glam_dot(direction, along) * inverse;

			if (second_weight < 0.0F || first_weight + second_weight > 1.0F) {
				return std::nullopt;
			}

			const float fraction = glam_dot(second_edge, along) * inverse;

			if (fraction < 0.0F || fraction > 1.0F) {
				return std::nullopt;
			}

			return std::pair{fraction, glam_normalize_or(glam_cross(first_edge, second_edge), Vec3(0.0F, 1.0F, 0.0F))};
		}

		/// whether a point in body space is inside the shape.
		[[nodiscard]] bool solid(const core::abi::Shape& shape, const query::Collider* collider, const Vec3& point) {
			(void)collider;
			switch (shape.kind) {
			case core::abi::ShapeKind::Box: {
				const Vec3 extents = glam_abs(shape.extents);
				return contains(point, -extents, extents);
			}
			case core::abi::ShapeKind::Sphere:
				return glam_length_squared(point) <= shape.radius * shape.radius;
			case core::abi::ShapeKind::Mesh:
				return false;
			}
			return false;
		}

		/// whether an axis-aligned box overlaps a ball.
		[[nodiscard]] std::optional<Vec3> overlapping_ball(const Vec3& center, float radius, const Vec3& at,
														   const Vec3& extents) {
			const Vec3 closest = glam_clamp(center, at - extents, at + extents);
			const Vec3 away = closest - center;

			if (glam_length(away) > radius) {
				return std::nullopt;
			}

			if (const auto normalized = glam_try_normalize(away)) {
				return *normalized;
			}
			return glam_normalize_or(at - center, Vec3(0.0F, 1.0F, 0.0F));
		}

		/// whether an axis-aligned box overlaps any triangle of a collision mesh.
		[[nodiscard]] std::optional<Vec3> overlapping_triangles(const Body& body, const query::Collider& collider,
																const Vec3& at, const Vec3& extents,
																std::vector<std::uint32_t>& shards) {
			const Mat4 matrix = body.transform.matrix();
			const convex::Hull cast = convex::Hull::cuboid(core::abi::Transform::at(at), extents);
			const Vec3 low = at - extents;
			const Vec3 high = at + extents;
			const auto bounds = query::local_bounds(matrix, low, high);
			if (!bounds.has_value()) {
				return std::nullopt;
			}

			collider.candidates(bounds->first, bounds->second, shards);

			for (const std::uint32_t shard : shards) {
				const auto corners = collider.triangle(shard);
				if (!corners.has_value()) {
					continue;
				}
				std::array<Vec3, 3> placed{};
				for (std::size_t index = 0; index < 3; ++index) {
					placed[index] = glam_mat4_transform_point3(matrix, (*corners)[index]);
				}

				if (contact::apart(placed, low, high)) {
					continue;
				}

				const auto hull = convex::Hull::triangle(placed);
				if (!hull.has_value()) {
					continue;
				}

				if (const auto hit = convex::collide(cast, *hull)) {
					return -hit->normal;
				}
			}

			return std::nullopt;
		}

		/// whether an axis-aligned box at a place overlaps a body.
		[[nodiscard]] std::optional<Vec3> overlap(const Body& body, const query::Collider* collider, const Vec3& at,
												  const Vec3& extents, std::vector<std::uint32_t>& shards) {
			switch (body.shape.kind) {
			case core::abi::ShapeKind::Sphere:
				return overlapping_ball(contact::center(body), contact::radius(body), at, extents);
			case core::abi::ShapeKind::Box: {
				const convex::Hull cast = convex::Hull::cuboid(core::abi::Transform::at(at), extents);
				const convex::Hull target = convex::Hull::cuboid(body.transform, body.shape.extents);
				if (const auto hit = convex::collide(cast, target)) {
					return -hit->normal;
				}
				return std::nullopt;
			}
			case core::abi::ShapeKind::Mesh:
				if (collider == nullptr) {
					return std::nullopt;
				}
				return overlapping_triangles(body, *collider, at, extents, shards);
			}
			return std::nullopt;
		}

		/// steps along a bracket until something overlaps.
		template <class Touching>
		[[nodiscard]] std::optional<std::tuple<float, float, Vec3>>
		walk(Touching& touching, std::pair<float, float> bracket, float stride) {
			const float enter = bracket.first;
			const float exit = bracket.second;
			float clear = enter;

			for (std::size_t index = 1; index <= MAX_SWEEP_SAMPLES; ++index) {
				const float fraction = rust_min(rust_mul_add(stride, query::fraction(index), enter), exit);

				if (const auto normal = touching(fraction)) {
					return std::tuple{clear, fraction, *normal};
				}

				clear = fraction;

				if (fraction >= exit) {
					return std::nullopt;
				}
			}

			return std::nullopt;
		}

		/// finds where along a bracket the box first touches a body.
		[[nodiscard]] std::optional<Hit> refine(const Body& body, const query::Collider* collider, const Sweep& sweep,
												std::pair<float, float> bracket, const Vec3& coarse,
												std::vector<std::uint32_t>& shards) {
			auto touching = [&](float fraction) {
				return overlap(body, collider, sweep.at(fraction), sweep.extents, shards);
			};
			const bool ended_solid = touching(1.0F).has_value();

			if (touching(0.0F).has_value()) {
				return Hit{
					.fraction = 0.0F,
					.normal = -glam_normalize_or(sweep.direction, Vec3(0.0F, 1.0F, 0.0F)),
					.started_solid = true,
					.ended_solid = ended_solid,
				};
			}

			const float enter = bracket.first;
			const float exit = bracket.second;
			const float thickness = rust_min(sweep.extents.x, rust_min(sweep.extents.y, sweep.extents.z));
			const float reach = rust_max(glam_length(sweep.direction), EPSILON);
			const float stride = (thickness > EPSILON ? thickness : SWEEP_STEP) / reach;

			auto found = walk(touching, {enter, exit}, stride);
			if (!found.has_value()) {
				if (rust_mul_add(stride, fraction(MAX_SWEEP_SAMPLES), enter) < exit) {
					return Hit{
						.fraction = enter,
						.normal = against(coarse, sweep.direction),
						.started_solid = false,
						.ended_solid = ended_solid,
					};
				}
				return std::nullopt;
			}

			float clear = std::get<0>(*found);
			float solid_at = std::get<1>(*found);
			Vec3 normal = std::get<2>(*found);

			for (std::size_t index = 0; index < SWEEP_REFINEMENTS; ++index) {
				const float middle = rust_midpoint(clear, solid_at);

				if (const auto hit = touching(middle)) {
					solid_at = middle;
					normal = *hit;
				} else {
					clear = middle;
				}
			}

			return Hit{
				.fraction = rust_clamp(clear, 0.0F, 1.0F),
				.normal = against(normal, sweep.direction),
				.started_solid = false,
				.ended_solid = ended_solid,
			};
		}

		/// traces a ray against one body, exactly.
		[[nodiscard]] std::optional<Hit> ray_body(const Body& body, const query::Collider* collider, const Vec3& start,
												  const Vec3& end, std::vector<std::uint32_t>& shards) {
			const Mat4 matrix = body.transform.matrix();
			const Mat4 inverse = glam_mat4_inverse(matrix);

			if (!glam_mat4_is_finite(inverse)) {
				return std::nullopt;
			}

			const Vec3 local_start = glam_mat4_transform_point3(inverse, start);
			const Vec3 local_end = glam_mat4_transform_point3(inverse, end);
			const Vec3 local = local_end - local_start;

			std::optional<std::pair<float, Vec3>> hit;
			switch (body.shape.kind) {
			case core::abi::ShapeKind::Box:
				hit = local_box(local_start, local, glam_abs(body.shape.extents));
				break;
			case core::abi::ShapeKind::Sphere:
				hit = local_sphere(local_start, local, std::abs(body.shape.radius));
				break;
			case core::abi::ShapeKind::Mesh:
				if (collider != nullptr) {
					hit = collider->trace(local_start, local, shards);
				}
				break;
			}
			if (!hit.has_value()) {
				return std::nullopt;
			}

			const Mat3 normals = glam_mat3_transpose(glam_mat3_inverse(glam_mat3_from_mat4(matrix)));
			const Vec3 world = glam_normalize_or(glam_mat3_mul_vec3(normals, hit->second), Vec3(0.0F, 1.0F, 0.0F));

			return Hit{
				.fraction = hit->first,
				.normal = against(world, end - start),
				.started_solid = solid(body.shape, collider, local_start),
				.ended_solid = solid(body.shape, collider, local_end),
			};
		}

		/// runs a per-body test over the whole table and keeps the nearest answer.
		template <class Test>
		[[nodiscard]] core::abi::TraceResult nearest(const core::abi::Bodies& bodies, const core::abi::TraceInfo& info,
													 Test& test) {
			core::abi::TraceResult result = core::abi::TraceResult::miss(info.start, info.end);
			const Vec3 direction = info.end - info.start;

			for (const auto [id, body] : bodies.iter()) {
				if (info.ignores(id) || !body->solid() || !info.layers.meets(body->layers)) {
					continue;
				}

				const auto hit = test(id, *body);
				if (!hit.has_value()) {
					continue;
				}

				result.started_solid = result.started_solid || hit->started_solid;
				result.ended_solid = result.ended_solid || hit->ended_solid;

				if (result.hit && hit->fraction >= result.fraction) {
					continue;
				}

				result.hit = true;
				result.fraction = hit->fraction;
				result.normal = hit->normal;
				result.body = id;
				result.entity = body->entity;
			}

			if (result.hit) {
				result.end = info.start + direction * result.fraction;
			}

			return result;
		}

	} // namespace

	std::optional<std::pair<float, Vec3>> Collider::trace(const Vec3& origin, const Vec3& direction,
														  std::vector<std::uint32_t>& shards) const {
		if (!slab(origin, direction, low_, high_).has_value()) {
			return std::nullopt;
		}

		const Vec3 far = origin + direction;
		candidates(glam_min(origin, far), glam_max(origin, far), shards);

		std::optional<std::pair<float, Vec3>> best;
		for (const std::uint32_t shard : shards) {
			const auto corners = triangle(shard);
			if (!corners.has_value()) {
				continue;
			}
			const auto hit = triangle_hit(origin, direction, *corners);
			if (!hit.has_value()) {
				continue;
			}
			if (!best.has_value() || hit->first < best->first) {
				best = hit;
			}
		}
		return best;
	}

	core::abi::TraceResult ray(const core::abi::Bodies& bodies, const Simulation& simulation,
							   const core::abi::TraceInfo& info) {
		std::vector<std::uint32_t> shards;
		auto test = [&](core::abi::BodyId id, const Body& body) {
			return ray_body(body, simulation.collider(id), info.start, info.end, shards);
		};
		return nearest(bodies, info, test);
	}

	core::abi::TraceResult swept(const core::abi::Bodies& bodies, const Simulation& simulation,
								 const core::abi::TraceInfo& info) {
		const Sweep sweep{
			.start = info.start,
			.direction = info.end - info.start,
			.extents = glam_abs(info.extents),
		};

		std::vector<std::uint32_t> shards;
		auto test = [&](core::abi::BodyId id, const Body& body) -> std::optional<Hit> {
			const query::Collider* collider = simulation.collider(id);
			const auto bounds = query::world_bounds(body, collider);
			if (!bounds.has_value()) {
				return std::nullopt;
			}
			const Vec3 low = bounds->first - sweep.extents;
			const Vec3 high = bounds->second + sweep.extents;
			const auto coarse = span_of(sweep.start, sweep.direction, low, high);
			if (!coarse.has_value()) {
				return std::nullopt;
			}
			return refine(body, collider, sweep, {std::get<0>(*coarse), std::get<1>(*coarse)}, std::get<2>(*coarse),
						  shards);
		};
		return nearest(bodies, info, test);
	}

} // namespace colby::physics::query
