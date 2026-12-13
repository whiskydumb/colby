#include "physics/buoyancy.hpp"

#include "physics/contact.hpp"

#include <cmath>
#include <numbers>

namespace colby::physics::buoyancy {

	namespace {

		using core::Quat;
		using core::detail::glam_abs;
		using core::detail::glam_cross;
		using core::detail::glam_dot;
		using core::detail::glam_length;
		using core::detail::glam_length_squared;
		using core::detail::glam_mat3_mul_vec3;
		using core::detail::glam_quat_inverse;
		using core::detail::glam_quat_mul_vec3;
		using core::detail::rust_clamp;
		using core::detail::rust_max;
		using core::detail::rust_min;
		using core::detail::rust_mul_add;

		constexpr float PI = std::numbers::pi_v<float>;

		/// a ball's submerged volume and center of buoyancy.
		[[nodiscard]] Displaced ball(const Body& body, float surface) {
			const Vec3 scale = glam_abs(body.transform.scale);
			const float radius = std::abs(body.shape.radius) * rust_max(scale.x, rust_max(scale.y, scale.z));
			const Vec3 center = body.transform.position;
			const float total = (4.0F / 3.0F) * PI * radius * radius * radius;

			if (radius <= detail::TINY) {
				return {};
			}

			const float under = surface - center.y;

			if (under <= -radius) {
				return Displaced{.volume = 0.0F, .total = total, .center = Vec3(0.0F)};
			}

			if (under >= radius) {
				return Displaced{.volume = total, .total = total, .center = center};
			}

			const float cap = radius + under;
			const float volume = (PI / 3.0F) * cap * cap * rust_mul_add(radius, 3.0F, -cap);
			const float twice = rust_mul_add(2.0F, radius, -cap);
			const float down = 0.75F * (twice * twice) / rust_max(rust_mul_add(radius, 3.0F, -cap), detail::TINY);

			return Displaced{
				.volume = volume,
				.total = total,
				.center = center - Vec3(0.0F, 1.0F, 0.0F) * down,
			};
		}

		/// a box's submerged volume and center of buoyancy, by its own cells.
		[[nodiscard]] Displaced cuboid(const Body& body, float surface) {
			const Vec3 extents = glam_abs(body.shape.local_extents()) * glam_abs(body.transform.scale);
			const float total = 8.0F * extents.x * extents.y * extents.z;

			if (total <= detail::TINY) {
				return {};
			}

			const Quat rotation = body.transform.rotation;
			const Vec3 half = extents * 0.5F;
			const Vec3 upright = glam_abs(Vec3(glam_quat_mul_vec3(rotation, Vec3(1.0F, 0.0F, 0.0F)).y,
											   glam_quat_mul_vec3(rotation, Vec3(0.0F, 1.0F, 0.0F)).y,
											   glam_quat_mul_vec3(rotation, Vec3(0.0F, 0.0F, 1.0F)).y));
			const float tall = glam_dot(upright, half);
			const float share = total / 8.0F;

			float volume = 0.0F;
			Vec3 weighted = Vec3(0.0F);

			for (std::size_t corner = 0; corner < CELLS; ++corner) {
				const Vec3 sign((corner & 1U) == 0U ? -1.0F : 1.0F, (corner & 2U) == 0U ? -1.0F : 1.0F,
								(corner & 4U) == 0U ? -1.0F : 1.0F);
				const Vec3 middle = body.transform.position + glam_quat_mul_vec3(rotation, sign * half);
				const float bottom = middle.y - tall;
				const float deep = tall <= detail::TINY ? static_cast<float>(surface >= middle.y) * 2.0F * tall :
														  rust_clamp(surface - bottom, 0.0F, 2.0F * tall);

				if (deep <= detail::TINY) {
					continue;
				}

				const float part = share * (deep / rust_max(2.0F * tall, detail::TINY));
				volume += part;
				weighted += part * Vec3(middle.x, rust_mul_add(deep, 0.5F, bottom), middle.z);
			}

			if (volume <= detail::TINY) {
				return Displaced{.volume = 0.0F, .total = total, .center = Vec3(0.0F)};
			}

			return Displaced{.volume = volume, .total = total, .center = weighted / volume};
		}

	} // namespace

	float Displaced::fraction() const {
		if (total <= detail::TINY) {
			return 0.0F;
		}
		return rust_clamp(volume / total, 0.0F, 1.0F);
	}

	Displaced displaced(const Body& body, float surface) {
		switch (body.shape.kind) {
		case core::abi::ShapeKind::Sphere:
			return ball(body, surface);
		case core::abi::ShapeKind::Box:
			return cuboid(body, surface);
		case core::abi::ShapeKind::Mesh:
			return {};
		}
		return {};
	}

	float area(const Body& body, const Vec3& through) {
		const Vec3 extents = glam_abs(body.shape.local_extents()) * glam_abs(body.transform.scale);
		const Vec3 size = extents * 2.0F;
		const Vec3 local = glam_abs(glam_quat_mul_vec3(glam_quat_inverse(body.transform.rotation), through));

		return glam_dot(local, Vec3(size.y * size.z, size.z * size.x, size.x * size.y));
	}

	bool float_body(Bodies& bodies, BodyId id, const Water& water, float surface, const Vec3& gravity, float dt) {
		const Body* found = bodies.get(id);
		if (found == nullptr) {
			return false;
		}
		const Body body = *found;

		if (!body.movable() || body.sleeping) {
			return false;
		}

		const Displaced under = displaced(body, surface);

		if (!under.any()) {
			return false;
		}

		const float mass = rust_max(body.mass, detail::TINY);
		const Vec3 push = body.weightless ? Vec3(0.0F) : -gravity * water.density * under.volume;

		const Vec3 arm = under.center - body.transform.position;
		const Vec3 moving = water.against(body.velocity + glam_cross(body.angular, arm));
		const float speed = glam_length(moving);
		const float wet = under.fraction();
		const float across = area(body, Vec3(0.0F, 1.0F, 0.0F));

		const float limit = std::abs(moving.y) * mass / rust_max(dt, detail::TINY);
		const Vec3 bob =
			-Vec3(0.0F, 1.0F, 0.0F) * rust_clamp(water.damp * water.density * across * wet * moving.y, -limit, limit);

		Vec3 drag = Vec3(0.0F);
		if (speed > detail::TINY) {
			const float force = 0.5F * water.density * water.linear_drag * area(body, moving / speed) * wet * speed;
			drag = -moving * rust_min(force * speed, speed * mass / rust_max(dt, detail::TINY)) /
				   rust_max(speed, detail::TINY);
		}

		const Vec3 spin = body.angular;
		Vec3 turn = Vec3(0.0F);
		if (glam_length_squared(spin) > detail::TINY) {
			const Vec3 extents = glam_abs(body.shape.local_extents()) * glam_abs(body.transform.scale);
			const float width = (extents.x + extents.y + extents.z) * 2.0F / 3.0F;
			const Vec3 torque = -spin * water.angular_drag * wet * width * width * mass;
			const Vec3 change = glam_mat3_mul_vec3(contact::inverse_inertia(body), torque) * dt;

			turn = glam_length_squared(change) > glam_length_squared(spin) ?
					   torque * (glam_length(spin) / rust_max(glam_length(change), detail::TINY)) :
					   torque;
		}

		const bool pushed = bodies.apply_force_at(id, push + bob + drag, under.center);

		if (turn != Vec3(0.0F)) {
			bodies.apply_torque(id, turn);
		}

		return pushed;
	}

} // namespace colby::physics::buoyancy
