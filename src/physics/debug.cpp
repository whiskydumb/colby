#include "physics/debug.hpp"

#include "core/abi/world.hpp"
#include "physics/contact.hpp"
#include "physics/simulation.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace colby::physics::debug {

	namespace {

		using core::Vec3;
		using core::abi::Body;
		using core::abi::BodyId;
		using core::abi::BodyKind;
		using core::abi::JointKind;
		using core::abi::ShapeKind;
		using core::abi::World;

		/// how many lines the hatch across a waterline is drawn with, each way.
		constexpr std::uint8_t HATCH = 8;

		/// how long the arm of a contact's cross is, in world units.
		constexpr float CONTACT_SIZE = 0.04F;

		/// how long a contact normal is drawn, in world units.
		constexpr float NORMAL_LENGTH = 0.35F;

		/// how deep an overlap has to be to be drawn as a problem rather than a touch.
		constexpr float DEEP = 0.02F;

		/// how long the arm of a joint anchor's cross is, in world units.
		constexpr float ANCHOR_SIZE = 0.05F;

		/// what color a body is outlined in.
		///
		/// the distinction worth seeing at a glance is not what a body is but
		/// what it is doing: a sleeping dynamic body behaves like a wall until
		/// something wakes it.
		[[nodiscard]] Vec3 shape_color(const Body& body) {
			// before the kind, because what matters about a sensor on screen is
			// that nothing will ever be pushed out of it.
			if (!body.solid()) {
				return core::abi::debug::MAGENTA;
			}

			switch (body.kind) {
			case BodyKind::Static:
				return core::abi::debug::GRAY;
			case BodyKind::Kinematic:
				return core::abi::debug::CYAN;
			case BodyKind::Dynamic:
				return body.sleeping ? core::abi::debug::BLUE : core::abi::debug::GREEN;
			}
			return core::abi::debug::WHITE;
		}

		/// outlines every body in the color of what the solver may do with it.
		void draw_shapes(core::abi::debug::Debug& table, const World& world, const Simulation& simulation) {
			auto pen = table.pen();

			for (const auto [id, body] : world.bodies.iter()) {
				const Vec3 color = shape_color(*body);
				const core::abi::Transform& transform = body->transform;

				switch (body->shape.kind) {
				case ShapeKind::Box:
					pen.cuboid(transform.position,
							   core::detail::glam_abs(body->shape.extents) * core::detail::glam_abs(transform.scale),
							   transform.rotation, color);
					break;
				case ShapeKind::Sphere:
					// the radius the solver uses: under a non-uniform scale, the
					// sphere around the ellipsoid rather than the ellipsoid.
					pen.ball(transform.position,
							 std::abs(body->shape.radius) *
								 core::detail::glam_max_element(core::detail::glam_abs(transform.scale)),
							 color);
					break;
				case ShapeKind::Mesh: {
					const query::Collider* collider = simulation.collider(id);
					if (collider == nullptr) {
						continue;
					}

					const core::Mat4 matrix = transform.matrix();
					for (const std::array<Vec3, 3>& corners : collider->triangles()) {
						const Vec3 first = core::detail::glam_mat4_transform_point3(matrix, corners[0]);
						const Vec3 second = core::detail::glam_mat4_transform_point3(matrix, corners[1]);
						const Vec3 third = core::detail::glam_mat4_transform_point3(matrix, corners[2]);

						pen.line(first, second, color);
						pen.line(second, third, color);
						pen.line(third, first, color);
					}
					break;
				}
				}
			}
		}

		/// outlines every fluid and hatches the surface it is filled to.
		void draw_water(core::abi::debug::Debug& table, const World& world) {
			auto pen = table.pen();

			for (const auto [id, body] : world.bodies.iter()) {
				static_cast<void>(id);
				const std::optional<float> surface = body->surface();
				const std::optional<std::pair<Vec3, Vec3>> bounded = body->bounds();
				if (!surface.has_value() || !bounded.has_value()) {
					continue;
				}
				const auto [low, high] = *bounded;

				pen.cuboid(body->transform.position,
						   core::detail::glam_abs(body->shape.extents) * core::detail::glam_abs(body->transform.scale),
						   body->transform.rotation, core::abi::debug::BLUE);

				// the hatch is drawn across the world-space bounds rather than
				// across the shape, because the surface is level whatever the
				// shape is turned to.
				const auto rungs = static_cast<float>(HATCH);
				for (std::uint8_t step = 0; step <= HATCH; ++step) {
					const float along = static_cast<float>(step) / rungs;
					const float x = core::detail::rust_mul_add(high.x - low.x, along, low.x);
					const float z = core::detail::rust_mul_add(high.z - low.z, along, low.z);

					pen.line(Vec3(x, *surface, low.z), Vec3(x, *surface, high.z), core::abi::debug::CYAN);
					pen.line(Vec3(low.x, *surface, z), Vec3(high.x, *surface, z), core::abi::debug::CYAN);
				}
			}
		}

		/// marks every contact the narrow phase found, and which way it pushes.
		void draw_contacts(core::abi::debug::Debug& table, const std::vector<contact::Manifold>& manifolds) {
			auto pen = table.on_top();

			for (const contact::Manifold& manifold : manifolds) {
				for (const contact::Contact& contact : manifold.real_points()) {
					// magenta for an overlap deep enough to be a symptom, red
					// for the shallow ones a settled pile is made of.
					const Vec3 color = contact.depth > DEEP ? core::abi::debug::MAGENTA : core::abi::debug::RED;
					pen.point(contact.position, CONTACT_SIZE, color);
					pen.arrow(contact.position, contact.position + manifold.normal * NORMAL_LENGTH, color);
				}
			}
		}

		/// marks every joint: a line between its anchors, a cross at each end.
		void draw_joints(core::abi::debug::Debug& table, const World& world) {
			const auto anchor = [&world](BodyId id, const Vec3& local) {
				const Body* body = world.bodies.get(id);
				if (body == nullptr) {
					return local;
				}
				return core::detail::glam_mat4_transform_point3(body->transform.matrix(), local);
			};

			auto pen = table.on_top();

			for (const auto [id, joint] : world.joints.iter()) {
				static_cast<void>(id);
				Vec3 color = core::abi::debug::WHITE;
				switch (joint->kind) {
				case JointKind::Rope:
					color = core::abi::debug::YELLOW;
					break;
				case JointKind::Weld:
					color = core::abi::debug::ORANGE;
					break;
				case JointKind::Axis:
					color = core::abi::debug::CYAN;
					break;
				case JointKind::Ball:
					color = core::abi::debug::MAGENTA;
					break;
				}

				// a joint whose second body is nothing is pinned to a point in
				// the world, and its second anchor is already a world position.
				const Vec3 first = anchor(joint->first, joint->first_anchor);
				const Vec3 second = anchor(joint->second, joint->second_anchor);

				pen.line(first, second, color);
				pen.point(first, ANCHOR_SIZE, color);
				pen.point(second, ANCHOR_SIZE, color);
			}
		}

	} // namespace

	void draw(World& world, const Simulation& simulation) {
		const auto asked = [&world](const char* name) {
			return world.cvars.boolean(name).value_or(false);
		};
		const bool shapes = asked(SHAPES);
		const bool contacts = asked(CONTACTS);
		const bool joints = asked(JOINTS);
		const bool water = asked(WATER);

		if (!(shapes || contacts || joints || water)) {
			return;
		}

		// rust takes the table out and puts it back because the borrow checker
		// cannot see that the bodies being read and the debug table being written
		// are disjoint members. c++ can say so directly; the shaped output is the
		// same either way.
		core::abi::debug::Debug& table = world.debug;

		if (shapes) {
			draw_shapes(table, world, simulation);
		}

		if (contacts) {
			draw_contacts(table, simulation.manifolds());
		}

		if (joints) {
			draw_joints(table, world);
		}

		if (water) {
			draw_water(table, world);
		}
	}

} // namespace colby::physics::debug
