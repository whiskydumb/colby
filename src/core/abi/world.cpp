#include "core/abi/world.hpp"

namespace colby::core::abi {

	World::World() {
		[[maybe_unused]] const auto declared_drawing = entities.declare(DRAWING);
		[[maybe_unused]] const auto declared_editing = entities.declare(EDITING);
		[[maybe_unused]] const auto declared_baking = entities.declare(BAKING);
		[[maybe_unused]] const auto declared_strewing = entities.declare(STREWING);
	}

	net::Aim World::pointing() const {
		const Vec2 viewport(input.viewport[0], input.viewport[1]);
		const Vec2 pointer(input.cursor[0], input.cursor[1]);
		const bool inside =
			pointer.x >= 0.0F && pointer.y >= 0.0F && pointer.x <= viewport.x && pointer.y <= viewport.y;
		const Vec2 pixel = inside ? pointer : viewport * 0.5F;
		return {camera.position, camera.pixel_direction(pixel, viewport)};
	}

	void World::advance() {
		entities.advance();
		poses.advance();
		camera_previous_ = camera;
		camera_snap_ = false;
	}

	void World::settle() {
		entities.settle();
		poses.settle();

		// guarded, unlike advance: settling every step unconditionally would
		// leave camera_previous equal to camera at every render, which is the
		// camera never being interpolated again.
		if (camera_snap_) {
			camera_previous_ = camera;
			camera_snap_ = false;
		}
	}

	std::size_t World::render_skinning(PoseId pose, const Skeletons& skeletons, std::vector<Mat4>& out) const {
		const Pose* held = poses.get(pose);
		if (held == nullptr) {
			return 0;
		}
		return poses.skinning(pose, skeletons.bones(held->skeleton), interpolation(), out);
	}

	void World::install_physics(Physics physics) {
		physics_ = physics;
	}

	TraceResult World::trace_ray(const TraceInfo& info) const {
		return physics_.cast_ray(bodies, info);
	}

	TraceResult World::trace_box(const TraceInfo& info) const {
		return physics_.cast_shape(bodies, info);
	}

	JointId World::join(Joint joint) {
		const auto turned = [this](BodyId id) {
			const Body* body = bodies.get(id);
			return body == nullptr ? Quat(1.0F, 0.0F, 0.0F, 0.0F) : body->transform.rotation;
		};

		joint.rest = colby::core::detail::glam_quat_mul(turned(joint.second),
														colby::core::detail::glam_quat_inverse(turned(joint.first)));
		return joints.spawn(joint);
	}

	BodyId World::attach_body(EntityId entity, BodyKind kind, const Shape& shape) {
		// where the entity is in the world, whatever it hangs off: a body is a
		// world-space thing.
		const std::optional<Transform> transform = entities.placed(entity);
		if (!transform.has_value()) {
			return BodyId::NONE;
		}

		return bodies.spawn(Body::create(kind, shape, *transform).driving(entity));
	}

	bool World::apply_impulse(BodyId id, const Vec3& impulse, const Vec3& at) {
		if (dt <= 0.0F) {
			return false;
		}

		return bodies.apply_force_at(id, impulse / dt, at);
	}

	bool World::teleport_body(BodyId id, const Transform& transform) {
		Body* body = bodies.get_mut(id);
		if (body == nullptr) {
			return false;
		}

		body->transform = transform;
		const EntityId entity = body->entity;

		// as a place in the world, whatever the entity hangs off: a body's
		// transform is the world's, and the entity takes it as its place inside
		// its parent.
		if (entities.set_placed(entity, transform)) {
			entities.snap(entity);
		}

		return true;
	}

	bool World::play(PoseId pose, ClipId clip, float time, bool looping) {
		const Pose* existing = poses.get(pose);
		if (existing == nullptr) {
			return false;
		}
		const SkeletonId skeleton = existing->skeleton;

		clips.bind(clip, skeleton, skeletons);

		Pose* posed = poses.get_mut(pose);
		if (posed == nullptr) {
			return false;
		}

		posed->rest(skeletons.bones(skeleton));
		clips.data(clip).sample(time, looping, clips.bones(clip, skeleton), posed->locals);
		return true;
	}

	bool World::animate(PoseId pose, const Tree& tree) {
		const Pose* existing = poses.get(pose);
		if (existing == nullptr) {
			return false;
		}
		const SkeletonId skeleton = existing->skeleton;

		for (const Node& node : tree.nodes) {
			if (const auto* clip = std::get_if<ClipNode>(&node)) {
				clips.bind(clip->clip, skeleton, skeletons);
			}
		}

		Pose* posed = poses.get_mut(pose);
		if (posed == nullptr) {
			return false;
		}

		return abi::evaluate(tree, clips, skeleton, skeletons.bones(skeleton), blending_, posed->locals);
	}

	Travel World::travel(PoseId pose, const Tree& tree) const {
		const Pose* posed = poses.get(pose);
		if (posed == nullptr) {
			return Travel::NONE;
		}
		return abi::travel(tree, clips, skeletons.bones(posed->skeleton));
	}

} // namespace colby::core::abi
