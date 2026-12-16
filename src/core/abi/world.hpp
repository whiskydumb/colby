#pragma once

// the shared state a step acts on. this is the portion of rust's World the
// ported abi needs; asset, script, ui and gameplay arenas are deferred with
// their owning steps and are documented in port.txt.

#include "core/abi/anim.hpp"
#include "core/abi/camera.hpp"
#include "core/abi/console.hpp"
#include "core/abi/cvar.hpp"
#include "core/abi/debug.hpp"
#include "core/abi/entity.hpp"
#include "core/abi/input.hpp"
#include "core/abi/joint.hpp"
#include "core/abi/mesh.hpp"
#include "core/abi/net.hpp"
#include "core/abi/physics.hpp"
#include "core/abi/pose.hpp"
#include "core/abi/skeleton.hpp"
#include "core/abi/strew_layout.hpp"
#include "core/api.hpp"
#include "core/time.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace colby::core::abi {

	/// the state host and game share.
	struct World {
		/// a world with the engine's own entity records declared.
		COLBY_CORE_API World();

		float time = 0.0F;
		float dt = STEP_SECONDS;
		std::uint64_t steps = 0;
		std::uint32_t reloads = 0;
		bool editing = false;
		net::PeerId peer = net::PeerId::HOST;
		net::Aim aim = net::Aim::NONE;
		float aspect = 1.0F;
		Input input;
		std::vector<console::Asked> asked;
		Camera camera = Camera::DEFAULT;
		Vec3 clear{0.0F};
		Vec3 light{-0.4F, -1.0F, -0.3F};
		Vec3 ambient{0.25F};
		Vec3 gravity{0.0F, -9.81F, 0.0F};
		bool quit = false;
		std::uint32_t contacts = 0;
		std::uint32_t owed_steps = 0;
		Entities entities;
		/// every particle alive in the world. host-written, never saved.
		Sparks sparks;
		/// every copy every strewing entity laid. host-written, never saved.
		Strewn strewn;
		Joints joints;
		/// every skeleton pose in the world.
		Poses poses;
		Bodies bodies;
		Meshes meshes;
		/// every animation clip the world can play.
		Clips clips;
		/// every skeleton the renderer can move a mesh by.
		Skeletons skeletons;
		debug::Debug debug;
		cvar::Cvars cvars;

		/// the ray this screen is pointing along, with an outside/unknown
		/// pointer falling back to the middle of the viewport.
		[[nodiscard]] COLBY_CORE_API net::Aim pointing() const;

		/// moves the present into the past, ready for another step.
		COLBY_CORE_API void advance();

		/// applies everything the step just finished asked not to be interpolated.
		COLBY_CORE_API void settle();

		/// declares that the camera cut rather than moved.
		void snap_camera() {
			camera_snap_ = true;
		}

		/// sets how far the frame being drawn sits past the last simulated state.
		void set_interpolation(float t) {
			interpolation_ = colby::core::detail::rust_clamp(t, 0.0F, 1.0F);
		}

		/// how far the frame being drawn sits past the last simulated state.
		[[nodiscard]] float interpolation() const {
			return interpolation_;
		}

		/// the camera this frame should be drawn through.
		[[nodiscard]] Camera render_camera() const {
			return camera_previous_.lerp(camera, interpolation_);
		}

		/// where an entity should be drawn this frame.
		[[nodiscard]] std::optional<Transform> render_transform(EntityId id) const {
			return entities.blended(id, interpolation_);
		}

		/// the skinning matrices one pose should be drawn with, appended to a buffer.
		[[nodiscard]] COLBY_CORE_API std::size_t render_skinning(PoseId pose, const Skeletons& skeletons,
																 std::vector<Mat4>& out) const;

		/// hands the world the queries a solver can answer. the host calls this
		/// once at startup; the pointers inside are the host's.
		COLBY_CORE_API void install_physics(Physics physics);

		/// traces a ray through the world.
		[[nodiscard]] COLBY_CORE_API TraceResult trace_ray(const TraceInfo& info) const;

		/// sweeps an axis-aligned box through the world.
		[[nodiscard]] COLBY_CORE_API TraceResult trace_box(const TraceInfo& info) const;

		/// creates a joint, remembering how the two bodies are turned right now.
		COLBY_CORE_API JointId join(Joint joint);

		/// creates a body that drives an entity, starting where the entity is.
		COLBY_CORE_API BodyId attach_body(EntityId entity, BodyKind kind, const Shape& shape);

		/// hits a body once, rather than pushing on it for a step.
		COLBY_CORE_API bool apply_impulse(BodyId id, const Vec3& impulse, const Vec3& at);

		/// moves a body and declares that it cut rather than traveled.
		COLBY_CORE_API bool teleport_body(BodyId id, const Transform& transform);

		/// plays one clip into one pose.
		COLBY_CORE_API bool play(PoseId pose, ClipId clip, float time, bool looping);

		/// works one animation tree out into one pose.
		COLBY_CORE_API bool animate(PoseId pose, const Tree& tree);

		/// how far one animation tree carries a pose's character.
		[[nodiscard]] COLBY_CORE_API Travel travel(PoseId pose, const Tree& tree) const;

	private:
		Physics physics_;
		Camera camera_previous_ = Camera::DEFAULT;
		bool camera_snap_ = false;
		float interpolation_ = 1.0F;
		std::vector<Transform> blending_;
	};

} // namespace colby::core::abi
