#pragma once

// the shared state a step acts on. this is the portion of rust's World the
// step loop already needs; asset, physics, script, ui and gameplay arenas are
// deferred with their owning steps and are documented in port.txt.

#include "core/abi/camera.hpp"
#include "core/abi/console.hpp"
#include "core/abi/cvar.hpp"
#include "core/abi/entity.hpp"
#include "core/abi/input.hpp"
#include "core/abi/net.hpp"
#include "core/api.hpp"
#include "core/time.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace colby::core::abi {

	/// the state host and game share.
	struct World {
		float time = 0.0F;
		float dt = STEP_SECONDS;
		std::uint64_t steps = 0;
		std::uint32_t reloads = 0;
		float aspect = 1.0F;
		bool editing = false;
		net::PeerId peer = net::PeerId::HOST;
		net::Aim aim = net::Aim::NONE;
		Input input;
		std::vector<console::Asked> asked;
		Camera camera = Camera::DEFAULT;
		Vec3 clear{0.0F};
		Vec3 light{-0.4F, -1.0F, -0.3F};
		Vec3 ambient{0.25F};
		Vec3 gravity{0.0F, -9.81F, 0.0F};
		bool quit = false;
		std::uint32_t owed_steps = 0;
		Entities entities;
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

	private:
		Camera camera_previous_ = Camera::DEFAULT;
		bool camera_snap_ = false;
		float interpolation_ = 1.0F;
	};

} // namespace colby::core::abi
