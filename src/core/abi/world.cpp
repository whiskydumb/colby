#include "core/abi/world.hpp"

namespace colby::core::abi {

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
		camera_previous_ = camera;
		camera_snap_ = false;
	}

	void World::settle() {
		entities.settle();

		// guarded, unlike advance: settling every step unconditionally would
		// leave camera_previous equal to camera at every render, which is the
		// camera never being interpolated again.
		if (camera_snap_) {
			camera_previous_ = camera;
			camera_snap_ = false;
		}
	}

} // namespace colby::core::abi
