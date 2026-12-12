#pragma once

// the camera the renderer looks through.
//
// a look-at camera: a position, a point of interest, and an up vector, with
// the lens numbers beside it because depth of field is a property of the glass.

#include "core/abi/field.hpp"
#include "core/api.hpp"
#include "core/math.hpp"

#include <array>
#include <utility>

namespace colby::core::abi {

	/// the narrowest and widest vertical field of view that is accepted.
	inline constexpr std::pair<float, float> FOV_RANGE{0.1F, 3.0F};

	/// where the renderer looks from, and at what.
	struct Camera {
		/// where the camera is, in world space.
		Vec3 position{0.0F, 2.0F, 5.0F};

		/// what it is pointed at.
		Vec3 target{0.0F};

		/// which way is up; must not be parallel to the line of sight.
		Vec3 up{0.0F, 1.0F, 0.0F};

		/// vertical field of view, in radians.
		float fov_y = 1.0F;

		/// nothing closer than this is drawn.
		float near = 0.1F;

		/// nothing further than this is drawn.
		float far = 200.0F;

		/// how far away the lens is focused, in world units; nought is everything.
		float focus = 0.0F;

		/// how much nearer or further than focus a surface has to be to blur fully.
		float focus_range = 10.0F;

		/// how wide the blur gets at that distance, as a radius in pixels.
		float blur = 16.0F;

		/// three units back from the origin, looking at it.
		static const Camera DEFAULT;

		/// the view matrix: world space into camera space.
		[[nodiscard]] COLBY_CORE_API Mat4 view() const;

		/// the projection matrix: camera space into clip space.
		///
		/// right-handed, with a zero-to-one depth range and y up in clip space.
		/// @param aspect - the surface's width divided by its height
		[[nodiscard]] COLBY_CORE_API Mat4 projection(float aspect) const;

		/// both of the above, in the order the shader multiplies them.
		[[nodiscard]] COLBY_CORE_API Mat4 view_projection(float aspect) const;

		/// whether anything in the picture is out of focus.
		[[nodiscard]] constexpr bool is_focusing() const {
			return focus > 0.0F && blur > 0.0F;
		}

		/// which way the world lies through a point on the near plane.
		///
		/// @param ndc - normalized device coordinates, with x rightwards and y upwards
		/// @param aspect - the surface's width divided by its height
		/// @return a unit vector in world space
		[[nodiscard]] COLBY_CORE_API Vec3 direction(const Vec2& ndc, float aspect) const;

		/// the same, from a pixel in a window measured from the top left.
		///
		/// @param pixel - where in the surface
		/// @param viewport - how wide and how tall that surface is
		/// @return a unit vector in world space
		[[nodiscard]] COLBY_CORE_API Vec3 pixel_direction(const Vec2& pixel, const Vec2& viewport) const;

		/// places the camera on a sphere around its target.
		///
		/// @param yaw - radians around the up axis
		/// @param pitch - radians above the horizon
		/// @param distance - how far from the target to sit
		COLBY_CORE_API void orbit(float yaw, float pitch, float distance);

		/// this camera part of the way towards another one.
		///
		/// @param other - the camera at the far end
		/// @param t - zero for this one, one for the other
		[[nodiscard]] COLBY_CORE_API Camera lerp(const Camera& other, float t) const;

		[[nodiscard]] bool operator==(const Camera&) const = default;
	};

	inline const Camera Camera::DEFAULT{};

	/// the camera's fields, for an inspector, a reader and a writer.
	inline const std::array<Field<Camera>, 9> CAMERA_FIELDS{{
		COLBY_ABI_FIELD(Camera, position, Kind::Vec3(), "position", "where the camera is, in the world"),
		COLBY_ABI_FIELD(Camera, target, Kind::Vec3(), "target", "what it is pointed at"),
		COLBY_ABI_FIELD(Camera, up, Kind::Vec3(), "up", "which way is up; not along the line of sight"),
		COLBY_ABI_FIELD(Camera, fov_y, Kind::Float(), "fov_y", "the vertical field of view, in radians"),
		COLBY_ABI_FIELD(Camera, near, Kind::Float(), "near", "nothing closer than this is drawn"),
		COLBY_ABI_FIELD(Camera, far, Kind::Float(), "far", "nothing further than this is drawn"),
		COLBY_ABI_FIELD(Camera, focus, Kind::Float(), "focus",
						"how far away the lens is focused; nought is everything"),
		COLBY_ABI_FIELD(Camera, focus_range, Kind::Float(), "focus_range",
						"how far off that a surface is blurred all the way"),
		COLBY_ABI_FIELD(Camera, blur, Kind::Float(), "blur", "how wide the blur gets there, as a radius in pixels"),
	}};

} // namespace colby::core::abi
