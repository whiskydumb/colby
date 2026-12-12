#include "core/abi/camera.hpp"

#include <cmath>

namespace colby::core::abi {

	namespace {

		/// glam's column-major matrix-vector multiplication, with its exact
		/// accumulation order: x axis first, then y, z and w.
		[[nodiscard]] Vec4 multiply_vec4(const Mat4& matrix, const Vec4& vector) {
			Vec4 held = matrix[0] * vector.x;
			held = held + matrix[1] * vector.y;
			held = held + matrix[2] * vector.z;
			held = held + matrix[3] * vector.w;
			return held;
		}

		/// glam's matrix multiplication: every column of the right side through the left.
		[[nodiscard]] Mat4 multiply_mat4(const Mat4& left, const Mat4& right) {
			return {multiply_vec4(left, right[0]), multiply_vec4(left, right[1]), multiply_vec4(left, right[2]),
					multiply_vec4(left, right[3])};
		}

	} // namespace

	Mat4 Camera::view() const {
		const Vec3 forward = ::colby::core::detail::glam_normalized(target - position);
		const Vec3 side = ::colby::core::detail::glam_normalized(::colby::core::detail::glam_cross(forward, up));
		const Vec3 upward = ::colby::core::detail::glam_cross(side, forward);

		return {Vec4(side.x, upward.x, -forward.x, 0.0F), Vec4(side.y, upward.y, -forward.y, 0.0F),
				Vec4(side.z, upward.z, -forward.z, 0.0F),
				Vec4(-::colby::core::detail::glam_dot(position, side),
					 -::colby::core::detail::glam_dot(position, upward),
					 ::colby::core::detail::glam_dot(position, forward), 1.0F)};
	}

	Mat4 Camera::projection(float aspect) const {
		const float held_fov = ::colby::core::detail::rust_clamp(fov_y, FOV_RANGE.first, FOV_RANGE.second);
		const float held_aspect = ::colby::core::detail::rust_max(aspect, 0.001F);
		const float held_near = ::colby::core::detail::rust_max(near, 0.001F);
		const float held_far = ::colby::core::detail::rust_max(far, near + 0.001F);

		// glam's directx perspective: right-handed, zero-to-one depth, y up.
		// the cotangent is deliberately cos/sin rather than 1/tan because the
		// rust port's golden bits come from exactly that expression.
		const float half_fov = 0.5F * held_fov;
		const float sin_fov = std::sin(half_fov);
		const float cos_fov = std::cos(half_fov);
		const float height = cos_fov / sin_fov;
		const float xx = height / held_aspect;
		const float yy = height;
		const float z_range_inverse = 1.0F / (held_far - held_near);
		const float zz = -held_far * z_range_inverse;
		const float tz = (-held_near * held_far) * z_range_inverse;
		const float zw = -1.0F;

		return {Vec4(xx, 0.0F, 0.0F, 0.0F), Vec4(0.0F, yy, 0.0F, 0.0F), Vec4(0.0F, 0.0F, zz, zw),
				Vec4(0.0F, 0.0F, tz, 0.0F)};
	}

	Mat4 Camera::view_projection(float aspect) const {
		return multiply_mat4(projection(aspect), view());
	}

	Vec3 Camera::direction(const Vec2& ndc, float aspect) const {
		const Vec3 forward = ::colby::core::detail::glam_normalize_or(target - position, Vec3(0.0F, 0.0F, -1.0F));
		const Vec3 right = ::colby::core::detail::glam_normalize_or(::colby::core::detail::glam_cross(forward, up),
																	Vec3(1.0F, 0.0F, 0.0F));
		const Vec3 upward = ::colby::core::detail::glam_cross(right, forward);

		const float half_height =
			std::tan(::colby::core::detail::rust_clamp(fov_y, FOV_RANGE.first, FOV_RANGE.second) * 0.5F);
		const float half_width = half_height * ::colby::core::detail::rust_max(aspect, 0.001F);

		return ::colby::core::detail::glam_normalize_or(
			forward + right * (ndc.x * half_width) + upward * (ndc.y * half_height), forward);
	}

	Vec3 Camera::pixel_direction(const Vec2& pixel, const Vec2& viewport) const {
		const Vec2 size = ::colby::core::detail::glam_max(viewport, Vec2(1.0F));
		const Vec2 ndc(std::fma(pixel.x / size.x, 2.0F, -1.0F), std::fma(pixel.y / size.y, -2.0F, 1.0F));

		return direction(ndc, size.x / size.y);
	}

	void Camera::orbit(float yaw, float pitch, float distance) {
		const float held_pitch = ::colby::core::detail::rust_clamp(pitch, -1.55F, 1.55F);
		const float held_distance = ::colby::core::detail::rust_max(distance, 0.01F);
		const float flat = std::cos(held_pitch) * held_distance;

		position =
			target + Vec3(flat * std::sin(yaw), std::sin(held_pitch) * ::colby::core::detail::rust_max(distance, 0.01F),
						  flat * std::cos(yaw));
	}

	Camera Camera::lerp(const Camera& other, float t) const {
		if (t <= 0.0F || *this == other) {
			return *this;
		}
		if (t >= 1.0F) {
			return other;
		}

		Camera held = other;
		held.position = position * (1.0F - t) + other.position * t;
		held.target = target * (1.0F - t) + other.target * t;
		held.fov_y = std::fma(other.fov_y - fov_y, t, fov_y);
		held.focus = std::fma(other.focus - focus, t, focus);
		held.focus_range = std::fma(other.focus_range - focus_range, t, focus_range);
		held.blur = std::fma(other.blur - blur, t, blur);
		return held;
	}

} // namespace colby::core::abi
