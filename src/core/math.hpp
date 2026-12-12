#pragma once

// the math library, re-exported so that no other crate needs a dependency on
// it and everything agrees on one Vec3.
//
// @note: glm and glam are both column-major, and both index a matrix as
// matrix[column][row]. the differences that matter at a port boundary are
// spelling differences: glam's vector methods are often free functions in
// glm (glm::dot, glm::length, glm::normalize), and glm's quaternion
// constructor takes w,x,y,z while glam's usual constructor spells the vector
// part first. the aliases below are the one place where the library is
// chosen; they are not an abstraction over its api.

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <optional>

namespace colby::core {

	using Vec2 = glm::vec2;
	using Vec3 = glm::vec3;
	using Vec4 = glm::vec4;
	using Quat = glm::quat;
	using Mat3 = glm::mat3;
	using Mat4 = glm::mat4;

	namespace detail {

		// scalar vector operations written in glam 0.33's exact operation order.
		// glm's operators are componentwise the same arithmetic, but the camera
		// and tangent ports are bit-compared against rust, so the operations whose
		// grouping matters are spelled out once here rather than trusting that the
		// two libraries happen to agree forever.

		[[nodiscard]] inline float glam_dot(const Vec3& one, const Vec3& two) {
			return (one.x * two.x) + (one.y * two.y) + (one.z * two.z);
		}

		[[nodiscard]] inline Vec3 glam_cross(const Vec3& one, const Vec3& two) {
			return Vec3(one.y * two.z - two.y * one.z, one.z * two.x - two.z * one.x, one.x * two.y - two.x * one.y);
		}

		[[nodiscard]] inline float glam_length(const Vec3& held) {
			return std::sqrt(glam_dot(held, held));
		}

		[[nodiscard]] inline float glam_length_recip(const Vec3& held) {
			return 1.0F / glam_length(held);
		}

		[[nodiscard]] inline Vec3 glam_normalized(const Vec3& held) {
			return held * glam_length_recip(held);
		}

		[[nodiscard]] inline Vec3 glam_normalize_or(const Vec3& held, const Vec3& fallback) {
			const float reciprocal = glam_length_recip(held);
			if (std::isfinite(reciprocal) && reciprocal > 0.0F) {
				return held * reciprocal;
			}
			return fallback;
		}

		[[nodiscard]] inline std::optional<Vec3> glam_try_normalize(const Vec3& held) {
			const float reciprocal = glam_length_recip(held);
			if (std::isfinite(reciprocal) && reciprocal > 0.0F) {
				return held * reciprocal;
			}
			return std::nullopt;
		}

		[[nodiscard]] inline bool glam_is_finite(const Vec3& held) {
			return std::isfinite(held.x) && std::isfinite(held.y) && std::isfinite(held.z);
		}

		[[nodiscard]] inline float glam_signum(float held) {
			if (std::isnan(held)) {
				return held;
			}
			return std::copysign(1.0F, held);
		}

		/// glam's pixar orthonormal basis fallback, with the same association of
		/// every product and sum.
		[[nodiscard]] inline Vec3 glam_any_orthonormal_vector(const Vec3& normal) {
			const float sign = glam_signum(normal.z);
			const float a = -1.0F / (sign + normal.z);
			const float b = (normal.x * normal.y) * a;
			return Vec3(b, sign + ((normal.y * normal.y) * a), -normal.y);
		}

		[[nodiscard]] inline Vec3 glam_min(const Vec3& one, const Vec3& two) {
			return Vec3(one.x < two.x ? one.x : two.x, one.y < two.y ? one.y : two.y, one.z < two.z ? one.z : two.z);
		}

		[[nodiscard]] inline Vec3 glam_max(const Vec3& one, const Vec3& two) {
			return Vec3(one.x > two.x ? one.x : two.x, one.y > two.y ? one.y : two.y, one.z > two.z ? one.z : two.z);
		}

		[[nodiscard]] inline Vec2 glam_max(const Vec2& one, const Vec2& two) {
			return Vec2(one.x > two.x ? one.x : two.x, one.y > two.y ? one.y : two.y);
		}

		/// rust f32::clamp: comparisons only, so a nan input stays nan.
		[[nodiscard]] inline float rust_clamp(float held, float low, float high) {
			if (held < low) {
				return low;
			}
			if (held > high) {
				return high;
			}
			return held;
		}

		/// rust f32::max: a nan on either side is ignored when the other side is a number.
		[[nodiscard]] inline float rust_max(float one, float two) {
			if (std::isnan(one)) {
				return two;
			}
			if (std::isnan(two)) {
				return one;
			}
			return one > two ? one : two;
		}

	} // namespace detail

} // namespace colby::core
