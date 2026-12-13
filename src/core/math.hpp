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

		[[nodiscard]] inline float glam_length_squared(const Vec3& held) {
			return glam_dot(held, held);
		}

		[[nodiscard]] inline float glam_length(const Vec3& held) {
			return std::sqrt(glam_dot(held, held));
		}

		[[nodiscard]] inline float glam_distance(const Vec3& one, const Vec3& two) {
			return glam_length(one - two);
		}

		[[nodiscard]] inline Vec3 glam_abs(const Vec3& held) {
			return Vec3(std::abs(held.x), std::abs(held.y), std::abs(held.z));
		}

		/// glam Vec3::max_element's scalar ordering, x against (y against z).
		[[nodiscard]] inline float glam_max_element(const Vec3& held) {
			const auto maximum = [](float one, float two) {
				return one > two ? one : two;
			};
			return maximum(held.x, maximum(held.y, held.z));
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

		/// glam's quaternion conjugate; inverse() is exactly this for the
		/// normalized rotations glam expects.
		[[nodiscard]] inline Quat glam_quat_conjugate(const Quat& held) {
			return Quat(held.w, -held.x, -held.y, -held.z);
		}

		[[nodiscard]] inline Quat glam_quat_inverse(const Quat& held) {
			return glam_quat_conjugate(held);
		}

		/// quaternion multiplication in glam 0.33's sse2 association, decoded
		/// lane by lane. this is deliberately not glm::operator*: the grouping
		/// differs and physics comparisons are bit-exact.
		[[nodiscard]] inline Quat glam_quat_mul(const Quat& one, const Quat& two) {
			const float x = ((one.w * two.x) + (one.x * two.w)) + ((one.y * two.z) - (one.z * two.y));
			const float y = ((one.w * two.y) - (one.x * two.z)) + ((one.y * two.w) + (one.z * two.x));
			const float z = ((one.w * two.z) + (one.x * two.y)) + (-(one.y * two.x) + (one.z * two.w));
			const float w = ((one.w * two.w) - (one.x * two.x)) + (-(one.y * two.y) - (one.z * two.z));
			return Quat(w, x, y, z);
		}

		/// rotate a vector in the exact operation order of glam's mul_vec3a:
		/// v * (w*w - b²) + b * dot(v,b) * 2 + cross(b,v) * w * 2.
		[[nodiscard]] inline Vec3 glam_quat_mul_vec3(const Quat& rotation, const Vec3& vector) {
			const Vec3 part(rotation.x, rotation.y, rotation.z);
			const float width_squared = rotation.w * rotation.w;
			const float part_squared = glam_dot(part, part);
			const Vec3 first = vector * (width_squared - part_squared);
			const Vec3 second = part * (glam_dot(vector, part) * 2.0F);
			const Vec3 third = glam_cross(part, vector) * (rotation.w * 2.0F);
			return (first + second) + third;
		}

		/// the rotation matrix glam's Mat3::from_quat writes, column by column.
		[[nodiscard]] inline Mat3 glam_mat3_from_quat(const Quat& rotation) {
			const float x2 = rotation.x + rotation.x;
			const float y2 = rotation.y + rotation.y;
			const float z2 = rotation.z + rotation.z;
			const float xx = rotation.x * x2;
			const float xy = rotation.x * y2;
			const float xz = rotation.x * z2;
			const float yy = rotation.y * y2;
			const float yz = rotation.y * z2;
			const float zz = rotation.z * z2;
			const float wx = rotation.w * x2;
			const float wy = rotation.w * y2;
			const float wz = rotation.w * z2;

			return Mat3(Vec3(1.0F - (yy + zz), xy + wz, xz - wy), Vec3(xy - wz, 1.0F - (xx + zz), yz + wx),
						Vec3(xz + wy, yz - wx, 1.0F - (xx + yy)));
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

		/// rust f32::min: a nan on either side is ignored when the other side is a number.
		[[nodiscard]] inline float rust_min(float one, float two) {
			if (std::isnan(one)) {
				return two;
			}
			if (std::isnan(two)) {
				return one;
			}
			return one < two ? one : two;
		}

		/// rust f32::mul_add, written once so every callsite really is fma.
		[[nodiscard]] inline float rust_mul_add(float value, float mul, float add) {
			return std::fma(value, mul, add);
		}

		/// rust f32::midpoint on x86_64: widen, add in double precision, halve,
		/// then narrow once. scalar float addition first is not the same rounding.
		[[nodiscard]] inline float rust_midpoint(float one, float two) {
			return static_cast<float>((static_cast<double>(one) + static_cast<double>(two)) * 0.5);
		}

		/// glam Vec3::min_element's scalar ordering, x against (y against z).
		[[nodiscard]] inline float glam_min_element(const Vec3& held) {
			const auto minimum = [](float one, float two) {
				return one < two ? one : two;
			};
			return minimum(held.x, minimum(held.y, held.z));
		}

		[[nodiscard]] inline Vec3 glam_clamp(const Vec3& held, const Vec3& low, const Vec3& high) {
			return glam_min(glam_max(held, low), high);
		}

		[[nodiscard]] inline Vec3 glam_lerp(const Vec3& one, const Vec3& two, float amount) {
			return one * (1.0F - amount) + two * amount;
		}

		[[nodiscard]] inline Vec3 glam_midpoint(const Vec3& one, const Vec3& two) {
			return (one + two) * 0.5F;
		}

		[[nodiscard]] inline Vec3 glam_mul_add(const Vec3& value, const Vec3& mul, const Vec3& add) {
			return Vec3(rust_mul_add(value.x, mul.x, add.x), rust_mul_add(value.y, mul.y, add.y),
						rust_mul_add(value.z, mul.z, add.z));
		}

		[[nodiscard]] inline Vec3 glam_normalize_or_zero(const Vec3& held) {
			return glam_normalize_or(held, Vec3(0.0F));
		}

		/// glam Vec4::dot on sse2: pairwise as (x*x+z*z)+(y*y+w*w).
		[[nodiscard]] inline float glam_dot4(const Vec4& one, const Vec4& two) {
			const float xx = one.x * two.x;
			const float yy = one.y * two.y;
			const float zz = one.z * two.z;
			const float ww = one.w * two.w;
			return (xx + zz) + (yy + ww);
		}

		/// glam Quat::normalize: a lane-wise division by the square root of
		/// the sse2 pair-summed length. not a reciprocal multiply.
		[[nodiscard]] inline Quat glam_quat_normalize(const Quat& held) {
			const Vec4 lanes(held.x, held.y, held.z, held.w);
			const float length = std::sqrt(glam_dot4(lanes, lanes));
			return Quat(held.w / length, held.x / length, held.y / length, held.z / length);
		}

		/// glam Quat::from_scaled_axis: zero is identity, otherwise the vector
		/// is divided by its length first and the unit axis is multiplied by the
		/// half-angle sine. scaling sin/length once is not the same rounding.
		[[nodiscard]] inline Quat glam_quat_from_scaled_axis(const Vec3& axis) {
			const float length = glam_length(axis);
			if (length == 0.0F) {
				return Quat(1.0F, 0.0F, 0.0F, 0.0F);
			}

			const float sine = std::sin(length * 0.5F);
			const Vec3 unit(axis.x / length, axis.y / length, axis.z / length);
			return Quat(std::cos(length * 0.5F), unit.x * sine, unit.y * sine, unit.z * sine);
		}

		/// glam Mat3 * Vec3, column accumulation in order.
		[[nodiscard]] inline Vec3 glam_mat3_mul_vec3(const Mat3& matrix, const Vec3& vector) {
			Vec3 result = matrix[0] * vector.x;
			result = result + matrix[1] * vector.y;
			result = result + matrix[2] * vector.z;
			return result;
		}

		[[nodiscard]] inline Mat3 glam_mat3_transpose(const Mat3& matrix) {
			return Mat3(Vec3(matrix[0].x, matrix[1].x, matrix[2].x), Vec3(matrix[0].y, matrix[1].y, matrix[2].y),
						Vec3(matrix[0].z, matrix[1].z, matrix[2].z));
		}

		/// glam Mat3 * Mat3, each output column independently accumulated.
		[[nodiscard]] inline Mat3 glam_mat3_mul(const Mat3& one, const Mat3& two) {
			return Mat3(glam_mat3_mul_vec3(one, two[0]), glam_mat3_mul_vec3(one, two[1]),
						glam_mat3_mul_vec3(one, two[2]));
		}

		[[nodiscard]] inline Mat3 glam_mat3_add(const Mat3& one, const Mat3& two) {
			return Mat3(one[0] + two[0], one[1] + two[1], one[2] + two[2]);
		}

		[[nodiscard]] inline Mat3 glam_mat3_sub(const Mat3& one, const Mat3& two) {
			return Mat3(one[0] - two[0], one[1] - two[1], one[2] - two[2]);
		}

		[[nodiscard]] inline float glam_mat3_determinant(const Mat3& matrix) {
			return glam_dot(matrix[2], glam_cross(matrix[0], matrix[1]));
		}

		[[nodiscard]] inline Mat3 glam_mat3_inverse(const Mat3& matrix) {
			const Vec3 first = glam_cross(matrix[1], matrix[2]);
			const Vec3 second = glam_cross(matrix[2], matrix[0]);
			const Vec3 third = glam_cross(matrix[0], matrix[1]);
			const float determinant = glam_dot(matrix[2], third);
			const float reciprocal = 1.0F / determinant;
			return glam_mat3_transpose(Mat3(first * reciprocal, second * reciprocal, third * reciprocal));
		}

		[[nodiscard]] inline Mat3 glam_mat3_from_diagonal(const Vec3& diagonal) {
			return Mat3(Vec3(diagonal.x, 0.0F, 0.0F), Vec3(0.0F, diagonal.y, 0.0F), Vec3(0.0F, 0.0F, diagonal.z));
		}

		[[nodiscard]] inline Mat3 glam_mat3_from_mat4(const Mat4& matrix) {
			return Mat3(Vec3(matrix[0]), Vec3(matrix[1]), Vec3(matrix[2]));
		}

		/// glam Mat4::from_scale_rotation_translation, with the same quaternion
		/// expansion as Mat3::from_quat and independent column scaling.
		[[nodiscard]] inline Mat4 glam_mat4_from_scale_rotation_translation(const Vec3& scale, const Quat& rotation,
																			const Vec3& translation) {
			const Mat3 turned = glam_mat3_from_quat(rotation);
			return Mat4(Vec4(turned[0] * scale.x, 0.0F), Vec4(turned[1] * scale.y, 0.0F),
						Vec4(turned[2] * scale.z, 0.0F), Vec4(translation, 1.0F));
		}

		/// glam Mat4::transform_point3: x axis times x, then y, then z, then w.
		[[nodiscard]] inline Vec3 glam_mat4_transform_point3(const Mat4& matrix, const Vec3& point) {
			Vec4 result = matrix[0] * point.x;
			result = result + matrix[1] * point.y;
			result = result + matrix[2] * point.z;
			result = result + matrix[3];
			return Vec3(result.x, result.y, result.z);
		}

		/// whether every matrix lane is finite, the property glam's is_finite reports.
		[[nodiscard]] inline bool glam_mat4_is_finite(const Mat4& matrix) {
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					if (!std::isfinite(matrix[column][row])) {
						return false;
					}
				}
			}
			return true;
		}

		/// glam Mat4::inverse on x86_64, transcribed lane by lane from the
		/// sse2 implementation. matrices are column-major: x/y/z/w below are
		/// columns and the digit is the row inside the column.
		[[nodiscard]] inline Mat4 glam_mat4_inverse(const Mat4& matrix) {
			const Vec4 x = matrix[0];
			const Vec4 y = matrix[1];
			const Vec4 z = matrix[2];
			const Vec4 w = matrix[3];

			const auto subtract = [](float one, float two) {
				return one - two;
			};
			const auto factors = [&subtract](const Vec4& yv, const Vec4& zv, const Vec4& wv, int lower, int upper) {
				Vec4 out;
				for (int lane = 0; lane < 4; ++lane) {
					const bool third = lane >= 2;
					const float a = third ? yv[lower] : zv[lower];
					const float b = lane == 3 ? zv[upper] : wv[upper];
					const float c = lane == 3 ? zv[lower] : wv[lower];
					const float d = third ? yv[upper] : zv[upper];
					out[lane] = subtract(a * b, c * d);
				}
				return out;
			};

			const Vec4 fac0 = factors(y, z, w, 2, 3);
			const Vec4 fac1 = factors(y, z, w, 1, 3);
			const Vec4 fac2 = factors(y, z, w, 1, 2);
			const Vec4 fac3 = factors(y, z, w, 0, 3);
			const Vec4 fac4 = factors(y, z, w, 0, 2);
			const Vec4 fac5 = factors(y, z, w, 0, 1);

			const Vec4 vec0(y[0], x[0], x[0], x[0]);
			const Vec4 vec1(y[1], x[1], x[1], x[1]);
			const Vec4 vec2(y[2], x[2], x[2], x[2]);
			const Vec4 vec3(y[3], x[3], x[3], x[3]);
			const Vec4 sign_a(1.0F, -1.0F, 1.0F, -1.0F);
			const Vec4 sign_b(-1.0F, 1.0F, -1.0F, 1.0F);

			const Vec4 inv0 = sign_b * ((vec1 * fac0 - vec2 * fac1) + vec3 * fac2);
			const Vec4 inv1 = sign_a * ((vec0 * fac0 - vec2 * fac3) + vec3 * fac4);
			const Vec4 inv2 = sign_b * ((vec0 * fac1 - vec1 * fac3) + vec3 * fac5);
			const Vec4 inv3 = sign_a * ((vec0 * fac2 - vec1 * fac4) + vec2 * fac5);

			const Vec4 leading(inv0.x, inv1.x, inv2.x, inv3.x);
			const float determinant = glam_dot4(x, leading);
			const float reciprocal = 1.0F / determinant;
			return Mat4(inv0 * reciprocal, inv1 * reciprocal, inv2 * reciprocal, inv3 * reciprocal);
		}

	} // namespace detail

} // namespace colby::core
