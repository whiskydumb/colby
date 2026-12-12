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

namespace colby::core {

	using Vec2 = glm::vec2;
	using Vec3 = glm::vec3;
	using Vec4 = glm::vec4;
	using Quat = glm::quat;
	using Mat3 = glm::mat3;
	using Mat4 = glm::mat4;

} // namespace colby::core
