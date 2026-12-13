#pragma once

// what a fluid does to what is in it: a push up, and two drags.

#include "core/abi/physics.hpp"
#include "core/abi/water.hpp"
#include "core/math.hpp"

#include <cstddef>

namespace colby::physics::buoyancy {

	using core::Vec3;
	using core::abi::Bodies;
	using core::abi::Body;
	using core::abi::BodyId;
	using core::abi::Water;

	/// how many cells a box is cut into to find how much of it is under.
	inline constexpr std::size_t CELLS = 8;

	namespace detail {
		/// the smallest span, volume or speed worth doing arithmetic about.
		inline constexpr float TINY = 1.0e-6F;
	} // namespace detail

	/// what a shape displaces, and where the push for it lands.
	struct Displaced {
		/// how much of the shape is under the surface, in cubic units.
		float volume = 0.0F;

		/// the whole shape's volume, for the drags to take a fraction of.
		float total = 0.0F;

		/// the middle of the submerged part, in world space.
		Vec3 center = Vec3(0.0F);

		/// whether any of it is under.
		[[nodiscard]] bool any() const {
			return volume > detail::TINY;
		}

		/// how much of the shape is under, from nothing to all of it.
		[[nodiscard]] float fraction() const;

		[[nodiscard]] bool operator==(const Displaced&) const = default;
	};

	/// how much of a body is under a level surface, and where the middle of it is.
	[[nodiscard]] Displaced displaced(const Body& body, float surface);

	/// the area a body presents to a flow, in square units.
	[[nodiscard]] float area(const Body& body, const Vec3& through);

	/// what one fluid does to one body this step.
	bool float_body(Bodies& bodies, BodyId id, const Water& water, float surface, const Vec3& gravity, float dt);

} // namespace colby::physics::buoyancy
