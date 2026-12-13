#pragma once

// what the solver draws about itself when somebody asks: body outlines,
// contacts and normals, joint anchors, and waterlines. everything lands in
// world.debug as line records; nothing here knows what a pipeline is.

namespace colby::core::abi {
	struct World;
}

namespace colby::physics {

	class Simulation;

	namespace debug {

		/// the console variable that outlines every body.
		inline constexpr const char* SHAPES = "phys.draw_shapes";

		/// the console variable that marks every contact and its normal.
		inline constexpr const char* CONTACTS = "phys.draw_contacts";

		/// the console variable that marks every joint and its two anchors.
		inline constexpr const char* JOINTS = "phys.draw_joints";

		/// the console variable that draws every fluid and its waterline.
		inline constexpr const char* WATER = "phys.draw_water";

		/// draws whatever the console has asked for.
		///
		/// called at the end of a step, after the solver has run: what it draws
		/// is then the world the next frame will show rather than the one the
		/// last frame did.
		void draw(core::abi::World& world, const Simulation& simulation);

	} // namespace debug

} // namespace colby::physics
