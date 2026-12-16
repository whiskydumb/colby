#include "core/abi/character.hpp"

#include "core/abi/world.hpp"

#include <limits>
#include <optional>

namespace colby::core::abi {
	namespace {

		/// how far a moving box is kept off whatever it lands on.
		constexpr float SKIN = 1.0e-3F;

		/// how many surfaces one move may slide along before it gives up.
		constexpr std::size_t MAX_SLIDES = 4;

		/// how far below itself a box looks for ground, in units.
		constexpr float PROBE = 0.06F;

		[[nodiscard]] Vec3 unit_y() {
			return {0.0F, 1.0F, 0.0F};
		}

		/// what a downward probe found.
		struct Ground {
			Vec3 position = Vec3(0.0F);
			bool grounded = false;
			Vec3 normal = Vec3(0.0F);
			BodyId body;
		};

		/// what the sliding sweep came to.
		struct Slid {
			Vec3 position = Vec3(0.0F);
			Vec3 velocity = Vec3(0.0F);
			std::uint32_t slides = 0;
		};

		/// one sweep of the box, blind to what the move is blind to.
		[[nodiscard]] TraceResult cast(const World& world, const Motion& motion, const Vec3& from, const Vec3& to) {
			TraceInfo info = TraceInfo::swept(from, to, motion.extents).layered(motion.layers);
			for (const BodyId body : motion.ignored()) {
				info = info.ignoring(body);
			}
			return world.trace_box(info);
		}

		/// slides a box along everything it runs into.
		[[nodiscard]] Slid slide(const World& world, const Motion& motion, const Vec3& from, const Vec3& velocity) {
			Slid out{
				.position = from,
				.velocity = velocity,
				.slides = 0,
			};
			Vec3 remaining = velocity * motion.dt;

			for (std::size_t index = 0; index < MAX_SLIDES; ++index) {
				if (colby::core::detail::glam_length_squared(remaining) <= std::numeric_limits<float>::epsilon()) {
					break;
				}

				const TraceResult result = cast(world, motion, out.position, out.position + remaining);
				out.position = result.end;

				if (!result.hit) {
					return out;
				}

				out.position += result.normal * SKIN;
				remaining = detail::clip(remaining * (1.0F - result.fraction), result.normal);
				out.velocity = detail::clip(out.velocity, result.normal);
				out.slides += 1U;
			}

			return out;
		}

		/// tries the same move again from a lip's height up.
		[[nodiscard]] std::optional<Vec3> climb(const World& world, const Motion& motion, const Vec3& flat) {
			const Vec3 lift = unit_y() * motion.step;

			if (motion.step <= 0.0F) {
				return std::nullopt;
			}

			const TraceResult up = cast(world, motion, motion.position, motion.position + lift);
			const Vec3 raised = up.end - unit_y() * SKIN;
			const Slid across = slide(world, motion, raised, motion.velocity);
			const TraceResult down = cast(world, motion, across.position, across.position - lift - unit_y() * PROBE);

			if (!down.hit || down.normal.y < motion.ground) {
				return std::nullopt;
			}

			const Vec3 landed = down.end + unit_y() * SKIN;
			const Vec3 gained = (landed - flat) * Vec3(1.0F, 0.0F, 1.0F);
			if (colby::core::detail::glam_length_squared(gained) > SKIN * SKIN) {
				return landed;
			}
			return std::nullopt;
		}

		/// looks for ground under a box, and pulls it down onto what it finds.
		[[nodiscard]] Ground probe(const World& world, const Motion& motion, const Vec3& position) {
			const Vec3 above = position + unit_y() * PROBE;
			const TraceResult result = cast(world, motion, above, position - unit_y() * PROBE);

			if (!result.hit || result.normal.y < motion.ground) {
				return Ground{
					.position = position,
					.grounded = false,
					.normal = Vec3(0.0F),
					.body = BodyId::NONE,
				};
			}

			return Ground{
				.position = result.started_solid ? position : result.end + unit_y() * SKIN,
				.grounded = true,
				.normal = result.normal,
				.body = result.body,
			};
		}

	} // namespace

	Moved move_and_slide(const World& world, const Motion& motion) {
		const Ground below = probe(world, motion, motion.position);
		const Slid flat = slide(world, motion, motion.position, motion.velocity);

		std::optional<Vec3> climbed;
		if (flat.slides > 0U && below.grounded) {
			climbed = climb(world, motion, flat.position);
		}

		const bool stepped = climbed.has_value();
		const Vec3 position = climbed.value_or(flat.position);
		const Ground ground = probe(world, motion, position);

		return Moved{
			.position = ground.position,
			.velocity = flat.velocity,
			.grounded = ground.grounded,
			.ground_normal = ground.normal,
			.ground_body = ground.body,
			.slides = flat.slides,
			.stepped = stepped,
		};
	}

} // namespace colby::core::abi
