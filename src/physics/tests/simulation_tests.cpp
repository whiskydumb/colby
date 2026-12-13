#include "physics/simulation.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <string_view>
#include <vector>

namespace {

	using colby::core::Vec3;
	using colby::core::abi::Body;
	using colby::core::abi::BodyId;
	using colby::core::abi::BodyKind;
	using colby::core::abi::Joint;
	using colby::core::abi::Shape;
	using colby::core::abi::Transform;
	using colby::core::abi::Water;
	using colby::core::abi::World;
	using colby::physics::Simulation;

	struct Expected {
		std::string_view label;
		int step;
		int ordinal;
		std::array<std::uint32_t, 13> bits;
		std::uint32_t sleeping;
	};

	constexpr std::array GOLDEN{
		Expected{
			.label = "drop",
			.step = 1,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FFFA6CCU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "drop",
			.step = 2,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FFEF47BU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "drop",
			.step = 10,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FECE47AU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBFD0222DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "drop",
			.step = 60,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE403EU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "drop",
			.step = 120,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE403EU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "drop",
			.step = 240,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE403EU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 1,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE9B30U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 1,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FC23628U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 1,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x402262C2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 2,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE9B30U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xB2800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 2,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FC183D7U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 2,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x40220999U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 10,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE55E2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBA433200U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 10,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FBEF337U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBA926500U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 10,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x401F0CD5U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBA926580U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "stack",
			.step = 60,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE302AU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 60,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FBEE7F8U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 60,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x401F21FAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 120,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE302AU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 120,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FBEE7F8U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 120,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x401F21FAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 360,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3EFE302AU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 360,
			.ordinal = 1,
			.bits =
				{
					0x00000000U,
					0x3FBEE7F8U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "stack",
			.step = 360,
			.ordinal = 2,
			.bits =
				{
					0x00000000U,
					0x401F21FAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 1,
		},
		Expected{
			.label = "ball",
			.step = 1,
			.ordinal = 0,
			.bits =
				{
					0x3D08659EU,
					0x3F3F4D98U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xBD083C57U,
					0x3F7FDBBEU,
					0x3FFFBE87U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC07F7D31U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "ball",
			.step = 2,
			.ordinal = 0,
			.bits =
				{
					0x3D88542DU,
					0x3F3DE8F5U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xBD88064EU,
					0x3F7F6F4AU,
					0x3FFF7D1FU,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC07EFAA5U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "ball",
			.step = 10,
			.ordinal = 0,
			.bits =
				{
					0x3EA9BB52U,
					0x3F19C8F5U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xBEA5C343U,
					0x3F723649U,
					0x3FFD7435U,
					0xBFD0222DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC07AEF9BU,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "ball",
			.step = 60,
			.ordinal = 0,
			.bits =
				{
					0x3FF546D0U,
					0x3EFD70A2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xBF6F27E2U,
					0xBEB6A718U,
					0x3FEC00E2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC06E6329U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "ball",
			.step = 120,
			.ordinal = 0,
			.bits =
				{
					0x406C1EAFU,
					0x3EFD70A2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F0D5F49U,
					0xBF556C9AU,
					0x3FDA7109U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC05CA5E6U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "ball",
			.step = 180,
			.ordinal = 0,
			.bits =
				{
					0x40AA9411U,
					0x3EFD70A2U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F4855F9U,
					0x3F1F60F1U,
					0x3FCA2FBCU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0xC04C3A91U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 1,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x40931CE6U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 2,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x4092F052U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 10,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x408E6C52U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBFD0222DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 60,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x403FEF90U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x38546000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 120,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x403FEF9CU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x36A30000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "rope",
			.step = 600,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x403FEF9CU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x36A30000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 1,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x403FD366U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBE2741BAU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 2,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x403F7A3DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBEA72C57U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 10,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x4036723DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0xBFD0222DU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 60,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FF6CB72U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x3E25D87EU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 120,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FFF8A71U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x3C5627ADU,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
		Expected{
			.label = "float",
			.step = 240,
			.ordinal = 0,
			.bits =
				{
					0x00000000U,
					0x3FFFFFF6U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x3F800000U,
					0x00000000U,
					0x36B65153U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
					0x00000000U,
				},
			.sleeping = 0,
		},
	};

	[[nodiscard]] std::uint32_t bits(float value) {
		return std::bit_cast<std::uint32_t>(value);
	}

	void check(const World& world, BodyId id, std::string_view label, int step, int ordinal) {
		const Body* body = world.bodies.get(id);
		REQUIRE(body != nullptr);

		for (const Expected& expected : GOLDEN) {
			if (expected.label != label || expected.step != step || expected.ordinal != ordinal) {
				continue;
			}

			const Vec3 p = body->transform.position;
			const auto r = body->transform.rotation;
			const Vec3 v = body->velocity;
			const Vec3 a = body->angular;
			const std::array actual{
				bits(p.x), bits(p.y), bits(p.z), bits(r.x), bits(r.y), bits(r.z), bits(r.w),
				bits(v.x), bits(v.y), bits(v.z), bits(a.x), bits(a.y), bits(a.z),
			};
			CAPTURE(label);
			CAPTURE(step);
			CAPTURE(ordinal);
			for (std::size_t index = 0; index < actual.size(); ++index) {
				CAPTURE(index);
				CHECK(actual[index] == expected.bits[index]);
			}
			CHECK(static_cast<std::uint32_t>(body->sleeping) == expected.sleeping);
			return;
		}

		FAIL("missing golden row");
	}

	void settle(World& world, Simulation& simulation, int steps, std::string_view label,
				const std::vector<BodyId>& ids) {
		for (int step = 1; step <= steps; ++step) {
			simulation.step(world);
			world.bodies.end_step();
			if (step == 1 || step == 2 || step == 10 || step == 60 || step == 120 || step == steps) {
				for (std::size_t ordinal = 0; ordinal < ids.size(); ++ordinal) {
					check(world, ids[ordinal], label, step, static_cast<int>(ordinal));
				}
			}
		}
	}

	BodyId ground(World& world) {
		return world.bodies.spawn(Body::create(BodyKind::Static, Shape::cuboid(Vec3(20.0F, 0.5F, 20.0F)),
											   Transform::at(Vec3(0.0F, -0.5F, 0.0F))));
	}

	[[nodiscard]] World wired(Simulation& simulation) {
		World world;
		world.install_physics(simulation.table());
		return world;
	}

} // namespace

TEST_CASE("simulation golden: a dropped box matches rust bit for bit") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId brick = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 2.0F, 0.0F)), 1.0F));
	settle(world, simulation, 240, "drop", {brick});
}

TEST_CASE("simulation golden: a three-box stack matches rust bit for bit") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	std::vector<BodyId> stack;
	for (std::uint32_t level = 0; level < 3; ++level) {
		const float height = colby::core::detail::rust_mul_add(static_cast<float>(level), 1.02F, 0.5F);
		stack.push_back(world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, height, 0.0F)), 1.0F)));
	}
	settle(world, simulation, 360, "stack", stack);
}

TEST_CASE("simulation golden: a rolling ball matches rust bit for bit") {
	Simulation simulation;
	World world = wired(simulation);
	ground(world);
	const BodyId ball =
		world.bodies.spawn(Body::dynamic(Shape::ball(0.5F), Transform::at(Vec3(0.0F, 0.75F, 0.0F)), 1.0F)
							   .moving(Vec3(2.0F, 0.0F, 0.0F), Vec3(0.0F, 0.0F, -4.0F)));
	settle(world, simulation, 180, "ball", {ball});
}

TEST_CASE("simulation golden: a rope matches rust bit for bit") {
	Simulation simulation;
	World world = wired(simulation);
	const Vec3 hook(0.0F, 5.0F, 0.0F);
	const BodyId hanging = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 4.6F, 0.0F)), 1.0F));
	world.join(Joint::rope(hanging, BodyId::NONE, {Vec3(0.0F), hook}, 2.0F));
	settle(world, simulation, 600, "rope", {hanging});
}

TEST_CASE("simulation golden: a floating crate matches rust bit for bit") {
	Simulation simulation;
	World world = wired(simulation);
	Body pool_body = Body::create(BodyKind::Static, Shape::cuboid(Vec3(4.0F, 2.0F, 4.0F)), Transform::IDENTITY);
	pool_body.water = Water::pool();
	world.bodies.spawn(pool_body);
	const BodyId brick = world.bodies.spawn(Body::dynamic(Shape::UNIT, Transform::at(Vec3(0.0F, 3.0F, 0.0F)), 1.0F));
	settle(world, simulation, 240, "float", {brick});
}
