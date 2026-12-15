#include "runtime/sparks.hpp"

#include "core/random.hpp"

#include <cmath>
#include <numbers>

namespace colby::runtime::sparks {

	namespace {
		using core::Random;
		using core::Vec3;
		using core::abi::Emitter;
		using core::abi::EmitterKind;
		using core::abi::EntityId;
		using core::abi::Spark;
		using core::abi::Transform;
		using core::abi::World;

		constexpr std::uint64_t MIX = 0x9E3779B97F4A7C15ULL;
		constexpr float SPACE = 4294967300.0F;
		constexpr float TAU = 6.2831855F;
		constexpr float PI = std::numbers::pi_v<float>;

		[[nodiscard]] float unit(Random& random) {
			return static_cast<float>(random.draw() >> 32U) / SPACE;
		}

		[[nodiscard]] float spread(float share, Random& random) {
			return std::fma(core::detail::rust_clamp(share, 0.0F, 1.0F), -unit(random), 1.0F);
		}

		[[nodiscard]] std::uint32_t whole(float count) {
			const float clamped = core::detail::rust_clamp(count, 0.0F, static_cast<float>(UINT16_MAX));
			return std::isnan(clamped) ? 0U : static_cast<std::uint32_t>(clamped);
		}

		[[nodiscard]] bool throws(EmitterKind kind) {
			return kind == EmitterKind::Point || kind == EmitterKind::Cone;
		}

		void sweep(World& world) {
			world.sparks.sweep([&world](EntityId owner) {
				const Emitter* emitter = world.entities.emitter(owner);
				return emitter != nullptr && throws(emitter->kind);
			});
		}

		void drift(World& world, float dt) {
			for (Spark& spark : world.sparks.live_mut()) {
				const Emitter* emitter = world.entities.emitter(spark.owner);
				if (emitter == nullptr) {
					continue;
				}
				spark.velocity += world.gravity * emitter->gravity * dt;
				const float kept = 1.0F - core::detail::rust_clamp(emitter->drag, 0.0F, 1.0F);
				spark.velocity *= std::pow(kept, dt);
				spark.position += spark.velocity * dt;
				spark.age += dt;
			}
		}

		[[nodiscard]] std::tuple<Vec3, float, float> shape(const Emitter& emitter, const core::Quat& rotation,
														   Random& random) {
			const float around = unit(random) * TAU;
			float along = 0.0F;
			if (emitter.kind == EmitterKind::Cone) {
				const float narrowest = std::cos(core::detail::rust_clamp(emitter.spread, 0.0F, PI));
				along = std::fma(1.0F - narrowest, unit(random), narrowest);
			} else {
				along = std::fma(2.0F, -unit(random), 1.0F);
			}
			const float sideways = std::sqrt(core::detail::rust_max(1.0F - (along * along), 0.0F));
			const Vec3 aimed(sideways * std::cos(around), sideways * std::sin(around), -along);
			const Vec3 direction = core::detail::glam_normalize_or(core::detail::glam_quat_mul_vec3(rotation, aimed),
																   Vec3(0.0F, -1.0F, 0.0F));
			const float speed = emitter.speed * spread(emitter.speed_spread, random);
			const float life = core::detail::rust_max(emitter.life * spread(emitter.life_spread, random), FLT_EPSILON);
			return {direction, speed, life};
		}

		void thrower(World& world, EntityId id, const Emitter& emitter, const Transform& at,
					 const std::vector<std::uint32_t>& alive, float dt) {
			const std::size_t slot = id.slot();
			const float owed = world.sparks.owed(slot) + emitter.owed(dt);
			const std::uint32_t cap = emitter.cap;
			const std::uint32_t counted = slot < alive.size() ? alive[slot] : 0U;
			const std::uint32_t room = counted >= cap ? 0U : cap - counted;
			const float wanted = core::detail::rust_max(std::floor(owed), 0.0F);
			float left = owed - wanted;
			const std::uint64_t seed = (world.steps * MIX) + static_cast<std::uint64_t>(slot) +
									   (static_cast<std::uint64_t>(id.generation()) * MIX);
			Random random(seed);
			const std::uint32_t count = std::min(whole(wanted), room);
			for (std::uint32_t number = 0; number < count; ++number) {
				const auto [direction, speed, life] = shape(emitter, at.rotation, random);
				const Vec3 velocity = direction * speed;
				const float through =
					static_cast<float>(number > UINT16_MAX ? 0U : static_cast<std::uint16_t>(number)) /
					static_cast<float>(count > UINT16_MAX ? 1U : static_cast<std::uint16_t>(std::max(count, 1U)));
				Spark spark;
				spark.position = at.position + velocity * through * dt;
				spark.velocity = velocity;
				spark.age = through * dt;
				spark.life = life;
				spark.owner = id;
				if (!world.sparks.push(spark)) {
					const std::uint32_t refused = count - number;
					left += static_cast<float>(refused > UINT16_MAX ? UINT16_MAX : static_cast<std::uint16_t>(refused));
					break;
				}
			}
			world.sparks.set_owed(slot, left);
		}

		void throw_all(World& world, float dt) {
			std::vector<std::uint32_t> alive(world.entities.slots(), 0U);
			for (const Spark& spark : world.sparks.live()) {
				if (spark.owner.slot() < alive.size() && alive[spark.owner.slot()] != UINT32_MAX) {
					++alive[spark.owner.slot()];
				}
			}
			struct Throwing {
				EntityId id;
				Emitter emitter;
				Transform at;
			};
			std::vector<Throwing> throwing;
			for (const auto& entry : world.entities.iter()) {
				const Emitter* emitter = world.entities.emitter(entry.id);
				if (emitter == nullptr || !emitter->throws()) {
					continue;
				}
				const auto at = world.entities.placed(entry.id);
				if (at) {
					throwing.push_back({.id = entry.id, .emitter = *emitter, .at = *at});
				}
			}
			for (const Throwing& one : throwing) {
				thrower(world, one.id, one.emitter, one.at, alive, dt);
			}
		}
	} // namespace

	void step(World& world) {
		const float dt = world.dt;
		if (dt <= 0.0F) {
			return;
		}
		sweep(world);
		drift(world, dt);
		throw_all(world, dt);
	}

} // namespace colby::runtime::sparks
