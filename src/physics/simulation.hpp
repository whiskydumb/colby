#pragma once

// the host's physics state: broad phase, narrow phase, buoyancy, solver,
// and the entity transforms either side of them.

#include "core/abi/physics.hpp"
#include "core/abi/world.hpp"
#include "physics/broad.hpp"
#include "physics/contact.hpp"
#include "physics/query.hpp"
#include "physics/solve.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace colby::physics {

	using core::Vec3;
	using core::abi::Bodies;
	using core::abi::BodyId;
	using core::abi::MeshData;
	using core::abi::World;

	inline constexpr float SWEEP_AT = 0.8F;
	inline constexpr float SWEEP_SKIN = 0.01F;
	inline constexpr float MINIMUM_STEP = 1.0e-4F;
	inline constexpr const char* PASSES = "phys.passes";

	/// how long the last step spent in each of its parts.
	struct Spent {
		std::chrono::steady_clock::duration broad{};
		std::chrono::steady_clock::duration narrow{};
		std::chrono::steady_clock::duration buoyancy{};
		std::chrono::steady_clock::duration solve{};
		std::chrono::steady_clock::duration total{};

		[[nodiscard]] bool operator==(const Spent&) const = default;
	};

	namespace detail {
		struct PairKey {
			BodyId first;
			BodyId second;

			[[nodiscard]] bool operator==(const PairKey&) const = default;
		};

		struct PairKeyHash {
			[[nodiscard]] std::size_t operator()(const PairKey& key) const;
		};
	} // namespace detail

	/// the host's physics state. boxed by whoever owns it and never moved afterwards.
	class Simulation {
	public:
		Simulation() = default;
		Simulation(const Simulation&) = delete;
		Simulation& operator=(const Simulation&) = delete;

		/// how long the last step spent in each of its parts.
		[[nodiscard]] const Spent& spent() const {
			return spent_;
		}

		/// the table a world is given so the game can ask questions.
		[[nodiscard]] core::abi::Physics table();

		/// advances the simulation by one step.
		void step(World& world);

		/// whether a joint has switched collision off between two bodies.
		[[nodiscard]] bool excused(std::pair<BodyId, BodyId> pair) const;

		/// drops everything a step derived, so the next one starts from the body table.
		void forget();

		/// the pairs that were touching at the end of the last step.
		[[nodiscard]] std::size_t pairs() const {
			return previous_.size();
		}

		/// how many pairs the narrow phase found on the last step.
		[[nodiscard]] std::size_t contacts() const {
			return manifolds_.size();
		}

		/// what the narrow phase found on the last step.
		[[nodiscard]] const std::vector<contact::Manifold>& manifolds() const {
			return manifolds_;
		}

		/// the baked collision mesh of a body, if it has one.
		[[nodiscard]] const query::Collider* collider(BodyId id) const;

		/// brings baked collision meshes in line with the body table, without stepping anything.
		void prepare(const World& world);

	private:
		std::vector<std::optional<query::Collider>> colliders_;
		std::vector<std::uint32_t> generations_;
		std::vector<bool> live_;
		std::vector<Vec3> was_;
		std::unordered_set<detail::PairKey, detail::PairKeyHash> previous_;
		std::vector<contact::Manifold> manifolds_;
		std::vector<contact::Manifold> sensed_;
		std::unordered_set<detail::PairKey, detail::PairKeyHash> held_;
		solve::Solver solver_;
		broad::Broad broad_;
		std::vector<std::pair<std::size_t, std::size_t>> candidates_;
		std::vector<std::uint32_t> shards_;
		Spent spent_;

		void excuse(const core::abi::Joints& joints);
		static void afloat(World& world, const std::vector<contact::Manifold>& sensed, float dt);
		void report(World& world, const std::vector<contact::Manifold>& manifolds,
					const std::vector<contact::Manifold>& sensed);
		void remember_where(const Bodies& bodies);
		void sweep(World& world) const;
		void sync(const World& world);
		static void pull(World& world);
		static void push(World& world);

		static core::abi::TraceResult trace_ray(void* context, const Bodies* bodies, const core::abi::TraceInfo* info);
		static core::abi::TraceResult trace_box(void* context, const Bodies* bodies, const core::abi::TraceInfo* info);
	};

	/// turns a console variable's value into a pass count.
	[[nodiscard]] std::size_t asked_for(float asked);

	/// which of a pair is the sensor, and what is inside it.
	[[nodiscard]] std::optional<core::abi::Overlap> overlapping(const Bodies& bodies, std::pair<BodyId, BodyId> pair);

	/// which of a pair is the fluid, and what is floating in it.
	[[nodiscard]] std::optional<std::pair<BodyId, BodyId>> fluid(const Bodies& bodies, std::pair<BodyId, BodyId> pair);

	/// a pair of handles in a fixed order, so that one pair is one key.
	[[nodiscard]] std::pair<BodyId, BodyId> ordered(BodyId first, BodyId second);

	/// a shape's half-extents in world space.
	[[nodiscard]] Vec3 span(const core::abi::Shape& shape, const Vec3& scale);

	/// turns a mesh into triangles in its own space.
	[[nodiscard]] query::Collider bake(const MeshData* mesh);

} // namespace colby::physics
