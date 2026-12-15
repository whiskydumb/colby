#include "runtime/sparks.hpp"
#include "runtime/strew.hpp"
#include "runtime/terrain.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cfloat>

namespace colby::runtime {

	namespace {
		using core::Vec3;
		using core::abi::EntityId;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::Renderable;
		using core::abi::Strewing;
		using core::abi::Terrain;
		using core::abi::World;

		[[nodiscard]] MeshData flat_mesh() {
			MeshData mesh;
			mesh.vertices.emplace_back(Vec3(-8.0F, 0.0F, -8.0F), Vec3(0.0F, 1.0F, 0.0F), core::Vec2(0.0F));
			mesh.vertices.emplace_back(Vec3(8.0F, 0.0F, -8.0F), Vec3(0.0F, 1.0F, 0.0F), core::Vec2(1.0F, 0.0F));
			mesh.vertices.emplace_back(Vec3(-8.0F, 0.0F, 8.0F), Vec3(0.0F, 1.0F, 0.0F), core::Vec2(0.0F, 1.0F));
			mesh.vertices.emplace_back(Vec3(8.0F, 0.0F, 8.0F), Vec3(0.0F, 1.0F, 0.0F), core::Vec2(1.0F));
			mesh.indices = {0, 2, 1, 1, 2, 3};
			return mesh;
		}
	} // namespace

	TEST_CASE("terrain_sync_builds_reuses_updates_and_unmakes_ground") {
		World world;
		terrain::Ground ground;
		const EntityId id = world.entities.spawn();
		Terrain hills = Terrain::of(4);
		hills.side = 5U;
		CHECK(world.entities.set_terrain(id, hills));
		terrain::sync(world, ground);
		const MeshId first = world.entities.renderable(id)->mesh;
		CHECK(first.is_some());
		CHECK_EQ(ground.triangles, 32U);
		CHECK_EQ(world.meshes.get(first)->value().vertices.size(), 25U);
		CHECK_EQ(world.bodies.size(), 1U);
		terrain::sync(world, ground);
		CHECK_EQ(world.entities.renderable(id)->mesh, first);
		CHECK_EQ(world.bodies.size(), 1U);

		hills.side = 6U;
		CHECK(world.entities.set_terrain(id, hills));
		terrain::sync(world, ground);
		CHECK_EQ(world.meshes.get(world.entities.renderable(id)->mesh)->value().vertices.size(), 36U);
		CHECK_EQ(world.bodies.size(), 1U);
		CHECK(world.entities.despawn(id));
		terrain::sync(world, ground);
		CHECK(world.meshes.get(world.meshes.find("terrain.0"))->value().is_empty());
		CHECK_EQ(world.bodies.size(), 0U);
	}

	TEST_CASE("strew_sync_lays_once_over_the_parent_and_takes_stale_layouts_away") {
		World world;
		const EntityId parent = world.entities.spawn();
		const MeshId ground_mesh = world.meshes.insert("ground", flat_mesh());
		CHECK(world.entities.set_renderable(parent, Renderable::create(ground_mesh, Vec3(1.0F))));
		const EntityId child = world.entities.spawn();
		CHECK(world.entities.set_parent(child, parent));
		CHECK(world.entities.set_renderable(child, Renderable::create(MeshId::CUBE, Vec3(1.0F))));
		Strewing rule = Strewing::NONE;
		rule.strews = 1;
		rule.density = 1.0F;
		rule.seed = 3;
		*world.entities.record_mut(core::abi::STREWING, child) = rule;
		strew::sync(world);
		const auto* layout = world.strewn.get(child.slot());
		REQUIRE(layout != nullptr);
		CHECK(!layout->laid.pieces.empty());
		CHECK_EQ(world.strewn.revision(), 1U);
		strew::sync(world);
		CHECK_EQ(world.strewn.revision(), 1U);
		CHECK(world.entities.despawn(child));
		strew::sync(world);
		CHECK(world.strewn.get(child.slot()) == nullptr);
		CHECK_EQ(world.strewn.revision(), 2U);
	}

	TEST_CASE("sparks_step_carries_fractional_debt_and_does_not_move_newborns") {
		World world;
		const EntityId id = world.entities.spawn();
		core::abi::Emitter emitter = core::abi::Emitter::point(0.5F, 10.0F);
		emitter.drag = 0.0F;
		CHECK(world.entities.set_emitter(id, emitter));
		world.dt = 1.0F / 60.0F;
		for (int step = 0; step < 300; ++step) {
			world.steps = static_cast<std::uint64_t>(step);
			sparks::step(world);
		}
		CHECK_EQ(world.sparks.count(id), 2U);
		CHECK(world.sparks.owed(id.slot()) > 0.0F);
		CHECK(world.sparks.owed(id.slot()) < 1.0F);
		CHECK_EQ(world.sparks.size(), 2U);
		CHECK(world.entities.despawn(id));
		sparks::step(world);
		CHECK_EQ(world.sparks.size(), 0U);
	}

	TEST_CASE("sparks_hidden_or_repeated_runs_throw_the_same_cloud_bit_for_bit") {
		const auto run = [](bool hidden) {
			World world;
			const EntityId id = world.entities.spawn();
			core::abi::Emitter emitter = core::abi::Emitter::cone(120.0F, 2.0F, 0.6F);
			emitter.speed_spread = 0.6F;
			emitter.life_spread = 0.5F;
			CHECK(world.entities.set_emitter(id, emitter));
			CHECK(world.entities.set_hidden(id, hidden));
			world.dt = 1.0F / 60.0F;
			for (std::uint64_t step = 1; step <= 60U; ++step) {
				world.steps = step;
				sparks::step(world);
			}
			return world.sparks.live();
		};
		const auto shown = run(false);
		const auto hidden = run(true);
		const auto repeated = run(false);
		REQUIRE(shown.size() > 10U);
		REQUIRE_EQ(hidden.size(), shown.size());
		REQUIRE_EQ(repeated.size(), shown.size());
		for (std::size_t index = 0; index < shown.size(); ++index) {
			CHECK_EQ(hidden[index], shown[index]);
			CHECK_EQ(repeated[index], shown[index]);
			CHECK_EQ(std::bit_cast<std::uint32_t>(hidden[index].position.x),
					 std::bit_cast<std::uint32_t>(shown[index].position.x));
			CHECK_EQ(std::bit_cast<std::uint32_t>(hidden[index].position.y),
					 std::bit_cast<std::uint32_t>(shown[index].position.y));
			CHECK_EQ(std::bit_cast<std::uint32_t>(hidden[index].position.z),
					 std::bit_cast<std::uint32_t>(shown[index].position.z));
		}
	}

	TEST_CASE("sparks_newborns_are_spread_through_the_step_that_threw_them") {
		World world;
		const EntityId id = world.entities.spawn();
		core::abi::Emitter emitter = core::abi::Emitter::point(600.0F, 10.0F);
		emitter.speed = 10.0F;
		emitter.speed_spread = 0.0F;
		emitter.life_spread = 0.0F;
		emitter.gravity = 0.0F;
		emitter.drag = 0.0F;
		CHECK(world.entities.set_emitter(id, emitter));
		world.dt = 1.0F / 60.0F;
		world.steps = 1U;
		sparks::step(world);
		REQUIRE(world.sparks.size() > 4U);
		float oldest = 0.0F;
		float youngest = FLT_MAX;
		for (const core::abi::Spark& spark : world.sparks.live()) {
			oldest = std::max(oldest, spark.age);
			youngest = std::min(youngest, spark.age);
		}
		CHECK(oldest > youngest);
		CHECK(oldest < world.dt);
		CHECK(youngest == 0.0F);
	}

	TEST_CASE("sparks_cap_and_world_ceiling_are_enforced_without_losing_refused_debt") {
		World world;
		const EntityId id = world.entities.spawn();
		core::abi::Emitter emitter = core::abi::Emitter::point(1000.0F, 100.0F);
		emitter.cap = 4;
		emitter.drag = 0.0F;
		CHECK(world.entities.set_emitter(id, emitter));
		world.dt = 1.0F;
		sparks::step(world);
		CHECK_EQ(world.sparks.size(), 4U);
		CHECK_EQ(world.sparks.owed(id.slot()), 0.0F);
		emitter.cap = 5000;
		emitter.rate = 10000.0F;
		CHECK(world.entities.set_emitter(id, emitter));
		core::abi::Spark filler;
		filler.life = 100.0F;
		filler.owner = id;
		while (world.sparks.size() + 4U < core::abi::MAX_SPARKS) {
			REQUIRE(world.sparks.push(filler));
		}
		world.steps = 1U;
		sparks::step(world);
		CHECK_EQ(world.sparks.size(), core::abi::MAX_SPARKS);
		CHECK(world.sparks.refused > 0U);
	}

} // namespace colby::runtime
