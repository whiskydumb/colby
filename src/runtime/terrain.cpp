#include "runtime/terrain.hpp"

#include "core/log.hpp"

#include <chrono>
#include <format>

namespace colby::runtime::terrain {

	namespace {
		using core::abi::Body;
		using core::abi::BodyId;
		using core::abi::BodyKind;
		using core::abi::EntityId;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::Shape;
		using core::abi::ShapeKind;
		using core::abi::Terrain;
		using core::abi::Transform;
		using core::abi::World;

		[[nodiscard]] std::string named(std::size_t slot) {
			return std::format("{}{}", PREFIX, slot);
		}

		void set(Ground& ground, std::size_t slot, std::optional<std::pair<Terrain, EntityId>> built) {
			if (slot < ground.built.size()) {
				ground.built[slot] = std::move(built);
			}
		}

		void add_triangles(Ground& ground, std::uint64_t triangles) {
			ground.triangles = UINT64_MAX - ground.triangles < triangles ? UINT64_MAX : ground.triangles + triangles;
		}

		/// the mesh body driving one entity, with any duplicates after the first removed.
		[[nodiscard]] std::optional<BodyId> only_body(World& world, EntityId id) {
			std::vector<BodyId> found;
			for (const auto& entry : world.bodies.iter()) {
				if (entry.body->entity == id && entry.body->shape.kind == ShapeKind::Mesh) {
					found.push_back(entry.id);
				}
			}
			for (std::size_t index = 1; index < found.size(); ++index) {
				COLBY_WARN("a terrain had two bodies; the later one is taken away", core::field("entity", id.slot()));
				world.bodies.despawn(found[index]);
			}
			return found.empty() ? std::nullopt : std::optional<BodyId>(found.front());
		}

		void build(World& world, EntityId id, std::size_t slot, const Terrain& terrain) {
			const std::string name = named(slot);
			const auto began = std::chrono::steady_clock::now();
			const MeshId mesh = world.meshes.insert(name, terrain.build());
			const auto took_us =
				std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count();
			COLBY_TRACE("terrain built", core::field("name", name), core::field("triangles", terrain.triangles()),
						core::field("side", terrain.vertices_across()), core::field("took_us", took_us));
			if (auto* renderable = world.entities.renderable_mut(id)) {
				renderable->mesh = mesh;
			}

			const auto existing = only_body(world, id);
			if (terrain.solid && existing) {
				if (auto* body = world.bodies.get_mut(*existing)) {
					body->shape = Shape::mesh_shape(mesh);
				}
			} else if (terrain.solid) {
				const Transform transform = world.entities.placed(id).value_or(Transform::IDENTITY);
				const BodyId made =
					world.bodies.spawn(Body::create(BodyKind::Static, Shape::mesh_shape(mesh), transform).driving(id));
				static_cast<void>(world.bodies.set_name(made, name));
			} else if (existing) {
				world.bodies.despawn(*existing);
			}
		}

		void unmake(World& world, EntityId id, std::size_t slot) {
			const std::string name = named(slot);
			const MeshId mesh = world.meshes.find(name);
			static_cast<void>(world.meshes.insert(name, MeshData{}));
			if (auto* renderable = world.entities.renderable_mut(id);
				renderable != nullptr && renderable->mesh == mesh) {
				renderable->mesh = MeshId::NONE;
			}
			while (const auto body = only_body(world, id)) {
				world.bodies.despawn(*body);
			}
			COLBY_TRACE("terrain unmade", core::field("name", name));
		}

		void one(World& world, Ground& ground, std::size_t slot,
				 const std::optional<std::pair<EntityId, Terrain>>& wanted) {
			const auto was = slot < ground.built.size() ? ground.built[slot] : std::nullopt;
			if (wanted && was && wanted->second == was->first && was->second == wanted->first) {
				add_triangles(ground, wanted->second.triangles());
				return;
			}
			if (wanted) {
				if (was && was->second != wanted->first) {
					unmake(world, was->second, slot);
				}
				build(world, wanted->first, slot, wanted->second);
				set(ground, slot, std::pair{wanted->second, wanted->first});
				add_triangles(ground, wanted->second.triangles());
			} else if (was) {
				unmake(world, was->second, slot);
				set(ground, slot, std::nullopt);
			}
		}
	} // namespace

	void sync(World& world, Ground& ground) {
		const std::size_t slots = world.entities.slots();
		ground.built.resize(slots);
		ground.triangles = 0;
		std::vector<std::optional<std::pair<EntityId, Terrain>>> wanted(slots);
		for (const auto& entry : world.entities.iter()) {
			if (const Terrain* terrain = world.entities.terrain(entry.id);
				terrain != nullptr && terrain->is_ground() && entry.id.slot() < slots) {
				wanted[entry.id.slot()] = std::pair{entry.id, *terrain};
			}
		}
		for (std::size_t slot = 0; slot < slots; ++slot) {
			one(world, ground, slot, wanted[slot]);
		}
	}

} // namespace colby::runtime::terrain
