#include "runtime/strew.hpp"

#include "core/log.hpp"

#include <chrono>
#include <format>

namespace colby::runtime::strew {

	namespace {
		using core::abi::Body;
		using core::abi::BodyId;
		using core::abi::BodyKind;
		using core::abi::EntityId;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::Shape;
		using core::abi::ShapeKind;
		using core::abi::Strewing;
		using core::abi::StrewKey;
		using core::abi::Transform;
		using core::abi::World;

		struct Wanted {
			std::size_t slot = 0;
			EntityId id;
			StrewKey key;
		};

		[[nodiscard]] std::string named(std::size_t slot) {
			return std::format("{}{}", PREFIX, slot);
		}

		[[nodiscard]] std::uint32_t revision(const World& world, MeshId mesh) {
			const auto* entry = world.meshes.get(mesh);
			return entry == nullptr ? 0U : entry->revision();
		}

		[[nodiscard]] std::vector<Wanted> wanted(const World& world) {
			const bool masking = world.cvars.boolean(MASKED).value_or(true);
			std::vector<Wanted> out;
			for (const auto& entry : world.entities.iter()) {
				const Strewing* rule = world.entities.record(core::abi::STREWING, entry.id);
				if (rule == nullptr || !rule->does_strew() || entry.transform == nullptr ||
					entry.renderable == nullptr) {
					continue;
				}
				const EntityId parent = world.entities.parent(entry.id);
				const auto* parented = world.entities.renderable(parent);
				const MeshId ground = parented == nullptr ? MeshId::NONE : parented->mesh;
				const auto* mask = world.entities.mask(entry.id);
				out.push_back({
					.slot = entry.id.slot(),
					.id = entry.id,
					.key =
						{
							.rule = *rule,
							.ground = {ground, revision(world, ground)},
							.mesh = {entry.renderable->mesh, revision(world, entry.renderable->mesh)},
							.local = *entry.transform,
							.mask = masking && mask != nullptr ? mask->digest() : 0U,
						},
				});
			}
			return out;
		}

		[[nodiscard]] std::vector<BodyId> bodies_of(const World& world, EntityId id) {
			std::vector<BodyId> out;
			for (const auto& entry : world.bodies.iter()) {
				if (entry.body->entity == id && entry.body->shape.kind == ShapeKind::Mesh) {
					if (const auto* mesh = world.meshes.get(entry.body->shape.mesh);
						mesh != nullptr && mesh->name().starts_with(PREFIX)) {
						out.push_back(entry.id);
					}
				}
			}
			return out;
		}

		void unlay(World& world, std::size_t slot) {
			const auto layout = world.strewn.take(slot);
			if (!layout) {
				return;
			}
			const std::string name = named(slot);
			if (world.meshes.find(name).is_some()) {
				static_cast<void>(world.meshes.insert(name, MeshData{}));
			}
			for (const BodyId body : bodies_of(world, layout->entity)) {
				static_cast<void>(world.bodies.despawn(body));
			}
			COLBY_TRACE("strewing taken away", core::field("entity", slot));
		}

		void lay(World& world, const Wanted& want) {
			const auto began = std::chrono::steady_clock::now();
			static const MeshData nothing;
			const auto* ground_entry = world.meshes.get(want.key.ground.first);
			const auto* mesh_entry = world.meshes.get(want.key.mesh.first);
			const MeshData& ground = ground_entry == nullptr ? nothing : ground_entry->value();
			const MeshData& mesh = mesh_entry == nullptr ? nothing : mesh_entry->value();
			if (!world.entities.parent(want.id).is_some()) {
				COLBY_WARN("a strewing hangs off nothing, so there is no ground to strew its mesh over",
						   core::field("entity", want.slot));
			} else if (ground.indices.empty()) {
				COLBY_WARN("a strewing hangs off something with no mesh, so there is no ground to strew over",
						   core::field("entity", want.slot));
			}
			const auto* mask = want.key.mask != 0U ? world.entities.mask(want.id) : nullptr;
			core::abi::Laid laid = core::abi::lay_out(ground, want.key.rule, want.key.local, mesh.bounds(), mask);
			auto merged = want.key.rule.is_solid() ? core::abi::solid(laid, mesh, want.key.local) : MeshData{};
			if (laid.thinned) {
				COLBY_WARN("a strewing would lay more copies than one holds, and is laid at a density that fits",
						   core::field("entity", want.slot), core::field("most", core::abi::MOST));
			}
			const auto took_us =
				std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count();
			COLBY_TRACE("strewn", core::field("entity", want.slot), core::field("pieces", laid.pieces.size()),
						core::field("patches", laid.patches.size()), core::field("drawn", laid.drawn),
						core::field("masked", laid.masked),
						core::field("digest", std::format("0x{:016X}", laid.digest)), core::field("took_us", took_us));
			const std::string name = named(want.slot);
			MeshId solid = MeshId::NONE;
			if (!merged.indices.empty()) {
				solid = world.meshes.insert(name, std::move(merged));
			} else if (world.meshes.find(name).is_some()) {
				static_cast<void>(world.meshes.insert(name, MeshData{}));
			}
			world.strewn.put(
				want.slot,
				{.entity = want.id, .key = want.key, .laid = std::move(laid), .solid = solid, .revision = 0U});
		}

		void body(World& world, const Wanted& want) {
			const auto* layout = world.strewn.get(want.slot);
			const MeshId solid = layout == nullptr ? MeshId::NONE : layout->solid;
			const std::vector<BodyId> found = bodies_of(world, want.id);
			if (!solid.is_some()) {
				for (const BodyId extra : found) {
					static_cast<void>(world.bodies.despawn(extra));
				}
				return;
			}
			if (!found.empty()) {
				for (std::size_t index = 1; index < found.size(); ++index) {
					COLBY_WARN("a strewing had two bodies; the later one is taken away",
							   core::field("entity", want.slot));
					static_cast<void>(world.bodies.despawn(found[index]));
				}
				if (auto* kept = world.bodies.get_mut(found.front())) {
					kept->shape = Shape::mesh_shape(solid);
				}
				return;
			}
			const Transform placed = world.entities.placed(want.id).value_or(Transform::IDENTITY);
			const BodyId made =
				world.bodies.spawn(Body::create(BodyKind::Static, Shape::mesh_shape(solid), placed).driving(want.id));
			static_cast<void>(world.bodies.set_name(made, named(want.slot)));
		}
	} // namespace

	void sync(World& world) {
		const std::vector<Wanted> wants = wanted(world);
		std::vector<std::size_t> stale;
		for (const auto& [slot, layout] : world.strewn.iter()) {
			const bool kept = std::ranges::any_of(
				wants, [&](const Wanted& want) { return want.slot == slot && want.id == layout->entity; });
			if (!kept) {
				stale.push_back(slot);
			}
		}
		for (const std::size_t slot : stale) {
			unlay(world, slot);
		}
		for (const Wanted& want : wants) {
			const auto* layout = world.strewn.get(want.slot);
			const bool current = layout != nullptr && layout->entity == want.id && layout->key.same(want.key);
			if (!current) {
				lay(world, want);
			}
			body(world, want);
		}
	}

} // namespace colby::runtime::strew
