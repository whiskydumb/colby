#include "physics/simulation.hpp"

#include "physics/buoyancy.hpp"
#include "physics/debug.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace colby::physics {

	namespace {

		using core::detail::glam_abs;
		using core::detail::glam_length;
		using core::detail::rust_max;
		using core::detail::rust_min;

		/// the collision mesh callback the narrow phase asks through its access record.
		[[nodiscard]] const query::Collider* collider_at(const void* context, BodyId id) {
			return static_cast<const Simulation*>(context)->collider(id);
		}

		/// the joint-exclusion callback the narrow phase asks through its access record.
		[[nodiscard]] bool excused_at(const void* context, BodyId first, BodyId second) {
			return static_cast<const Simulation*>(context)->excused({first, second});
		}

		/// every live body handle, collected so the table can then be written through.
		[[nodiscard]] std::vector<BodyId> handles(const Bodies& bodies) {
			std::vector<BodyId> into;
			into.reserve(bodies.size());
			for (const auto [id, body] : bodies.iter()) {
				into.push_back(id);
			}
			return into;
		}

	} // namespace

	std::size_t detail::PairKeyHash::operator()(const PairKey& key) const {
		auto hash = static_cast<std::size_t>(key.first.index());
		hash = (hash * 1315423911U) + key.first.generation();
		hash = (hash * 1315423911U) + key.second.index();
		hash = (hash * 1315423911U) + key.second.generation();
		return hash;
	}

	core::abi::Physics Simulation::table() {
		return core::abi::Physics::create(this, &Simulation::trace_ray, &Simulation::trace_box);
	}

	void Simulation::step(World& world) {
		const auto began = std::chrono::steady_clock::now();

		sync(world);
		excuse(world.joints);
		pull(world);

		const auto finding = std::chrono::steady_clock::now();
		const contact::MeshAccess meshes{
			.context = this,
			.collider = &collider_at,
			.excused = &excused_at,
		};
		contact::find(world.bodies, meshes, broad_, candidates_, shards_, manifolds_, sensed_);
		spent_.narrow = std::chrono::steady_clock::now() - finding;
		spent_.broad = broad_.spent();
		report(world, manifolds_, sensed_);
		remember_where(world.bodies);

		const float dt = rust_max(world.dt, MINIMUM_STEP);
		std::size_t passes = solve::VELOCITY_PASSES;
		if (const auto asked = world.cvars.floating(PASSES)) {
			passes = asked_for(*asked);
		}

		const auto floating = std::chrono::steady_clock::now();
		afloat(world, sensed_, dt);
		spent_.buoyancy = std::chrono::steady_clock::now() - floating;

		const auto solving = std::chrono::steady_clock::now();
		solver_.run(world.bodies, world.joints, manifolds_, world.gravity, dt, passes);
		spent_.solve = std::chrono::steady_clock::now() - solving;
		world.bodies.forget_forces();
		world.contacts = static_cast<std::uint32_t>(
			std::min<std::size_t>(manifolds_.size() + sensed_.size(), std::numeric_limits<std::uint32_t>::max()));

		sweep(world);
		push(world);

		// last, so that what is drawn is the world the next frame will show rather
		// than the one the last frame did.
		debug::draw(world, *this);

		spent_.total = std::chrono::steady_clock::now() - began;
	}

	void Simulation::excuse(const core::abi::Joints& joints) {
		held_.clear();

		for (const auto [id, joint] : joints.iter()) {
			if (joint->collide || !joint->second.is_some()) {
				continue;
			}

			const auto pair = ordered(joint->first, joint->second);
			held_.insert(detail::PairKey{.first = pair.first, .second = pair.second});
		}
	}

	bool Simulation::excused(std::pair<BodyId, BodyId> pair) const {
		const auto held = ordered(pair.first, pair.second);
		return held_.contains(detail::PairKey{.first = held.first, .second = held.second});
	}

	void Simulation::forget() {
		colliders_.clear();
		previous_.clear();
		solver_.forget();
	}

	const query::Collider* Simulation::collider(BodyId id) const {
		const std::size_t slot = id.slot();

		if (slot >= generations_.size() || generations_[slot] != id.generation()) {
			return nullptr;
		}

		if (slot >= colliders_.size()) {
			return nullptr;
		}

		const std::optional<query::Collider>& collider = colliders_[slot];
		if (!collider.has_value()) {
			return nullptr;
		}
		return &collider.value();
	}

	void Simulation::prepare(const World& world) {
		sync(world);
	}

	void Simulation::sync(const World& world) {
		const std::size_t slots = world.bodies.slots();

		colliders_.resize(slots);
		generations_.resize(slots, 0);
		live_.clear();
		live_.resize(slots, false);

		for (const auto [id, body] : world.bodies.iter()) {
			const std::size_t slot = id.slot();
			const std::uint32_t generation = id.generation();

			live_[slot] = true;

			if (generations_[slot] != generation) {
				colliders_[slot] = std::nullopt;
				generations_[slot] = generation;
			}

			if (body->shape.kind != core::abi::ShapeKind::Mesh) {
				colliders_[slot] = std::nullopt;
				continue;
			}

			if (colliders_[slot].has_value()) {
				continue;
			}

			const core::abi::Mesh* entry = world.meshes.get(body->shape.mesh);
			colliders_[slot] = bake(entry == nullptr ? nullptr : &entry->value());
		}

		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!live_[slot]) {
				colliders_[slot] = std::nullopt;
			}
		}
	}

	void Simulation::pull(World& world) {
		const auto& entities = world.entities;

		for (const BodyId id : handles(world.bodies)) {
			core::abi::Body* body = world.bodies.get_mut(id);
			if (body == nullptr || body->movable()) {
				continue;
			}

			if (const auto transform = entities.placed(body->entity)) {
				body->transform = *transform;
			}
		}
	}

	void Simulation::push(World& world) {
		const auto& bodies = world.bodies;
		auto& entities = world.entities;

		for (const auto [id, body] : bodies.iter()) {
			if (!body->movable()) {
				continue;
			}

			entities.set_placed(body->entity, body->transform);
		}
	}

	void Simulation::afloat(World& world, const std::vector<contact::Manifold>& sensed, float dt) {
		for (const contact::Manifold& manifold : sensed) {
			if (manifold.count == 0) {
				continue;
			}

			const auto pair = fluid(world.bodies, {manifold.first, manifold.second});
			if (!pair.has_value()) {
				continue;
			}

			const core::abi::Body* pool = world.bodies.get(pair->first);
			if (pool == nullptr) {
				continue;
			}

			const std::optional<float> surface = pool->surface();
			if (!surface.has_value()) {
				continue;
			}

			buoyancy::float_body(world.bodies, pair->second, pool->water, surface.value(), world.gravity, dt);
		}
	}

	void Simulation::report(World& world, const std::vector<contact::Manifold>& manifolds,
							const std::vector<contact::Manifold>& sensed) {
		std::unordered_set<detail::PairKey, detail::PairKeyHash> now;
		world.bodies.forget_overlaps();

		const auto one = [&](const contact::Manifold& manifold) {
			if (manifold.count == 0) {
				return;
			}

			const auto pair = ordered(manifold.first, manifold.second);
			if (!now.insert(detail::PairKey{.first = pair.first, .second = pair.second}).second) {
				return;
			}

			if (const auto overlap = overlapping(world.bodies, pair)) {
				world.bodies.overlapped(*overlap);
			}

			if (previous_.contains(detail::PairKey{.first = pair.first, .second = pair.second})) {
				return;
			}

			const contact::Contact point = manifold.real_points()[0];
			world.bodies.touched(core::abi::Touch{
				.first = pair.first,
				.second = pair.second,
				.kind = core::abi::TouchKind::Began,
				.point = point.position,
				.normal = manifold.normal,
			});
		};

		for (const contact::Manifold& manifold : manifolds) {
			one(manifold);
		}
		for (const contact::Manifold& manifold : sensed) {
			one(manifold);
		}

		for (const detail::PairKey& pair : previous_) {
			if (now.contains(pair)) {
				continue;
			}

			const auto asleep = [&world](BodyId id) {
				const core::abi::Body* body = world.bodies.get(id);
				return body != nullptr && body->sleeping;
			};
			const std::pair alive{world.bodies.alive(pair.first), world.bodies.alive(pair.second)};

			if (alive.first && alive.second && asleep(pair.first) && asleep(pair.second)) {
				now.insert(pair);
				continue;
			}

			if (!alive.first && !alive.second) {
				continue;
			}

			world.bodies.touched(core::abi::Touch{
				.first = pair.first,
				.second = pair.second,
				.kind = core::abi::TouchKind::Ended,
				.point = Vec3(0.0F),
				.normal = Vec3(0.0F),
			});
		}

		previous_ = std::move(now);
	}

	void Simulation::remember_where(const Bodies& bodies) {
		was_.clear();
		was_.resize(bodies.slots(), Vec3(0.0F));

		for (const auto [id, body] : bodies.iter()) {
			was_[id.slot()] = body->transform.position;
		}
	}

	void Simulation::sweep(World& world) const {
		std::vector<std::pair<BodyId, Vec3>> pulled;

		for (const auto [id, body] : world.bodies.iter()) {
			if (!body->movable() || body->sleeping || !body->solid()) {
				continue;
			}

			if (id.slot() >= was_.size()) {
				continue;
			}
			const Vec3 was = was_[id.slot()];

			const Vec3 extents = span(body->shape, body->transform.scale);
			const float reach = rust_max(rust_min(extents.x, rust_min(extents.y, extents.z)), SWEEP_SKIN);
			const Vec3 moved = body->transform.position - was;

			if (glam_length(moved) < reach * SWEEP_AT) {
				continue;
			}

			const core::abi::TraceInfo info =
				core::abi::TraceInfo::swept(was, body->transform.position, extents).ignoring(id).layered(body->layers);
			const core::abi::TraceResult result = query::swept(world.bodies, *this, info);

			if (!result.hit || result.started_solid) {
				continue;
			}

			pulled.emplace_back(id, result.end + result.normal * SWEEP_SKIN);
		}

		for (const auto& [id, place] : pulled) {
			if (core::abi::Body* body = world.bodies.get_mut(id)) {
				body->transform.position = place;
			}
		}
	}

	core::abi::TraceResult Simulation::trace_ray(void* context, const Bodies* bodies,
												 const core::abi::TraceInfo* info) {
		return query::ray(*bodies, *static_cast<const Simulation*>(context), *info);
	}

	core::abi::TraceResult Simulation::trace_box(void* context, const Bodies* bodies,
												 const core::abi::TraceInfo* info) {
		return query::swept(*bodies, *static_cast<const Simulation*>(context), *info);
	}

	std::size_t asked_for(float asked) {
		const float rounded = std::round(asked);

		if (!std::isfinite(rounded) || rounded < 1.0F) {
			return solve::VELOCITY_PASSES;
		}

		std::size_t found = 0;
		for (std::size_t count = 1; count <= solve::MAX_PASSES; ++count) {
			if (static_cast<float>(static_cast<std::uint16_t>(count)) <= rounded) {
				found = count;
			} else {
				break;
			}
		}
		return found == 0 ? solve::VELOCITY_PASSES : found;
	}

	std::optional<core::abi::Overlap> overlapping(const Bodies& bodies, std::pair<BodyId, BodyId> pair) {
		const core::abi::Body* first = bodies.get(pair.first);
		if (first == nullptr) {
			return std::nullopt;
		}

		if (!first->solid()) {
			return core::abi::Overlap{.sensor = pair.first, .body = pair.second};
		}

		const core::abi::Body* second = bodies.get(pair.second);
		if (second == nullptr) {
			return std::nullopt;
		}

		if (!second->solid()) {
			return core::abi::Overlap{.sensor = pair.second, .body = pair.first};
		}

		return std::nullopt;
	}

	std::optional<std::pair<BodyId, BodyId>> fluid(const Bodies& bodies, std::pair<BodyId, BodyId> pair) {
		const core::abi::Body* first = bodies.get(pair.first);
		if (first == nullptr) {
			return std::nullopt;
		}
		const core::abi::Body* second = bodies.get(pair.second);
		if (second == nullptr) {
			return std::nullopt;
		}

		if (first->water.is_wet() && !second->water.is_wet()) {
			return pair;
		}
		if (!first->water.is_wet() && second->water.is_wet()) {
			return std::pair{pair.second, pair.first};
		}
		return std::nullopt;
	}

	std::pair<BodyId, BodyId> ordered(BodyId first, BodyId second) {
		if (first.slot() <= second.slot()) {
			return {first, second};
		}
		return {second, first};
	}

	Vec3 span(const core::abi::Shape& shape, const Vec3& scale) {
		return glam_abs(shape.local_extents()) * glam_abs(scale);
	}

	query::Collider bake(const MeshData* mesh) {
		if (mesh == nullptr) {
			return query::Collider(std::vector<std::array<Vec3, 3>>{});
		}

		std::vector<std::array<Vec3, 3>> triangles;
		triangles.reserve(mesh->triangles());

		for (std::size_t at = 0; at + 2 < mesh->indices.size(); at += 3) {
			std::array<Vec3, 3> corners{};
			bool whole = true;

			for (std::size_t slot = 0; slot < 3; ++slot) {
				const std::uint32_t index = mesh->indices[at + slot];
				if (index >= mesh->vertices.size()) {
					whole = false;
					break;
				}
				const auto& position = mesh->vertices[index].position;
				corners[slot] = Vec3(position[0], position[1], position[2]);
			}

			if (whole) {
				triangles.push_back(corners);
			}
		}

		return query::Collider(std::move(triangles));
	}

} // namespace colby::physics
