#include "core/abi/physics.hpp"

namespace colby::core::abi {

	void Bodies::touched(const Touch& touch) {
		if (touches_.size() < MAX_TOUCHES) {
			touches_.push_back(touch);
		}
	}

	bool Bodies::apply_force(BodyId id, const Vec3& force) {
		Body* body = get_mut(id);
		if (body == nullptr || !body->movable()) {
			return false;
		}

		body->force += force;
		body->sleeping = false;
		return true;
	}

	bool Bodies::apply_force_at(BodyId id, const Vec3& force, const Vec3& at) {
		Body* body = get_mut(id);
		if (body == nullptr || !body->movable()) {
			return false;
		}

		// the body's own position is its center of mass: a shape is centered on
		// its transform.
		const Vec3 turn = colby::core::detail::glam_cross(at - body->transform.position, force);
		body->force += force;
		body->torque += turn;
		body->sleeping = false;
		return true;
	}

	bool Bodies::apply_torque(BodyId id, const Vec3& torque) {
		Body* body = get_mut(id);
		if (body == nullptr || !body->movable()) {
			return false;
		}

		body->torque += torque;
		body->sleeping = false;
		return true;
	}

	void Bodies::forget_forces() {
		for (Body& body : bodies_) {
			body.force = Vec3(0.0F);
			body.torque = Vec3(0.0F);
		}
	}

	std::vector<BodyId> Bodies::inside(BodyId sensor) const {
		std::vector<BodyId> found;
		for (const Overlap& overlap : overlaps_) {
			if (overlap.sensor == sensor && alive(overlap.body)) {
				found.push_back(overlap.body);
			}
		}
		return found;
	}

	void Bodies::overlapped(const Overlap& overlap) {
		if (overlaps_.size() < MAX_OVERLAPS) {
			overlaps_.push_back(overlap);
		}
	}

	std::optional<std::pair<BodyId, Water>> Bodies::fluid_at(const Vec3& point) const {
		std::optional<std::pair<std::pair<BodyId, Water>, float>> best;

		for (const BodyEntry& entry : iter()) {
			const std::optional<float> surface = entry.body->surface();
			if (!surface.has_value() || !entry.body->holds(point)) {
				continue;
			}

			if (!best.has_value() || *surface > best->second) {
				best = std::pair{std::pair{entry.id, entry.body->water}, *surface};
			}
		}

		if (!best.has_value()) {
			return std::nullopt;
		}
		return best->first;
	}

	float Bodies::submersion(const Vec3& min, const Vec3& max) const {
		const Vec3 middle = (min + max) * 0.5F;
		const float span = max.y - min.y;
		float deepest = 0.0F;

		for (const BodyEntry& entry : iter()) {
			const std::optional<float> surface = entry.body->surface();
			if (!surface.has_value()) {
				continue;
			}

			// asked where the fluid actually is, pulled into the box's own span.
			const Vec3 at(middle.x, colby::core::detail::rust_clamp(*surface, min.y, max.y), middle.z);
			if (!entry.body->holds(at)) {
				continue;
			}

			// a box of no height is in or out, with nothing between.
			float under = 0.0F;
			if (span <= 0.0F) {
				under = *surface >= min.y ? 1.0F : 0.0F;
			} else {
				under = colby::core::detail::rust_clamp((*surface - min.y) / span, 0.0F, 1.0F);
			}
			deepest = colby::core::detail::rust_max(deepest, under);
		}

		return deepest;
	}

	BodyId Bodies::spawn(const Body& body) {
		const std::optional<std::size_t> taken = take_slot();
		if (!taken.has_value()) {
			return BodyId::NONE;
		}

		const std::size_t slot = *taken;
		if (generations_[slot] != std::numeric_limits<std::uint32_t>::max()) {
			++generations_[slot];
		}
		alive_[slot] = true;
		bodies_[slot] = body;
		// the one place a name is cleared.
		names_.set(slot, "");
		++live_;

		return BodyId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	bool Bodies::despawn(BodyId id) {
		const std::optional<std::size_t> resolved = resolve(id);
		if (!resolved.has_value()) {
			return false;
		}

		const std::size_t slot = *resolved;
		alive_[slot] = false;
		bodies_[slot] = Body();
		free_.push_back(id.index());
		--live_;
		return true;
	}

	void Bodies::clear() {
		for (std::size_t slot = 0; slot < alive_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}

			alive_[slot] = false;
			bodies_[slot] = Body();
			free_.push_back(static_cast<std::uint32_t>(slot));
		}
		live_ = 0;
	}

	bool Bodies::set_name(BodyId id, std::string_view name) {
		const std::optional<std::size_t> resolved = resolve(id);
		if (!resolved.has_value()) {
			return false;
		}

		names_.set(*resolved, name);
		return true;
	}

	std::vector<BodyEntry> Bodies::iter() const {
		std::vector<BodyEntry> entries;
		entries.reserve(live_);
		for (std::size_t slot = 0; slot < bodies_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}
			entries.push_back(BodyEntry{
				.id = BodyId::at(static_cast<std::uint32_t>(slot), generations_[slot]),
				.body = &bodies_[slot],
			});
		}
		return entries;
	}

	std::vector<BodyId> Bodies::restore(std::span<const std::uint32_t> generations,
										std::span<const BodyRestoreEntry> entries) {
		const std::size_t slots = std::min(generations.size(), MAX_BODIES);

		bodies_.clear();
		bodies_.resize(slots);
		names_.reset(slots);
		generations_.clear();
		generations_.insert(generations_.end(), generations.begin(),
							generations.begin() + static_cast<std::ptrdiff_t>(slots));
		alive_.clear();
		alive_.resize(slots, false);
		free_.clear();
		touches_.clear();
		overlaps_.clear();
		live_ = 0;

		std::vector<BodyId> handles;
		handles.reserve(entries.size());
		for (const BodyRestoreEntry& entry : entries) {
			handles.push_back(put(entry.slot, entry.body));
		}

		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!alive_[slot]) {
				free_.push_back(static_cast<std::uint32_t>(slot));
			}
		}

		return handles;
	}

	BodyId Bodies::graft(std::size_t slot, std::uint32_t generation, const Body& body) {
		if (slot >= MAX_BODIES) {
			return BodyId::NONE;
		}

		while (bodies_.size() <= slot) {
			// grown a slot at a time the way take_slot grows it, so the two
			// cannot disagree about what an empty slot is made of.
			bodies_.emplace_back();
			names_.push();
			generations_.push_back(0);
			alive_.push_back(false);

			// every slot passed on the way is free rather than lost.
			const std::size_t grown = bodies_.size() - 1;
			if (grown != slot) {
				free_.push_back(static_cast<std::uint32_t>(grown));
			}
		}

		if (alive_[slot]) {
			return BodyId::NONE;
		}

		// taken out of the free list before it is filled, or the next spawn
		// hands out a slot this body is in.
		std::erase(free_, static_cast<std::uint32_t>(slot));

		generations_[slot] = generation;
		return put(slot, body);
	}

	BodyId Bodies::put(std::size_t slot, const Body& body) {
		if (slot >= alive_.size() || alive_[slot]) {
			return BodyId::NONE;
		}

		alive_[slot] = true;
		bodies_[slot] = body;
		generations_[slot] = std::max(generations_[slot], 1U);
		++live_;

		return BodyId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	std::optional<std::size_t> Bodies::resolve(BodyId id) const {
		if (!id.is_some()) {
			return std::nullopt;
		}

		const std::size_t slot = id.slot();
		if (slot >= alive_.size() || !alive_[slot] || generations_[slot] != id.generation()) {
			return std::nullopt;
		}
		return slot;
	}

	std::optional<std::size_t> Bodies::take_slot() {
		if (!free_.empty()) {
			const std::uint32_t index = free_.back();
			free_.pop_back();
			return static_cast<std::size_t>(index);
		}

		if (bodies_.size() >= MAX_BODIES) {
			return std::nullopt;
		}

		bodies_.emplace_back();
		names_.push();
		generations_.push_back(0);
		alive_.push_back(false);
		return bodies_.size() - 1;
	}

} // namespace colby::core::abi
