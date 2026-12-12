#include "core/abi/entity.hpp"

namespace colby::core::abi {

	Transform Transform::from_matrix(const Mat4& matrix) {
		const float determinant = glm::determinant(matrix);
		Vec3 scale(glm::length(Vec3(matrix[0])) * (determinant < 0.0F ? -1.0F : 1.0F), glm::length(Vec3(matrix[1])),
				   glm::length(Vec3(matrix[2])));

		Mat3 axes(1.0F);
		for (int axis = 0; axis < 3; ++axis) {
			if (scale[axis] != 0.0F) {
				axes[axis] = Vec3(matrix[axis]) / scale[axis];
			}
		}

		return {.position = Vec3(matrix[3]), .rotation = glm::normalize(glm::quat_cast(axes)), .scale = scale};
	}

	Mat4 Transform::matrix() const {
		const Mat3 turned = glm::mat3_cast(rotation);
		Mat3 scaled(1.0F);
		scaled[0] = turned[0] * scale.x;
		scaled[1] = turned[1] * scale.y;
		scaled[2] = turned[2] * scale.z;
		Mat4 out(scaled);
		out[3] = Vec4(position, 1.0F);
		return out;
	}

	namespace {

		template <class T>
		const T* slot_ptr(const std::vector<T>& values, std::optional<std::size_t> slot) {
			if (!slot || *slot >= values.size()) {
				return nullptr;
			}
			return &values[*slot];
		}

		template <class T>
		T* slot_ptr(std::vector<T>& values, std::optional<std::size_t> slot) {
			if (!slot || *slot >= values.size()) {
				return nullptr;
			}
			return &values[*slot];
		}

	} // namespace

	void Entities::push_slot() {
		transforms_.push_back(Transform::IDENTITY);
		previous_.push_back(Transform::IDENTITY);
		renderables_.push_back(Renderable::NOTHING);
		lights_.push_back(Light::NONE);
		emitters_.push_back(Emitter::NONE);
		terrains_.push_back(Terrain::NONE);
		decals_.push_back(Decal::NONE);
		masks_.emplace_back(std::nullopt);
		parents_.push_back(EntityId::NONE);
		hidden_.push_back(false);
		undecaled_.push_back(false);
		names_.push();
		records_.push();
		generations_.push_back(0);
		alive_.push_back(false);
	}

	std::optional<std::size_t> Entities::take_slot() {
		if (!free_.empty()) {
			const std::uint32_t index = free_.back();
			free_.pop_back();
			return static_cast<std::size_t>(index);
		}
		if (alive_.size() >= MAX_ENTITIES) {
			return std::nullopt;
		}
		push_slot();
		return alive_.size() - 1U;
	}

	EntityId Entities::spawn_at(const Transform& transform) {
		const auto slot = take_slot();
		if (!slot || *slot > UINT32_MAX) {
			return EntityId::NONE;
		}

		generations_[*slot] = generations_[*slot] == UINT32_MAX ? UINT32_MAX : generations_[*slot] + 1U;
		alive_[*slot] = true;
		transforms_[*slot] = transform;
		previous_[*slot] = transform;
		pending_.push_back(*slot);
		renderables_[*slot] = Renderable::NOTHING;
		lights_[*slot] = Light::NONE;
		emitters_[*slot] = Emitter::NONE;
		terrains_[*slot] = Terrain::NONE;
		decals_[*slot] = Decal::NONE;
		masks_[*slot] = std::nullopt;
		parents_[*slot] = EntityId::NONE;
		hidden_[*slot] = false;
		undecaled_[*slot] = false;
		names_.set(*slot, "");
		records_.clear(*slot);
		++live_;

		return EntityId::at(static_cast<std::uint32_t>(*slot), generations_[*slot]);
	}

	std::optional<std::size_t> Entities::resolve(EntityId id) const {
		const std::size_t slot = id.slot();
		if (id.generation() == 0 || slot >= alive_.size() || !alive_[slot] || generations_[slot] != id.generation()) {
			return std::nullopt;
		}
		return slot;
	}

	bool Entities::despawn(EntityId id) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}

		alive_[*slot] = false;
		transforms_[*slot] = Transform::IDENTITY;
		previous_[*slot] = Transform::IDENTITY;
		renderables_[*slot] = Renderable::NOTHING;
		lights_[*slot] = Light::NONE;
		emitters_[*slot] = Emitter::NONE;
		terrains_[*slot] = Terrain::NONE;
		parents_[*slot] = EntityId::NONE;
		free_.push_back(static_cast<std::uint32_t>(*slot));
		--live_;
		return true;
	}

	void Entities::clear() {
		for (std::size_t slot = 0; slot < alive_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}
			alive_[slot] = false;
			transforms_[slot] = Transform::IDENTITY;
			previous_[slot] = Transform::IDENTITY;
			renderables_[slot] = Renderable::NOTHING;
			lights_[slot] = Light::NONE;
			emitters_[slot] = Emitter::NONE;
			terrains_[slot] = Terrain::NONE;
			parents_[slot] = EntityId::NONE;
			free_.push_back(static_cast<std::uint32_t>(slot));
		}
		live_ = 0;
	}

	const Transform* Entities::transform(EntityId id) const {
		return slot_ptr(transforms_, resolve(id));
	}
	Transform* Entities::transform_mut(EntityId id) {
		return slot_ptr(transforms_, resolve(id));
	}
	const Renderable* Entities::renderable(EntityId id) const {
		return slot_ptr(renderables_, resolve(id));
	}
	Renderable* Entities::renderable_mut(EntityId id) {
		return slot_ptr(renderables_, resolve(id));
	}
	bool Entities::set_renderable(EntityId id, const Renderable& renderable) {
		Renderable* held = renderable_mut(id);
		if (held == nullptr) {
			return false;
		}
		*held = renderable;
		return true;
	}
	const Light* Entities::light(EntityId id) const {
		return slot_ptr(lights_, resolve(id));
	}
	Light* Entities::light_mut(EntityId id) {
		return slot_ptr(lights_, resolve(id));
	}
	bool Entities::set_light(EntityId id, const Light& light) {
		Light* held = light_mut(id);
		if (held == nullptr) {
			return false;
		}
		*held = light;
		return true;
	}
	const Emitter* Entities::emitter(EntityId id) const {
		return slot_ptr(emitters_, resolve(id));
	}
	Emitter* Entities::emitter_mut(EntityId id) {
		return slot_ptr(emitters_, resolve(id));
	}
	bool Entities::set_emitter(EntityId id, const Emitter& emitter) {
		Emitter* held = emitter_mut(id);
		if (held == nullptr) {
			return false;
		}
		*held = emitter;
		return true;
	}
	const Terrain* Entities::terrain(EntityId id) const {
		return slot_ptr(terrains_, resolve(id));
	}
	Terrain* Entities::terrain_mut(EntityId id) {
		return slot_ptr(terrains_, resolve(id));
	}
	bool Entities::set_terrain(EntityId id, const Terrain& terrain) {
		Terrain* held = terrain_mut(id);
		if (held == nullptr) {
			return false;
		}
		*held = terrain;
		return true;
	}
	const Decal* Entities::decal(EntityId id) const {
		return slot_ptr(decals_, resolve(id));
	}
	Decal* Entities::decal_mut(EntityId id) {
		return slot_ptr(decals_, resolve(id));
	}
	bool Entities::set_decal(EntityId id, const Decal& decal) {
		Decal* held = decal_mut(id);
		if (held == nullptr) {
			return false;
		}
		*held = decal;
		return true;
	}
	const Mask* Entities::mask(EntityId id) const {
		const auto slot = resolve(id);
		if (!slot || (*slot) >= masks_.size()) {
			return nullptr;
		}
		const std::optional<Mask>& held = masks_[*slot];
		return held.has_value() ? &*held : nullptr;
	}
	Mask* Entities::mask_mut(EntityId id) {
		const auto slot = resolve(id);
		if (!slot || (*slot) >= masks_.size()) {
			return nullptr;
		}
		std::optional<Mask>& held = masks_[*slot];
		return held.has_value() ? &*held : nullptr;
	}
	bool Entities::set_mask(EntityId id, std::optional<Mask> mask) {
		const auto slot = resolve(id);
		if (!slot || *slot >= masks_.size()) {
			return false;
		}
		masks_[*slot] = std::move(mask);
		return true;
	}
	std::string_view Entities::name(EntityId id) const {
		const auto slot = resolve(id);
		return slot ? names_.at(*slot) : std::string_view{};
	}
	bool Entities::set_name(EntityId id, std::string_view name) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		names_.set(*slot, name);
		return true;
	}

	EntityId Entities::parent(EntityId id) const {
		const auto slot = resolve(id);
		if (!slot) {
			return EntityId::NONE;
		}
		const EntityId parent = parents_[*slot];
		return resolve(parent) ? parent : EntityId::NONE;
	}

	bool Entities::set_parent(EntityId id, EntityId parent) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		if (!parent.is_some()) {
			parents_[*slot] = EntityId::NONE;
			return true;
		}
		if (!resolve(parent) || parent == id) {
			return false;
		}

		EntityId above = parent;
		for (std::size_t step = 0; step < MAX_ENTITIES; ++step) {
			above = this->parent(above);
			if (!above.is_some()) {
				break;
			}
			if (above == id) {
				return false;
			}
		}

		parents_[*slot] = parent;
		return true;
	}

	std::optional<Transform> Entities::placed(EntityId id) const {
		const auto slot = resolve(id);
		if (!slot) {
			return std::nullopt;
		}
		Transform placed = transforms_[*slot];
		EntityId above = parent(id);
		for (std::size_t step = 0; step < MAX_ENTITIES; ++step) {
			const auto parent_slot = resolve(above);
			if (!parent_slot) {
				break;
			}
			placed = transforms_[*parent_slot].then(placed);
			above = parent(above);
		}
		return placed;
	}

	bool Entities::set_placed(EntityId id, const Transform& world) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		const auto parent_world = placed(parent(id));
		transforms_[*slot] = parent_world ? Transform::local_of(world, *parent_world) : world;
		return true;
	}

	bool Entities::hidden(EntityId id) const {
		const auto slot = resolve(id);
		return slot && hidden_[*slot];
	}

	bool Entities::set_hidden(EntityId id, bool hidden) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		hidden_[*slot] = hidden;
		return true;
	}

	bool Entities::shown(EntityId id) const {
		if (!resolve(id)) {
			return false;
		}
		EntityId at = id;
		for (std::size_t step = 0; step < MAX_ENTITIES; ++step) {
			if (!at.is_some()) {
				return true;
			}
			if (hidden(at)) {
				return false;
			}
			at = parent(at);
		}
		return true;
	}

	bool Entities::takes_decals(EntityId id) const {
		const auto slot = resolve(id);
		return slot && !undecaled_[*slot];
	}

	bool Entities::set_takes_decals(EntityId id, bool takes) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		undecaled_[*slot] = !takes;
		return true;
	}

	std::optional<Value> Entities::field(EntityId id, std::size_t table, std::size_t column) const {
		const auto slot = resolve(id);
		return slot ? records_.field(table, column, *slot) : std::nullopt;
	}

	bool Entities::set_field(EntityId id, std::size_t table, std::size_t column, const Value& value) {
		const auto slot = resolve(id);
		return slot && records_.set_field(table, column, *slot, value);
	}

	std::vector<Noted> Entities::noted(EntityId id) const {
		const auto slot = resolve(id);
		return slot ? records_.noted(*slot) : std::vector<Noted>{};
	}

	std::vector<Refused> Entities::note(EntityId id, std::span<const Noted> noted) {
		const auto slot = resolve(id);
		return slot ? records_.note(*slot, noted) : std::vector<Refused>{};
	}

	std::span<const Noted> Entities::waiting(EntityId id) const {
		const auto slot = resolve(id);
		return slot ? records_.waiting(*slot) : std::span<const Noted>{};
	}

	void Entities::advance() {
		previous_ = transforms_;
		pending_.clear();
		pending_all_ = false;
	}

	void Entities::settle() {
		if (pending_all_) {
			previous_ = transforms_;
			pending_.clear();
			pending_all_ = false;
			return;
		}
		for (const std::size_t slot : pending_) {
			if (slot < previous_.size() && slot < transforms_.size()) {
				previous_[slot] = transforms_[slot];
			}
		}
		pending_.clear();
	}

	bool Entities::snap(EntityId id) {
		const auto slot = resolve(id);
		if (!slot) {
			return false;
		}
		pending_.push_back(*slot);
		return true;
	}

	std::optional<Transform> Entities::interpolated(EntityId id, float t) const {
		const auto slot = resolve(id);
		if (!slot) {
			return std::nullopt;
		}
		const Transform current = transforms_[*slot];
		const Transform previous = *slot < previous_.size() ? previous_[*slot] : current;
		return previous.lerp(current, std::clamp(t, 0.0F, 1.0F));
	}

	std::optional<Transform> Entities::blended(EntityId id, float t) const {
		auto placed = interpolated(id, t);
		if (!placed) {
			return std::nullopt;
		}
		EntityId above = parent(id);
		for (std::size_t step = 0; step < MAX_ENTITIES; ++step) {
			const auto parent_transform = interpolated(above, t);
			if (!parent_transform) {
				break;
			}
			placed = parent_transform->then(*placed);
			above = parent(above);
		}
		return placed;
	}

	std::vector<EntityEntry> Entities::iter() const {
		std::vector<EntityEntry> out;
		out.reserve(live_);
		for (std::size_t slot = 0; slot < alive_.size(); ++slot) {
			if (alive_[slot]) {
				out.push_back({
					.id = EntityId::at(static_cast<std::uint32_t>(slot), generations_[slot]),
					.transform = &transforms_[slot],
					.renderable = &renderables_[slot],
				});
			}
		}
		return out;
	}

	std::vector<EntityId> Entities::restore(std::span<const std::uint32_t> generations,
											std::span<const RestoreEntry> entries) {
		const std::size_t slots = std::min(generations.size(), MAX_ENTITIES);
		transforms_.assign(slots, Transform::IDENTITY);
		previous_.assign(slots, Transform::IDENTITY);
		renderables_.assign(slots, Renderable::NOTHING);
		lights_.assign(slots, Light::NONE);
		emitters_.assign(slots, Emitter::NONE);
		terrains_.assign(slots, Terrain::NONE);
		parents_.assign(slots, EntityId::NONE);
		hidden_.assign(slots, false);
		decals_.assign(slots, Decal::NONE);
		masks_.assign(slots, std::nullopt);
		undecaled_.assign(slots, false);
		names_.reset(slots);
		records_.reset(slots);
		generations_.assign(generations.begin(), generations.begin() + static_cast<std::ptrdiff_t>(slots));
		alive_.assign(slots, false);
		free_.clear();
		pending_.clear();
		pending_all_ = false;
		live_ = 0;

		std::vector<EntityId> handles;
		handles.reserve(entries.size());
		for (const RestoreEntry& entry : entries) {
			handles.push_back(put(entry.slot, entry.transform, entry.renderable));
		}
		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!alive_[slot]) {
				free_.push_back(static_cast<std::uint32_t>(slot));
			}
		}
		return handles;
	}

	EntityId Entities::graft(std::size_t slot, std::uint32_t generation, const Transform& transform,
							 const Renderable& renderable) {
		if (slot >= MAX_ENTITIES) {
			return EntityId::NONE;
		}
		while (alive_.size() <= slot) {
			push_slot();
			const std::size_t grown = alive_.size() - 1U;
			if (grown != slot) {
				free_.push_back(static_cast<std::uint32_t>(grown));
			}
		}
		if (slot >= alive_.size() || alive_[slot]) {
			return EntityId::NONE;
		}
		std::erase(free_, static_cast<std::uint32_t>(slot));
		generations_[slot] = generation;
		return put(slot, transform, renderable);
	}

	EntityId Entities::put(std::size_t slot, const Transform& transform, const Renderable& renderable) {
		if (slot >= alive_.size() || slot > UINT32_MAX || alive_[slot]) {
			return EntityId::NONE;
		}

		alive_[slot] = true;
		transforms_[slot] = transform;
		previous_[slot] = transform;
		renderables_[slot] = renderable;
		lights_[slot] = Light::NONE;
		emitters_[slot] = Emitter::NONE;
		terrains_[slot] = Terrain::NONE;
		decals_[slot] = Decal::NONE;
		masks_[slot] = std::nullopt;
		parents_[slot] = EntityId::NONE;
		hidden_[slot] = false;
		undecaled_[slot] = false;
		records_.clear(slot);
		generations_[slot] = std::max(generations_[slot], 1U);
		++live_;
		return EntityId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	EntityId Entities::at(std::size_t slot) const {
		if (slot >= alive_.size() || slot > UINT32_MAX || !alive_[slot]) {
			return EntityId::NONE;
		}
		return EntityId::at(static_cast<std::uint32_t>(slot), generation(slot));
	}

} // namespace colby::core::abi
