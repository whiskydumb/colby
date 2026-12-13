#include "physics/solve.hpp"

#include <algorithm>
#include <cmath>

namespace colby::physics::solve {

	namespace {

		using core::detail::glam_cross;
		using core::detail::glam_dot;
		using core::detail::glam_length;
		using core::detail::glam_length_squared;
		using core::detail::glam_mat3_add;
		using core::detail::glam_mat3_determinant;
		using core::detail::glam_mat3_from_diagonal;
		using core::detail::glam_mat3_inverse;
		using core::detail::glam_mat3_mul;
		using core::detail::glam_mat3_mul_vec3;
		using core::detail::glam_mat3_sub;
		using core::detail::glam_normalize_or;
		using core::detail::glam_normalize_or_zero;
		using core::detail::glam_quat_from_scaled_axis;
		using core::detail::glam_quat_inverse;
		using core::detail::glam_quat_mul;
		using core::detail::glam_quat_normalize;
		using core::detail::rust_clamp;
		using core::detail::rust_max;
		using core::detail::rust_mul_add;

		constexpr float TAU = 6.2831855F;

		/// notes any body of a pair that something moving is leaning on.
		void disturbed(const Bodies& bodies, const contact::Manifold& manifold, std::vector<BodyId>& into) {
			const std::array pairs{
				std::pair{manifold.first, manifold.second},
				std::pair{manifold.second, manifold.first},
			};

			for (const auto& [sleeper, other] : pairs) {
				const Body* asleep = bodies.get(sleeper);
				const Body* disturber = bodies.get(other);
				if (asleep != nullptr && asleep->sleeping && disturber != nullptr && disturbs(*disturber)) {
					into.push_back(sleeper);
				}
			}
		}

		/// marks a slot as touching something, if there is such a slot.
		void touch(std::vector<bool>& touching, std::size_t slot) {
			if (slot < touching.size()) {
				touching[slot] = true;
			}
		}

	} // namespace

	std::size_t detail::CacheKeyHash::operator()(const CacheKey& key) const {
		auto hash = static_cast<std::size_t>(key.first.index());
		hash = (hash * 1315423911U) + key.first.generation();
		hash = (hash * 1315423911U) + key.second.index();
		hash = (hash * 1315423911U) + key.second.generation();
		hash = (hash * 1315423911U) + key.shard;
		return hash;
	}

	Spring Spring::of(const Joint& joint, float dt) {
		if (joint.stiffness <= 0.0F) {
			return rigid();
		}

		const float omega = TAU * joint.stiffness;
		const float zeta = rust_max(joint.damping, 0.0F);
		const float reach = rust_mul_add(2.0F, zeta, dt * omega);
		const float quality = dt * omega * reach;

		if (quality <= detail::EPSILON || reach <= detail::EPSILON) {
			return rigid();
		}

		return {.bias = dt * omega / reach, .push = quality / (quality + 1.0F)};
	}

	Vec3 hold(Vec3& total, const Vec3& wanted, float ceiling) {
		const Vec3 held =
			ceiling > 0.0F && glam_length(wanted) > ceiling ? glam_normalize_or_zero(wanted) * ceiling : wanted;
		const Vec3 applied = held - total;
		total = held;
		return applied;
	}

	bool disturbs(const Body& body) {
		if (body.movable()) {
			return !body.sleeping;
		}

		return body.kind == core::abi::BodyKind::Kinematic && (glam_length_squared(body.velocity) > detail::EPSILON ||
															   glam_length_squared(body.angular) > detail::EPSILON);
	}

	Mat3 skew(const Vec3& arm) {
		return {Vec3(0.0F, arm.z, -arm.y), Vec3(-arm.z, 0.0F, arm.x), Vec3(arm.y, -arm.x, 0.0F)};
	}

	std::array<Vec3, 2> across(const Vec3& normal) {
		const Vec3 helper = std::abs(normal.x) < 0.9F ? Vec3(1.0F, 0.0F, 0.0F) : Vec3(0.0F, 1.0F, 0.0F);
		const Vec3 first = glam_normalize_or(glam_cross(normal, helper), Vec3(1.0F, 0.0F, 0.0F));
		return {first, glam_normalize_or(glam_cross(normal, first), Vec3(0.0F, 0.0F, 1.0F))};
	}

	void Solver::forget() {
		resting_.clear();
		cache_.clear();
	}

	void Solver::run(Bodies& bodies, const Joints& joints, const std::vector<contact::Manifold>& manifolds,
					 const Vec3& gravity, float dt, std::size_t passes) {
		load(bodies);
		wake(bodies, manifolds);
		rouse(bodies, joints);
		accelerate(bodies, gravity, dt);
		rows(bodies, manifolds, dt);
		warm();

		spent_.clear();
		spent_.resize(joints.slots(), Spent{});

		for (std::size_t pass = 0; pass < std::clamp(passes, std::size_t{1}, MAX_PASSES); ++pass) {
			for (const auto [id, joint] : joints.iter()) {
				this->joint(id.slot(), *joint, dt);
			}
			push();
		}

		for (std::size_t pass = 0; pass < detail::POSITION_PASSES; ++pass) {
			separate();
		}

		remember(manifolds);
		rest(bodies, manifolds, dt);
		island(bodies, manifolds);
		integrate(bodies, dt);
	}

	void Solver::rest(const Bodies& bodies, const std::vector<contact::Manifold>& manifolds, float dt) {
		touching_.clear();
		touching_.resize(bodies.slots(), false);

		for (const contact::Manifold& manifold : manifolds) {
			touch(touching_, manifold.first.slot());
			touch(touching_, manifold.second.slot());
		}

		for (const auto [id, body] : bodies.iter()) {
			const std::size_t slot = id.slot();
			if (slot >= inverse_mass_.size() || inverse_mass_[slot] <= 0.0F) {
				continue;
			}

			const bool still = glam_length(velocity_[slot]) < detail::SLEEP_SPEED &&
							   glam_length(angular_[slot]) < detail::SLEEP_SPIN && touching_[slot];
			resting_[slot] = still ? resting_[slot] + dt : 0.0F;
		}
	}

	void Solver::island(Bodies& bodies, const std::vector<contact::Manifold>& manifolds) {
		const std::size_t slots = bodies.slots();
		parent_.clear();
		parent_.reserve(slots);
		for (std::size_t slot = 0; slot < slots; ++slot) {
			parent_.push_back(slot);
		}

		for (const contact::Manifold& manifold : manifolds) {
			const std::size_t first = manifold.first.slot();
			const std::size_t second = manifold.second.slot();
			if (awake(first) && awake(second)) {
				join(first, second);
			}
		}

		std::vector<bool> ready(slots, true);
		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!awake(slot)) {
				continue;
			}
			if (resting_[slot] < detail::SLEEP_AFTER) {
				ready[root(slot)] = false;
			}
		}

		std::vector<BodyId> handles;
		handles.reserve(bodies.size());
		for (const auto [id, body] : bodies.iter()) {
			handles.push_back(id);
		}

		for (const BodyId id : handles) {
			const std::size_t slot = id.slot();
			if (!awake(slot) || slot >= parent_.size() || !ready[root(slot)]) {
				continue;
			}

			velocity_[slot] = Vec3(0.0F);
			angular_[slot] = Vec3(0.0F);
			inverse_mass_[slot] = 0.0F;

			if (Body* body = bodies.get_mut(id)) {
				body->velocity = Vec3(0.0F);
				body->angular = Vec3(0.0F);
				body->sleeping = true;
			}
		}
	}

	bool Solver::awake(std::size_t slot) const {
		return slot < inverse_mass_.size() && inverse_mass_[slot] > 0.0F;
	}

	std::size_t Solver::root(std::size_t slot) {
		std::size_t current = slot;
		while (parent_[current] != current) {
			parent_[current] = parent_[parent_[current]];
			current = parent_[current];
		}
		return current;
	}

	void Solver::join(std::size_t first, std::size_t second) {
		const std::size_t one = root(first);
		const std::size_t other = root(second);
		if (one != other) {
			parent_[one] = other;
		}
	}

	void Solver::warm() {
		for (const Row& row : rows_) {
			const Vec3 impulse = row.normal * row.normal_impulse + row.tangents[0] * row.tangent_impulse[0] +
								 row.tangents[1] * row.tangent_impulse[1];
			apply(row.first, row.second, row.from_first, row.from_second, impulse);
		}
	}

	void Solver::remember(const std::vector<contact::Manifold>& manifolds) {
		cache_.clear();

		for (const Row& row : rows_) {
			if (row.manifold >= manifolds.size()) {
				continue;
			}
			const contact::Manifold& manifold = manifolds[row.manifold];
			auto& kept =
				cache_
					.try_emplace(
						detail::CacheKey{.first = manifold.first, .second = manifold.second, .shard = manifold.shard})
					.first->second;
			const auto found = std::ranges::find_if(kept, [](const Remembered& it) { return !it.real; });
			if (found == kept.end()) {
				continue;
			}
			*found = Remembered{
				.id = row.feature,
				.normal_impulse = row.normal_impulse,
				.tangent_impulse = row.tangent_impulse,
				.real = true,
			};
		}
	}

	void Solver::rouse(Bodies& bodies, const Joints& joints) {
		std::vector<BodyId> woken;

		for (const auto [id, joint] : joints.iter()) {
			const bool stirring = (bodies.get(joint->first) != nullptr && disturbs(*bodies.get(joint->first))) ||
								  (bodies.get(joint->second) != nullptr && disturbs(*bodies.get(joint->second)));
			if (!stirring) {
				continue;
			}
			for (const BodyId body : {joint->first, joint->second}) {
				const Body* held = bodies.get(body);
				if (held != nullptr && held->sleeping) {
					woken.push_back(body);
				}
			}
		}

		for (const BodyId id : woken) {
			revive(bodies, id);
		}
	}

	void Solver::joint(std::size_t slot, const Joint& joint, float dt) {
		const std::size_t world = center_.size() - 1;
		const std::size_t first = joint.first.slot();
		std::size_t second = joint.second.slot();

		if (first >= world) {
			return;
		}

		const bool anchored = !joint.second.is_some() || second >= world;
		if (anchored) {
			second = world;
		}

		const Vec3 one = center_[first] + core::detail::glam_quat_mul_vec3(rotation_[first], joint.first_anchor);
		Vec3 other;
		if (anchored) {
			center_[world] = joint.second_anchor;
			rotation_[world] = Quat(1.0F, 0.0F, 0.0F, 0.0F);
			velocity_[world] = Vec3(0.0F);
			angular_[world] = Vec3(0.0F);
			other = joint.second_anchor;
		} else {
			other = center_[second] + core::detail::glam_quat_mul_vec3(rotation_[second], joint.second_anchor);
		}

		if (slot >= spent_.size()) {
			return;
		}

		const Spring spring = Spring::of(joint, dt);
		switch (joint.kind) {
		case core::abi::JointKind::Rope:
			rope(slot, joint, {first, second}, {one, other}, dt, spring);
			break;
		case core::abi::JointKind::Ball:
			pinned(slot, joint, {first, second}, {one, other}, dt, spring);
			break;
		case core::abi::JointKind::Weld:
		case core::abi::JointKind::Axis:
			pinned(slot, joint, {first, second}, {one, other}, dt, spring);
			aligned(slot, joint, {first, second}, dt, spring);
			break;
		}
	}

	void Solver::rope(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots,
					  std::pair<Vec3, Vec3> anchors, float dt, const Spring& spring) {
		const auto [first, second] = slots;
		const Vec3 between = anchors.second - anchors.first;
		const float stretch = glam_length(between) - rust_max(joint.length, 0.0F);
		if (stretch <= 0.0F) {
			return;
		}

		const Vec3 along = glam_normalize_or(between, Vec3(0.0F, 1.0F, 0.0F));
		const auto [from_first, from_second] = arms(slots, anchors);
		const float closing = glam_dot(relative(first, second, from_first, from_second), along);
		const float mass = effective(first, second, from_first, from_second, along);
		const float mend = spring.bias * rust_max(stretch - detail::JOINT_SLOP, 0.0F) / dt;
		const float rigid = -(closing + mend) * mass;
		const Vec3 already = spent_[slot].linear;
		const Vec3 wanted = already + along * (rigid * spring.push) - already * spring.relax();
		const Vec3 applied = hold(spent_[slot].linear, wanted, joint.max_impulse);
		apply(first, second, from_first, from_second, applied);
	}

	void Solver::pinned(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots,
						std::pair<Vec3, Vec3> anchors, float dt, const Spring& spring) {
		const auto [first, second] = slots;
		const auto [from_first, from_second] = arms(slots, anchors);
		const Vec3 drift = anchors.second - anchors.first;
		const Vec3 closing = relative(first, second, from_first, from_second);

		Mat3 mass = glam_mat3_from_diagonal(Vec3(inverse_mass_[first] + inverse_mass_[second]));
		mass = glam_mat3_sub(mass,
							 glam_mat3_mul(glam_mat3_mul(skew(from_first), inverse_inertia_[first]), skew(from_first)));
		mass = glam_mat3_sub(
			mass, glam_mat3_mul(glam_mat3_mul(skew(from_second), inverse_inertia_[second]), skew(from_second)));

		if (std::abs(glam_mat3_determinant(mass)) < detail::EPSILON) {
			return;
		}

		const Vec3 mend = drift * (spring.bias / dt);
		const Vec3 rigid = glam_mat3_mul_vec3(glam_mat3_inverse(mass), -(closing + mend));
		const Vec3 already = spent_[slot].linear;
		const Vec3 wanted = already + rigid * spring.push - already * spring.relax();
		const Vec3 applied = hold(spent_[slot].linear, wanted, joint.max_impulse);
		apply(first, second, from_first, from_second, applied);
	}

	void Solver::aligned(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots, float dt,
						 const Spring& spring) {
		const auto [first, second] = slots;
		const Quat relative = glam_quat_mul(rotation_[second], glam_quat_inverse(rotation_[first]));
		const Quat drift = glam_quat_mul(relative, glam_quat_inverse(joint.rest));
		Vec3 error = Vec3(drift.x, drift.y, drift.z) * 2.0F;
		if (drift.w < 0.0F) {
			error = -error;
		}

		Vec3 closing = angular_[second] - angular_[first];
		Mat3 mass = glam_mat3_add(inverse_inertia_[first], inverse_inertia_[second]);

		if (joint.kind == core::abi::JointKind::Axis) {
			const Vec3 axis = glam_normalize_or(core::detail::glam_quat_mul_vec3(rotation_[first], joint.axis),
												Vec3(0.0F, 1.0F, 0.0F));
			error -= axis * glam_dot(error, axis);
			closing -= axis * glam_dot(closing, axis);
			mass = glam_mat3_add(mass, glam_mat3_from_diagonal(Vec3(detail::EPSILON)));
		}

		if (std::abs(glam_mat3_determinant(mass)) < detail::EPSILON) {
			return;
		}

		const Vec3 mend = error * (spring.bias / dt);
		Vec3 rigid = glam_mat3_mul_vec3(glam_mat3_inverse(mass), -(closing + mend));

		if (joint.kind == core::abi::JointKind::Axis) {
			const Vec3 axis = glam_normalize_or(core::detail::glam_quat_mul_vec3(rotation_[first], joint.axis),
												Vec3(0.0F, 1.0F, 0.0F));
			rigid -= axis * glam_dot(rigid, axis);
		}

		const Vec3 already = spent_[slot].angular;
		const Vec3 wanted = already + rigid * spring.push - already * spring.relax();
		const Vec3 impulse = hold(spent_[slot].angular, wanted, joint.max_torque);

		angular_[first] -= glam_mat3_mul_vec3(inverse_inertia_[first], impulse);
		angular_[second] += glam_mat3_mul_vec3(inverse_inertia_[second], impulse);
	}

	std::pair<Vec3, Vec3> Solver::arms(std::pair<std::size_t, std::size_t> slots, std::pair<Vec3, Vec3> anchors) const {
		return {anchors.first - center_[slots.first], anchors.second - center_[slots.second]};
	}

	void Solver::revive(Bodies& bodies, BodyId id) {
		const std::size_t slot = id.slot();
		if (Body* body = bodies.get_mut(id)) {
			body->sleeping = false;
			inverse_mass_[slot] = body->inverse_mass();
			inverse_inertia_[slot] = contact::inverse_inertia(*body);
		}
		if (slot < resting_.size()) {
			resting_[slot] = 0.0F;
		}
	}

	void Solver::load(const Bodies& bodies) {
		const std::size_t slots = bodies.slots() + 1;

		inverse_mass_.clear();
		inverse_mass_.resize(slots, 0.0F);
		inverse_inertia_.clear();
		inverse_inertia_.resize(slots, Mat3(0.0F));
		center_.clear();
		center_.resize(slots, Vec3(0.0F));
		velocity_.clear();
		velocity_.resize(slots, Vec3(0.0F));
		angular_.clear();
		angular_.resize(slots, Vec3(0.0F));
		rotation_.clear();
		rotation_.resize(slots, Quat(1.0F, 0.0F, 0.0F, 0.0F));
		pseudo_.clear();
		pseudo_.resize(slots, Vec3(0.0F));
		resting_.resize(slots, 0.0F);

		for (const auto [id, body] : bodies.iter()) {
			const std::size_t slot = id.slot();
			center_[slot] = body->transform.position;
			velocity_[slot] = body->velocity;
			angular_[slot] = body->angular;
			rotation_[slot] = body->transform.rotation;

			if (body->movable() && !body->sleeping) {
				inverse_mass_[slot] = body->inverse_mass();
				inverse_inertia_[slot] = contact::inverse_inertia(*body);
			}
		}
	}

	void Solver::wake(Bodies& bodies, const std::vector<contact::Manifold>& manifolds) {
		std::vector<BodyId> woken;
		for (const contact::Manifold& manifold : manifolds) {
			disturbed(bodies, manifold, woken);
		}
		for (const BodyId id : woken) {
			revive(bodies, id);
		}
	}

	void Solver::accelerate(const Bodies& bodies, const Vec3& gravity, float dt) {
		for (const auto [id, body] : bodies.iter()) {
			const std::size_t slot = id.slot();
			if (inverse_mass_[slot] <= 0.0F) {
				continue;
			}

			if (!body->weightless) {
				velocity_[slot] += gravity * dt;
			}

			velocity_[slot] += body->force * inverse_mass_[slot] * dt;
			angular_[slot] += glam_mat3_mul_vec3(inverse_inertia_[slot], body->torque) * dt;
			velocity_[slot] *= 1.0F / rust_mul_add(dt, detail::LINEAR_DAMPING, 1.0F);
			angular_[slot] *= 1.0F / rust_mul_add(dt, detail::ANGULAR_DAMPING, 1.0F);
		}
	}

	void Solver::rows(const Bodies& bodies, const std::vector<contact::Manifold>& manifolds, float dt) {
		rows_.clear();
		groups_.clear();

		for (std::size_t index = 0; index < manifolds.size(); ++index) {
			const contact::Manifold& manifold = manifolds[index];
			const std::size_t first = manifold.first.slot();
			const std::size_t second = manifold.second.slot();
			const float first_mass = first < inverse_mass_.size() ? inverse_mass_[first] : 0.0F;
			const float second_mass = second < inverse_mass_.size() ? inverse_mass_[second] : 0.0F;
			if (first_mass <= 0.0F && second_mass <= 0.0F) {
				continue;
			}
			if (bodies.get(manifold.first) == nullptr || bodies.get(manifold.second) == nullptr) {
				continue;
			}

			const std::size_t start = rows_.size();
			append(index, manifold, {first, second}, dt);
			if (rows_.size() > start) {
				groups_.emplace_back(start, rows_.size());
			}
		}
	}

	void Solver::append(std::size_t index, const contact::Manifold& manifold, std::pair<std::size_t, std::size_t> slots,
						float dt) {
		std::optional<std::array<Remembered, detail::REMEMBERED>> remembered;
		if (const auto found = cache_.find(
				detail::CacheKey{.first = manifold.first, .second = manifold.second, .shard = manifold.shard});
			found != cache_.end()) {
			remembered = found->second;
		}

		for (const contact::Contact& point : manifold.real_points()) {
			Row row = this->row(index, manifold, slots, point, dt);
			if (remembered.has_value()) {
				seed(row, *remembered);
			}
			rows_.push_back(row);
		}
	}

	Row Solver::row(std::size_t manifold_index, const contact::Manifold& manifold,
					std::pair<std::size_t, std::size_t> slots, const contact::Contact& point, float dt) const {
		const auto [first, second] = slots;
		const Vec3 normal = manifold.normal;
		const Vec3 from_first = point.position - center_[first];
		const Vec3 from_second = point.position - center_[second];
		const std::array<Vec3, 2> tangents = across(normal);
		const float approach = glam_dot(relative(first, second, from_first, from_second), normal);
		const float bounce = approach < -detail::BOUNCE_FLOOR ? -manifold.restitution * approach : 0.0F;

		return Row{
			.feature = point.id,
			.manifold = manifold_index,
			.first = first,
			.second = second,
			.normal = normal,
			.tangents = tangents,
			.from_first = from_first,
			.from_second = from_second,
			.normal_mass = effective(first, second, from_first, from_second, normal),
			.tangent_mass =
				{
					effective(first, second, from_first, from_second, tangents[0]),
					effective(first, second, from_first, from_second, tangents[1]),
				},
			.bounce = bounce,
			.recovery = detail::RECOVERY * rust_max(point.depth - detail::SLOP, 0.0F) / dt,
			.normal_impulse = 0.0F,
			.tangent_impulse = {0.0F, 0.0F},
			.push_impulse = 0.0F,
			.friction = manifold.friction,
		};
	}

	Vec3 Solver::relative(std::size_t first, std::size_t second, const Vec3& from_first,
						  const Vec3& from_second) const {
		const Vec3 at_first = velocity_[first] + glam_cross(angular_[first], from_first);
		const Vec3 at_second = velocity_[second] + glam_cross(angular_[second], from_second);
		return at_second - at_first;
	}

	Vec3 Solver::relative_pseudo(std::size_t first, std::size_t second) const {
		return pseudo_[second] - pseudo_[first];
	}

	float Solver::effective(std::size_t first, std::size_t second, const Vec3& from_first, const Vec3& from_second,
							const Vec3& direction) const {
		const Vec3 turn_first = glam_cross(from_first, direction);
		const Vec3 turn_second = glam_cross(from_second, direction);
		const float total =
			inverse_mass_[first] + inverse_mass_[second] +
			glam_dot(direction, glam_cross(glam_mat3_mul_vec3(inverse_inertia_[first], turn_first), from_first)) +
			glam_dot(direction, glam_cross(glam_mat3_mul_vec3(inverse_inertia_[second], turn_second), from_second));
		return total > detail::EPSILON ? 1.0F / total : 0.0F;
	}

	void Solver::push() {
		for (const auto [start, end] : groups_) {
			together(start, end);
			for (std::size_t row = start; row < end; ++row) {
				rub(row);
			}
		}
	}

	void Solver::together(std::size_t start, std::size_t end) {
		std::array<float, convex::MAX_CONTACTS> applied{};
		const std::size_t count = std::min(end - start, convex::MAX_CONTACTS);

		for (std::size_t slot = 0; slot < count; ++slot) {
			const std::size_t index = start + slot;
			const Row row = rows_[index];
			const float closing =
				glam_dot(relative(row.first, row.second, row.from_first, row.from_second), row.normal);
			const float wanted = -(closing - row.bounce) * row.normal_mass;
			const float total = rust_max(row.normal_impulse + wanted, 0.0F);
			applied[slot] = total - row.normal_impulse;
			rows_[index].normal_impulse = total;
		}

		for (std::size_t slot = 0; slot < count; ++slot) {
			const std::size_t index = start + slot;
			const Row row = rows_[index];
			apply(row.first, row.second, row.from_first, row.from_second, row.normal * applied[slot]);
		}
	}

	void Solver::rub(std::size_t index) {
		const Row row = rows_[index];
		const float limit = row.friction * row.normal_impulse;

		for (std::size_t axis = 0; axis < 2; ++axis) {
			const Vec3 across = row.tangents[axis];
			const float sliding = glam_dot(relative(row.first, row.second, row.from_first, row.from_second), across);
			const float wanted = -sliding * row.tangent_mass[axis];
			const float total = rust_clamp(row.tangent_impulse[axis] + wanted, -limit, limit);
			const float applied = total - row.tangent_impulse[axis];
			rows_[index].tangent_impulse[axis] = total;
			apply(row.first, row.second, row.from_first, row.from_second, across * applied);
		}
	}

	void Solver::separate() {
		for (Row& row : rows_) {
			const float approach = glam_dot(relative_pseudo(row.first, row.second), row.normal);
			const float wanted = -(approach - row.recovery) * row.normal_mass;
			const float total = rust_max(row.push_impulse + wanted, 0.0F);
			const float applied = total - row.push_impulse;
			row.push_impulse = total;

			const Vec3 impulse = row.normal * applied;
			pseudo_[row.first] -= impulse * inverse_mass_[row.first];
			pseudo_[row.second] += impulse * inverse_mass_[row.second];
		}
	}

	void Solver::apply(std::size_t first, std::size_t second, const Vec3& from_first, const Vec3& from_second,
					   const Vec3& impulse) {
		velocity_[first] -= impulse * inverse_mass_[first];
		velocity_[second] += impulse * inverse_mass_[second];
		angular_[first] -= glam_mat3_mul_vec3(inverse_inertia_[first], glam_cross(from_first, impulse));
		angular_[second] += glam_mat3_mul_vec3(inverse_inertia_[second], glam_cross(from_second, impulse));
	}

	void Solver::integrate(Bodies& bodies, float dt) const {
		std::vector<BodyId> handles;
		handles.reserve(bodies.size());
		for (const auto [id, body] : bodies.iter()) {
			handles.push_back(id);
		}

		for (const BodyId id : handles) {
			const std::size_t slot = id.slot();
			if (slot >= inverse_mass_.size() || inverse_mass_[slot] <= 0.0F) {
				continue;
			}

			const Vec3 velocity = velocity_[slot];
			const Vec3 angular = angular_[slot];
			Body* body = bodies.get_mut(id);
			if (body == nullptr) {
				continue;
			}

			body->velocity = velocity;
			body->angular = angular;
			const Vec3 motion = velocity + pseudo_[slot];
			body->transform.position += motion * dt;
			body->transform.rotation =
				glam_quat_normalize(glam_quat_mul(glam_quat_from_scaled_axis(angular * dt), body->transform.rotation));
		}
	}

	void seed(Row& row, const std::array<Remembered, detail::REMEMBERED>& previous) {
		const auto found =
			std::ranges::find_if(previous, [&row](const Remembered& it) { return it.real && it.id == row.feature; });
		if (found == previous.end()) {
			return;
		}
		row.normal_impulse = found->normal_impulse;
		row.tangent_impulse = found->tangent_impulse;
	}

} // namespace colby::physics::solve
