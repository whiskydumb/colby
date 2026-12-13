#include "core/abi/joint.hpp"

#include <algorithm>
#include <limits>

namespace colby::core::abi {

	std::vector<JointId> Joints::restore(std::span<const std::uint32_t> generations,
										 std::span<const JointRestoreEntry> entries) {
		const std::size_t slots = std::min(generations.size(), MAX_JOINTS);

		joints_.clear();
		joints_.resize(slots);
		names_.reset(slots);
		generations_.clear();
		generations_.insert(generations_.end(), generations.begin(),
							generations.begin() + static_cast<std::ptrdiff_t>(slots));
		alive_.clear();
		alive_.resize(slots, false);
		free_.clear();
		live_ = 0;

		std::vector<JointId> handles;
		handles.reserve(entries.size());
		for (const JointRestoreEntry& entry : entries) {
			handles.push_back(put(entry.slot, entry.joint));
		}

		for (std::size_t slot = 0; slot < slots; ++slot) {
			if (!alive_[slot]) {
				free_.push_back(static_cast<std::uint32_t>(slot));
			}
		}

		return handles;
	}

	JointId Joints::graft(std::size_t slot, std::uint32_t generation, const Joint& joint) {
		if (slot >= MAX_JOINTS) {
			return JointId::NONE;
		}

		while (joints_.size() <= slot) {
			joints_.emplace_back();
			names_.push();
			generations_.push_back(0);
			alive_.push_back(false);

			const std::size_t grown = joints_.size() - 1;
			if (grown != slot) {
				free_.push_back(static_cast<std::uint32_t>(grown));
			}
		}

		if (alive_[slot]) {
			return JointId::NONE;
		}

		std::erase(free_, static_cast<std::uint32_t>(slot));

		generations_[slot] = generation;
		return put(slot, joint);
	}

	JointId Joints::put(std::size_t slot, const Joint& joint) {
		if (slot >= alive_.size() || alive_[slot]) {
			return JointId::NONE;
		}

		alive_[slot] = true;
		joints_[slot] = joint;
		generations_[slot] = std::max(generations_[slot], 1U);
		++live_;

		return JointId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	void Joints::clear() {
		for (std::size_t slot = 0; slot < alive_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}

			alive_[slot] = false;
			joints_[slot] = Joint();
			free_.push_back(static_cast<std::uint32_t>(slot));
		}
		live_ = 0;
	}

	bool Joints::despawn(JointId id) {
		const std::optional<std::size_t> resolved = resolve(id);
		if (!resolved.has_value()) {
			return false;
		}

		const std::size_t slot = *resolved;
		alive_[slot] = false;
		joints_[slot] = Joint();
		free_.push_back(id.index());
		--live_;
		return true;
	}

	std::size_t Joints::forget(BodyId body) {
		std::vector<JointId> doomed;
		for (const JointEntry& entry : iter()) {
			if (entry.joint->first == body || entry.joint->second == body) {
				doomed.push_back(entry.id);
			}
		}

		const std::size_t broken = doomed.size();
		for (const JointId id : doomed) {
			despawn(id);
		}
		return broken;
	}

	bool Joints::set_name(JointId id, std::string_view name) {
		const std::optional<std::size_t> resolved = resolve(id);
		if (!resolved.has_value()) {
			return false;
		}

		names_.set(*resolved, name);
		return true;
	}

	std::vector<JointEntry> Joints::iter() const {
		std::vector<JointEntry> entries;
		entries.reserve(live_);
		for (std::size_t slot = 0; slot < joints_.size(); ++slot) {
			if (!alive_[slot]) {
				continue;
			}
			entries.push_back(JointEntry{
				.id = JointId::at(static_cast<std::uint32_t>(slot), generations_[slot]),
				.joint = &joints_[slot],
			});
		}
		return entries;
	}

	JointId Joints::spawn(const Joint& joint) {
		const std::optional<std::size_t> taken = take_slot();
		if (!taken.has_value()) {
			return JointId::NONE;
		}

		const std::size_t slot = *taken;
		if (generations_[slot] != std::numeric_limits<std::uint32_t>::max()) {
			++generations_[slot];
		}
		alive_[slot] = true;
		joints_[slot] = joint;
		// the one place a name is cleared.
		names_.set(slot, "");
		++live_;

		return JointId::at(static_cast<std::uint32_t>(slot), generations_[slot]);
	}

	std::optional<std::size_t> Joints::resolve(JointId id) const {
		if (!id.is_some()) {
			return std::nullopt;
		}

		const std::size_t slot = id.slot();
		if (slot >= alive_.size() || !alive_[slot] || generations_[slot] != id.generation()) {
			return std::nullopt;
		}
		return slot;
	}

	std::optional<std::size_t> Joints::take_slot() {
		if (!free_.empty()) {
			const std::uint32_t index = free_.back();
			free_.pop_back();
			return static_cast<std::size_t>(index);
		}

		if (joints_.size() >= MAX_JOINTS) {
			return std::nullopt;
		}

		joints_.emplace_back();
		names_.push();
		generations_.push_back(0);
		alive_.push_back(false);
		return joints_.size() - 1;
	}

} // namespace colby::core::abi
