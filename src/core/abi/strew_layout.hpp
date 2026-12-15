#pragma once

// the part of the strewing abi that needs a complete entity Transform.
// split from strew.hpp only because entity.hpp stores Mask and therefore
// already includes that header; semantically these are the same rust module.

#include "core/abi/entity.hpp"
#include "core/abi/mesh.hpp"
#include "core/api.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace colby::core::abi {

	/// what a layout was laid from: what, when it changes, lays it again.
	struct StrewKey {
		Strewing rule;
		std::pair<MeshId, std::uint32_t> ground{MeshId::NONE, 0};
		std::pair<MeshId, std::uint32_t> mesh{MeshId::NONE, 0};
		Transform local;
		std::uint64_t mask = 0;

		/// whether two keys would lay the same thing, compared bit for bit.
		[[nodiscard]] bool same(const StrewKey& other) const {
			const auto bits = [](const Transform& transform) {
				std::array<std::uint32_t, 10> words{};
				const std::array<float, 10> values{
					transform.position.x, transform.position.y, transform.position.z, transform.rotation.x,
					transform.rotation.y, transform.rotation.z, transform.rotation.w, transform.scale.x,
					transform.scale.y,	  transform.scale.z,
				};
				for (std::size_t index = 0; index < words.size(); ++index) {
					words[index] = std::bit_cast<std::uint32_t>(values[index]);
				}
				return words;
			};
			return rule.same(other.rule) && ground == other.ground && mesh == other.mesh && mask == other.mask &&
				   bits(local) == bits(other.local);
		}
	};

	/// what one strewing entity laid, and what from.
	struct Layout {
		EntityId entity;
		StrewKey key;
		Laid laid;
		MeshId solid = MeshId::NONE;
		std::uint32_t revision = 0;
	};

	/// every copy every strewing laid, by the strewing entity's slot.
	class Strewn {
	public:
		/// what the strewing entity in a slot laid, if anything.
		[[nodiscard]] const Layout* get(std::size_t slot) const {
			if (slot >= layouts_.size() || !layouts_[slot]) {
				return nullptr;
			}
			return &*layouts_[slot];
		}

		/// puts what a strewing entity laid in its slot and counts a laying.
		void put(std::size_t slot, Layout layout) {
			if (slot >= layouts_.size()) {
				layouts_.resize(slot + 1U);
			}
			revision_ = revision_ == UINT32_MAX ? 0U : revision_ + 1U;
			layout.revision = revision_;
			layouts_[slot] = std::move(layout);
		}

		/// takes what a slot laid away.
		std::optional<Layout> take(std::size_t slot) {
			if (slot >= layouts_.size()) {
				return std::nullopt;
			}
			std::optional<Layout> taken = std::move(layouts_[slot]);
			layouts_[slot].reset();
			if (taken) {
				revision_ = revision_ == UINT32_MAX ? 0U : revision_ + 1U;
			}
			return taken;
		}

		/// every occupied slot, in slot order.
		[[nodiscard]] std::vector<std::pair<std::size_t, const Layout*>> iter() const {
			std::vector<std::pair<std::size_t, const Layout*>> out;
			for (std::size_t slot = 0; slot < layouts_.size(); ++slot) {
				if (layouts_[slot]) {
					out.emplace_back(slot, &*layouts_[slot]);
				}
			}
			return out;
		}

		/// how many copies there are in the whole table.
		[[nodiscard]] std::size_t pieces() const {
			std::size_t count = 0;
			for (const auto& [slot, layout] : iter()) {
				static_cast<void>(slot);
				count += layout->laid.pieces.size();
			}
			return count;
		}

		/// how many layings and removals there have been.
		[[nodiscard]] std::uint32_t revision() const {
			return revision_;
		}

	private:
		std::vector<std::optional<Layout>> layouts_;
		std::uint32_t revision_ = 0;
	};

	/// lays a rule's copies out over a ground.
	[[nodiscard]] COLBY_CORE_API Laid lay_out(const MeshData& ground, const Strewing& rule, const Transform& local,
											  std::pair<Vec3, Vec3> bounds, const Mask* mask);

	/// the copies laid back into one mesh, for something to collide with.
	[[nodiscard]] COLBY_CORE_API MeshData solid(const Laid& laid, const MeshData& mesh, const Transform& local);

} // namespace colby::core::abi
