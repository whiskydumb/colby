#pragma once

// which pairs of bodies are worth asking about, out of all of them.

#include "core/math.hpp"

#include <chrono>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace colby::physics::broad {

	using core::Vec3;

	/// a body's axis-aligned bounds.
	struct Bounds {
		Vec3 low = Vec3(std::numeric_limits<float>::infinity());
		Vec3 high = Vec3(-std::numeric_limits<float>::infinity());

		/// the middle of it, or nothing where there is no box.
		[[nodiscard]] std::optional<Vec3> center() const;

		/// whether two of them share any space.
		[[nodiscard]] bool touches(const Bounds& other) const;
	};

	/// the scratch a sweep needs, kept so that a step allocates nothing.
	class Broad {
	public:
		/// fills `into` with every pair whose bounds overlap, in index order.
		void sweep(const std::vector<std::optional<std::pair<Vec3, Vec3>>>& bounds,
				   std::vector<std::pair<std::size_t, std::size_t>>& into);

		/// how long the last sweep took, bounds and sorts and all.
		[[nodiscard]] std::chrono::nanoseconds spent() const {
			return spent_;
		}

		/// which axis the last sweep sorted along.
		[[nodiscard]] std::size_t axis() const {
			return axis_;
		}

	private:
		std::vector<Bounds> boxes_;
		std::vector<std::size_t> order_;
		std::vector<std::pair<std::size_t, std::size_t>> scratch_;
		std::vector<std::size_t> counts_;
		std::size_t axis_ = 0;
		std::chrono::nanoseconds spent_{0};

		[[nodiscard]] std::size_t widest() const;
		[[nodiscard]] float start(std::size_t index) const;
		void against(std::size_t at, std::size_t first, const Bounds& one,
					 std::vector<std::pair<std::size_t, std::size_t>>& into) const;
		void tidy(std::vector<std::pair<std::size_t, std::size_t>>& into, std::size_t count);
		void pass(std::vector<std::pair<std::size_t, std::size_t>>& into, std::size_t count, bool leading);
	};

} // namespace colby::physics::broad
