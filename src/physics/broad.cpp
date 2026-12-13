#include "physics/broad.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace colby::physics::broad {

	namespace {

		/// rust f32::total_cmp for the values a sweep can meet. nans are ordered
		/// with the sign bit first, exactly as total_cmp does; ordinary values use
		/// ieee ordering, including the infinities absent bounds sort by.
		[[nodiscard]] bool total_less(float one, float two) {
			const bool one_nan = std::isnan(one);
			const bool two_nan = std::isnan(two);
			if (one_nan || two_nan) {
				if (one_nan != two_nan) {
					return one_nan && std::signbit(one);
				}
				const auto a = std::bit_cast<std::uint32_t>(one);
				const auto b = std::bit_cast<std::uint32_t>(two);
				return std::signbit(one) ? a > b : a < b;
			}
			return one < two;
		}

		[[nodiscard]] bool total_same(float one, float two) {
			return one == two || (std::isnan(one) && std::isnan(two) &&
								  std::bit_cast<std::uint32_t>(one) == std::bit_cast<std::uint32_t>(two));
		}

	} // namespace

	std::optional<Vec3> Bounds::center() const {
		if (!(low.x <= high.x)) {
			return std::nullopt;
		}
		return (low + high) * 0.5F;
	}

	bool Bounds::touches(const Bounds& other) const {
		return low.x <= other.high.x && other.low.x <= high.x && low.y <= other.high.y && other.low.y <= high.y &&
			   low.z <= other.high.z && other.low.z <= high.z;
	}

	std::size_t Broad::widest() const {
		Vec3 low(std::numeric_limits<float>::infinity());
		Vec3 high(-std::numeric_limits<float>::infinity());

		for (const Bounds& held : boxes_) {
			if (const auto center = held.center()) {
				low = core::detail::glam_min(low, *center);
				high = core::detail::glam_max(high, *center);
			}
		}

		const Vec3 spread = high - low;
		std::size_t axis = 0;
		for (std::size_t next = 1; next < 3; ++next) {
			if (spread[static_cast<Vec3::length_type>(next)] > spread[static_cast<Vec3::length_type>(axis)]) {
				axis = next;
			}
		}
		return axis;
	}

	void Broad::sweep(const std::vector<std::optional<std::pair<Vec3, Vec3>>>& bounds,
					  std::vector<std::pair<std::size_t, std::size_t>>& into) {
		const auto began = std::chrono::steady_clock::now();

		into.clear();
		boxes_.clear();
		boxes_.reserve(bounds.size());
		for (const auto& found : bounds) {
			boxes_.push_back(found ? Bounds{.low = found->first, .high = found->second} : Bounds{});
		}

		const std::size_t count = boxes_.size();
		axis_ = widest();

		order_.clear();
		order_.reserve(count);
		for (std::size_t index = 0; index < count; ++index) {
			order_.push_back(index);
		}
		std::ranges::sort(order_, [this](std::size_t one, std::size_t other) {
			const float here = start(one);
			const float there = start(other);
			return total_less(here, there) || (total_same(here, there) && one < other);
		});

		for (std::size_t at = 0; at < order_.size(); ++at) {
			const std::size_t first = order_[at];
			if (first < boxes_.size()) {
				against(at, first, boxes_[first], into);
			}
		}

		tidy(into, count);
		spent_ = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - began);
	}

	void Broad::against(std::size_t at, std::size_t first, const Bounds& one,
						std::vector<std::pair<std::size_t, std::size_t>>& into) const {
		const float reach = one.high[static_cast<Vec3::length_type>(axis_)];

		for (std::size_t place = at + 1; place < order_.size(); ++place) {
			const std::size_t second = order_[place];
			if (start(second) > reach) {
				return;
			}
			if (second < boxes_.size() && one.touches(boxes_[second])) {
				into.emplace_back(std::min(first, second), std::max(first, second));
			}
		}
	}

	float Broad::start(std::size_t index) const {
		return index < boxes_.size() ? boxes_[index].low[static_cast<Vec3::length_type>(axis_)] :
									   std::numeric_limits<float>::infinity();
	}

	void Broad::tidy(std::vector<std::pair<std::size_t, std::size_t>>& into, std::size_t count) {
		pass(into, count, false);
		pass(into, count, true);
	}

	void Broad::pass(std::vector<std::pair<std::size_t, std::size_t>>& into, std::size_t count, bool leading) {
		counts_.clear();
		counts_.resize(count + 1, 0);

		for (const auto& [first, second] : into) {
			const std::size_t key = leading ? first : second;
			if (key < counts_.size()) {
				++counts_[key];
			}
		}

		std::size_t running = 0;
		for (std::size_t& bucket : counts_) {
			const std::size_t held = bucket;
			bucket = running;
			running += held;
		}

		scratch_.clear();
		scratch_.resize(into.size());
		for (const auto& pair : into) {
			const std::size_t key = leading ? pair.first : pair.second;
			if (key >= counts_.size()) {
				continue;
			}
			const std::size_t at = counts_[key];
			++counts_[key];
			if (at < scratch_.size()) {
				scratch_[at] = pair;
			}
		}

		into = scratch_;
	}

} // namespace colby::physics::broad
