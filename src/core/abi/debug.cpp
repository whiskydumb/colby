#include "core/abi/debug.hpp"

#include <algorithm>
#include <limits>

namespace colby::core::abi::debug {

	namespace {
		void count_dropped(std::uint32_t& count) {
			if (count != std::numeric_limits<std::uint32_t>::max()) {
				++count;
			}
		}
	} // namespace

	void Debug::begin_step(float time) {
		std::erase_if(lines_, [time](const Line& line) { return line.expires <= time; });
		std::erase_if(labels_, [time](const Label& label) { return label.expires <= time; });
		now_ = time;
		dropped_ = 0;
	}

	void Debug::clear() {
		lines_.clear();
		labels_.clear();
		dropped_ = 0;
	}

	void Debug::line(const Vec3& from, const Vec3& to, const Vec3& color, float expires, bool on_top) {
		if (lines_.size() >= MAX_LINES) {
			count_dropped(dropped_);
			return;
		}
		lines_.push_back({.from = from, .to = to, .color = color, .expires = expires, .on_top = on_top});
	}

	void Debug::point(const Vec3& at, float size, const Vec3& color, float expires, bool on_top) {
		Pen(*this, expires, on_top).point(at, size, color);
	}

	void Debug::arrow(const Vec3& from, const Vec3& to, const Vec3& color, float expires, bool on_top) {
		Pen(*this, expires, on_top).arrow(from, to, color);
	}

	void Debug::cuboid(const Vec3& center, const Vec3& extents, const Quat& rotation, const Vec3& color, float expires,
					   bool on_top) {
		Pen(*this, expires, on_top).cuboid(center, extents, rotation, color);
	}

	void Debug::ball(const Vec3& center, float radius, const Vec3& color, float expires, bool on_top) {
		Pen(*this, expires, on_top).ball(center, radius, color);
	}

	void Debug::label(const Vec3& at, std::string_view text, const Vec3& color, float expires) {
		if (text.empty()) {
			return;
		}
		if (labels_.size() >= MAX_LABELS) {
			count_dropped(dropped_);
			return;
		}
		labels_.push_back({
			.at = at,
			.text = std::string(detail::character_prefix(text, MAX_LABEL_CHARS)),
			.color = color,
			.expires = expires,
		});
	}

} // namespace colby::core::abi::debug
