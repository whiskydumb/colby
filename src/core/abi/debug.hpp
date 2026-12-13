#pragma once

// lines, shapes and words drawn over the world so something invisible can be looked at.

#include "core/api.hpp"
#include "core/math.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace colby::core::abi::debug {

	inline constexpr std::size_t MAX_LINES = 65536;
	inline constexpr std::size_t MAX_LABELS = 1024;
	inline constexpr std::size_t MAX_LABEL_CHARS = 128;
	inline constexpr Vec3 WHITE{1.0F, 1.0F, 1.0F};
	inline constexpr Vec3 RED{1.0F, 0.1F, 0.1F};
	inline constexpr Vec3 GREEN{0.1F, 1.0F, 0.1F};
	inline constexpr Vec3 BLUE{0.2F, 0.4F, 1.0F};
	inline constexpr Vec3 YELLOW{1.0F, 0.9F, 0.1F};
	inline constexpr Vec3 CYAN{0.1F, 0.9F, 1.0F};
	inline constexpr Vec3 MAGENTA{1.0F, 0.2F, 0.8F};
	inline constexpr Vec3 ORANGE{1.0F, 0.5F, 0.05F};
	inline constexpr Vec3 GRAY{0.55F, 0.55F, 0.55F};

	struct Line {
		Vec3 from = Vec3(0.0F);
		Vec3 to = Vec3(0.0F);
		Vec3 color = Vec3(0.0F);
		float expires = 0.0F;
		bool on_top = false;
		[[nodiscard]] bool operator==(const Line&) const = default;
	};

	struct Label {
		Vec3 at = Vec3(0.0F);
		std::string text;
		Vec3 color = Vec3(0.0F);
		float expires = 0.0F;
		[[nodiscard]] bool operator==(const Label&) const = default;
	};

	namespace detail {
		inline constexpr std::size_t CIRCLE_SEGMENTS = 24;
		inline constexpr float BARB = 0.15F;
		inline constexpr float BARB_SPREAD = 0.5F;
		inline constexpr std::array<std::array<std::size_t, 2>, 12> BOX_EDGES{
			{
				{0, 1},
				{1, 2},
				{2, 3},
				{3, 0},
				{4, 5},
				{5, 6},
				{6, 7},
				{7, 4},
				{0, 4},
				{1, 5},
				{2, 6},
				{3, 7},
			},
		};
		inline constexpr std::array<std::array<float, 3>, 8> BOX_SIGNS{
			{
				{-1, -1, -1},
				{1, -1, -1},
				{1, -1, 1},
				{-1, -1, 1},
				{-1, 1, -1},
				{1, 1, -1},
				{1, 1, 1},
				{-1, 1, 1},
			},
		};

		/// some unit vector at a right angle to this one.
		[[nodiscard]] inline Vec3 perpendicular(const Vec3& direction) {
			const Vec3 reference = std::abs(direction.x) < 0.9F ? Vec3(1.0F, 0.0F, 0.0F) : Vec3(0.0F, 1.0F, 0.0F);
			return core::detail::glam_normalize_or(core::detail::glam_cross(direction, reference),
												   Vec3(0.0F, 1.0F, 0.0F));
		}

		/// how far round a circle the step-th segment ends.
		[[nodiscard]] inline float turn(std::size_t step) {
			return std::numbers::pi_v<float> * 2.0F * static_cast<float>(step) / static_cast<float>(CIRCLE_SEGMENTS);
		}

		/// the longest prefix holding at most `characters` unicode scalar values.
		///
		/// input reaching the abi is expected to be valid utf-8. malformed bytes are
		/// treated as single characters so the cut still terminates rather than
		/// validating or replacing text here.
		[[nodiscard]] inline std::string_view character_prefix(std::string_view text, std::size_t characters) {
			std::size_t at = 0;
			std::size_t count = 0;

			while (at < text.size() && count < characters) {
				const auto lead = static_cast<unsigned char>(text[at]);
				std::size_t width = 1;
				if ((lead & 0x80U) == 0U) {
					width = 1;
				} else if ((lead & 0xE0U) == 0xC0U) {
					width = 2;
				} else if ((lead & 0xF0U) == 0xE0U) {
					width = 3;
				} else if ((lead & 0xF8U) == 0xF0U) {
					width = 4;
				}

				if (width > 1) {
					if (at + width > text.size()) {
						width = 1;
					} else {
						for (std::size_t continuation = 1; continuation < width; ++continuation) {
							const auto byte = static_cast<unsigned char>(text[at + continuation]);
							if ((byte & 0xC0U) != 0x80U) {
								width = 1;
								break;
							}
						}
					}
				}

				at += width;
				++count;
			}

			return text.substr(0, at);
		}
	} // namespace detail

	class Pen;

	/// everything waiting to be drawn over the world.
	class Debug {
	public:
		Debug() = default;
		COLBY_CORE_API void begin_step(float time);
		void clear();

		/// a pen that draws for this step only, behind whatever is in front.
		[[nodiscard]] Pen pen();

		/// a pen whose marks stay for a while.
		[[nodiscard]] Pen lasting(float seconds);

		/// a pen whose marks draw through whatever is in front of them.
		[[nodiscard]] Pen on_top();

		[[nodiscard]] std::span<const Line> lines() const {
			return lines_;
		}
		[[nodiscard]] std::span<const Label> labels() const {
			return labels_;
		}
		[[nodiscard]] std::uint32_t dropped() const {
			return dropped_;
		}
		[[nodiscard]] bool is_empty() const {
			return lines_.empty() && labels_.empty();
		}
		[[nodiscard]] float now() const {
			return now_;
		}

		// the primitive entries. the shapes below are expanded in Pen, exactly as
		// rust writes them; these explicit-expiry spellings remain so the pen has
		// one narrow place to write through.
		COLBY_CORE_API void line(const Vec3& from, const Vec3& to, const Vec3& color, float expires, bool on_top);
		COLBY_CORE_API void point(const Vec3& at, float size, const Vec3& color, float expires, bool on_top);
		COLBY_CORE_API void arrow(const Vec3& from, const Vec3& to, const Vec3& color, float expires, bool on_top);
		COLBY_CORE_API void cuboid(const Vec3& center, const Vec3& extents, const Quat& rotation, const Vec3& color,
								   float expires, bool on_top);
		COLBY_CORE_API void ball(const Vec3& center, float radius, const Vec3& color, float expires, bool on_top);
		COLBY_CORE_API void label(const Vec3& at, std::string_view text, const Vec3& color, float expires);

		// convenience this-step spellings used by tools that do not need a pen object.
		void line(const Vec3& from, const Vec3& to, const Vec3& color);
		void bounds(const Vec3& min, const Vec3& max, const Vec3& color);
		void point(const Vec3& at, float size, const Vec3& color);
		void arrow(const Vec3& from, const Vec3& to, const Vec3& color);
		void cuboid(const Vec3& center, const Vec3& extents, const Quat& rotation, const Vec3& color);
		void ball(const Vec3& center, float radius, const Vec3& color);
		void circle(const Vec3& center, const Vec3& axis, float radius, const Vec3& color);
		void axes(const Vec3& at, const Quat& rotation, float size);
		void label(const Vec3& at, std::string_view text, const Vec3& color);

	private:
		std::vector<Line> lines_;
		std::vector<Label> labels_;
		float now_ = 0.0F;
		std::uint32_t dropped_ = 0;
	};

	/// a Debug with a lifetime and a depth rule already chosen.
	class Pen {
	public:
		/// makes these marks last.
		[[nodiscard]] Pen lasting(float seconds) const {
			return Pen(*debug_, debug_->now() + core::detail::rust_max(seconds, 0.0F), on_top_);
		}

		/// makes these marks draw through whatever is in front of them.
		[[nodiscard]] Pen on_top() const {
			return Pen(*debug_, expires_, true);
		}

		/// draws a segment.
		void line(const Vec3& from, const Vec3& to, const Vec3& color) {
			debug_->line(from, to, color, expires_, on_top_);
		}

		/// draws the twelve edges of an axis-aligned box.
		void bounds(const Vec3& min, const Vec3& max, const Vec3& color) {
			cuboid((min + max) * 0.5F, (max - min) * 0.5F, Quat(1.0F, 0.0F, 0.0F, 0.0F), color);
		}

		/// draws the twelve edges of a box that may be turned.
		void cuboid(const Vec3& center, const Vec3& extents, const Quat& rotation, const Vec3& color) {
			std::array<Vec3, 8> corners{};
			for (std::size_t index = 0; index < corners.size(); ++index) {
				const Vec3 sign(detail::BOX_SIGNS[index][0], detail::BOX_SIGNS[index][1], detail::BOX_SIGNS[index][2]);
				corners[index] = center + core::detail::glam_quat_mul_vec3(rotation, extents * sign);
			}
			for (const auto& edge : detail::BOX_EDGES) {
				line(corners[edge[0]], corners[edge[1]], color);
			}
		}

		/// draws a ball as three circles, one about each axis.
		void ball(const Vec3& center, float radius, const Vec3& color) {
			circle(center, Vec3(1.0F, 0.0F, 0.0F), radius, color);
			circle(center, Vec3(0.0F, 1.0F, 0.0F), radius, color);
			circle(center, Vec3(0.0F, 0.0F, 1.0F), radius, color);
		}

		/// draws a circle lying in the plane an axis is normal to.
		void circle(const Vec3& center, const Vec3& axis, float radius, const Vec3& color) {
			if (radius <= 0.0F) {
				return;
			}

			const Vec3 normal = core::detail::glam_normalize_or(axis, Vec3(0.0F, 1.0F, 0.0F));
			const Vec3 across = detail::perpendicular(normal);
			const Vec3 right = across * radius;
			const Vec3 up = core::detail::glam_cross(normal, across) * radius;

			Vec3 previous = center + right;
			for (std::size_t step = 1; step <= detail::CIRCLE_SEGMENTS; ++step) {
				const float angle = detail::turn(step);
				const Vec3 point = center + right * std::cos(angle) + up * std::sin(angle);
				line(previous, point, color);
				previous = point;
			}
		}

		/// draws a small cross, one stroke along each axis.
		void point(const Vec3& at, float size, const Vec3& color) {
			const float arm = core::detail::rust_max(size, 0.0F);
			line(at - Vec3(1.0F, 0.0F, 0.0F) * arm, at + Vec3(1.0F, 0.0F, 0.0F) * arm, color);
			line(at - Vec3(0.0F, 1.0F, 0.0F) * arm, at + Vec3(0.0F, 1.0F, 0.0F) * arm, color);
			line(at - Vec3(0.0F, 0.0F, 1.0F) * arm, at + Vec3(0.0F, 0.0F, 1.0F) * arm, color);
		}

		/// draws a shaft with a head on the far end.
		void arrow(const Vec3& from, const Vec3& to, const Vec3& color) {
			line(from, to, color);

			const Vec3 along = to - from;
			const float length = core::detail::glam_length(along);
			if (length <= std::numeric_limits<float>::epsilon()) {
				return;
			}

			const Vec3 direction = along / length;
			const Vec3 back = direction * (length * detail::BARB);
			const Vec3 side = detail::perpendicular(direction) * (length * detail::BARB * detail::BARB_SPREAD);
			const Vec3 other = core::detail::glam_cross(direction, side);
			line(to, to - back + side, color);
			line(to, to - back - side, color);
			line(to, to - back + other, color);
			line(to, to - back - other, color);
		}

		/// draws three axes in the usual colors: x red, y green, z blue.
		void axes(const Vec3& at, const Quat& rotation, float size) {
			const float arm = core::detail::rust_max(size, 0.0F);
			line(at, at + core::detail::glam_quat_mul_vec3(rotation, Vec3(1.0F, 0.0F, 0.0F) * arm), RED);
			line(at, at + core::detail::glam_quat_mul_vec3(rotation, Vec3(0.0F, 1.0F, 0.0F) * arm), GREEN);
			line(at, at + core::detail::glam_quat_mul_vec3(rotation, Vec3(0.0F, 0.0F, 1.0F) * arm), BLUE);
		}

		/// draws words anchored at a point in the world.
		void label(const Vec3& at, std::string_view text, const Vec3& color) {
			debug_->label(at, text, color, expires_);
		}

	private:
		friend class Debug;

		Pen(Debug& debug, float expires, bool on_top): debug_(&debug), expires_(expires), on_top_(on_top) { }

		Debug* debug_;
		float expires_;
		bool on_top_;
	};

	inline Pen Debug::pen() {
		return Pen(*this, now_, false);
	}

	inline Pen Debug::lasting(float seconds) {
		return pen().lasting(seconds);
	}

	inline Pen Debug::on_top() {
		return pen().on_top();
	}

	inline void Debug::line(const Vec3& from, const Vec3& to, const Vec3& color) {
		pen().line(from, to, color);
	}

	inline void Debug::bounds(const Vec3& min, const Vec3& max, const Vec3& color) {
		pen().bounds(min, max, color);
	}

	inline void Debug::point(const Vec3& at, float size, const Vec3& color) {
		pen().point(at, size, color);
	}

	inline void Debug::arrow(const Vec3& from, const Vec3& to, const Vec3& color) {
		pen().arrow(from, to, color);
	}

	inline void Debug::cuboid(const Vec3& center, const Vec3& extents, const Quat& rotation, const Vec3& color) {
		pen().cuboid(center, extents, rotation, color);
	}

	inline void Debug::ball(const Vec3& center, float radius, const Vec3& color) {
		pen().ball(center, radius, color);
	}

	inline void Debug::circle(const Vec3& center, const Vec3& axis, float radius, const Vec3& color) {
		pen().circle(center, axis, radius, color);
	}

	inline void Debug::axes(const Vec3& at, const Quat& rotation, float size) {
		pen().axes(at, rotation, size);
	}

	inline void Debug::label(const Vec3& at, std::string_view text, const Vec3& color) {
		pen().label(at, text, color);
	}

} // namespace colby::core::abi::debug
