#pragma once

// textures: the texel layout, the pixels, and the host's registry of them.
//
// pixels arrive already in the layout the gpu takes. nothing here decodes
// anything; that happens in the asset compiler, offline.

#include "core/abi/handles.hpp"
#include "core/abi/registry.hpp"
#include "core/api.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace colby::core::abi {

	/// the name the always-present white texture is registered under.
	inline constexpr std::string_view WHITE_NAME{"white"};

	/// the name the always-present flat normal map is registered under.
	inline constexpr std::string_view FLAT_NORMAL_NAME{"flat_normal"};

	/// how many faces a cube has.
	inline constexpr std::uint32_t CUBE_FACES = 6;

	/// how a texel is laid out.
	enum class Texel : std::uint32_t {
		/// eight bits per channel, four channels, values in sRGB.
		Rgba8Srgb = 0,

		/// the same bytes, sampled as they are.
		Rgba8Unorm = 1,

		/// sixteen bits per channel, four channels, half-precision floats, linear.
		Rgba16Float = 2,
	};

	/// how many bytes one texel takes.
	[[nodiscard]] constexpr std::size_t texel_bytes(Texel texel) {
		return texel == Texel::Rgba16Float ? 8U : 4U;
	}

	/// whether sampling this layout runs the values through a transfer function.
	[[nodiscard]] constexpr bool texel_is_color(Texel texel) {
		return texel == Texel::Rgba8Srgb;
	}

	/// the number the asset format stores.
	[[nodiscard]] constexpr std::uint32_t texel_code(Texel texel) {
		return static_cast<std::uint32_t>(texel);
	}

	/// the layout a stored number stands for, or nothing when this build does not know it.
	[[nodiscard]] constexpr std::optional<Texel> texel_from_code(std::uint32_t code) {
		switch (code) {
		case 0:
			return Texel::Rgba8Srgb;
		case 1:
			return Texel::Rgba8Unorm;
		case 2:
			return Texel::Rgba16Float;
		default:
			return std::nullopt;
		}
	}

	namespace detail {

		[[nodiscard]] constexpr std::size_t saturating_multiply(std::size_t one, std::size_t two) {
			if (one != 0 && two > std::numeric_limits<std::size_t>::max() / one) {
				return std::numeric_limits<std::size_t>::max();
			}
			return one * two;
		}

	} // namespace detail

	/// an image and its mip chain, as plain data.
	struct TextureData {
		/// width of the largest level, in texels.
		std::uint32_t width = 1;

		/// height of the largest level, in texels.
		std::uint32_t height = 1;

		/// how many faces each level holds: one for a picture, six for a cube.
		std::uint32_t faces = 1;

		/// how its texels are laid out.
		Texel texel = Texel::Rgba8Srgb;

		/// one entry per mip level, largest first, always at least one.
		std::vector<std::vector<std::uint8_t>> levels{{0xFFU, 0xFFU, 0xFFU, 0xFFU}};

		/// the one texel every material gets when it names no image.
		[[nodiscard]] COLBY_CORE_API static TextureData white();

		/// a cube of one white texel a face, which is what no environment means.
		[[nodiscard]] COLBY_CORE_API static TextureData white_cube();

		/// the one texel every material gets when it names no normal map.
		[[nodiscard]] COLBY_CORE_API static TextureData flat_normal();

		/// how many mip levels a full chain for this size would have.
		[[nodiscard]] static constexpr std::uint32_t full_chain(std::uint32_t width, std::uint32_t height) {
			std::uint32_t longest = width > height ? width : height;
			std::uint32_t levels = 1;
			while (longest > 1) {
				longest /= 2;
				levels += 1;
			}
			return levels;
		}

		/// the size of one mip level, never smaller than one texel either way.
		[[nodiscard]] constexpr std::pair<std::uint32_t, std::uint32_t> level_size(std::uint32_t level) const {
			const std::uint32_t shift = level > 31 ? 31 : level;
			const std::uint32_t level_width = width >> shift;
			const std::uint32_t level_height = height >> shift;
			return {level_width > 0 ? level_width : 1U, level_height > 0 ? level_height : 1U};
		}

		/// how many bytes one mip level should hold, every face of it together.
		[[nodiscard]] constexpr std::size_t level_bytes(std::uint32_t level) const {
			const auto [level_width, level_height] = level_size(level);
			std::size_t area = static_cast<std::size_t>(level_width);
			area = detail::saturating_multiply(area, static_cast<std::size_t>(level_height));
			area = detail::saturating_multiply(area, static_cast<std::size_t>(faces));
			return detail::saturating_multiply(area, texel_bytes(texel));
		}

		/// whether this is a cube rather than a picture.
		[[nodiscard]] constexpr bool is_cube() const {
			return faces == CUBE_FACES;
		}

		/// how many bytes the whole chain holds.
		[[nodiscard]] COLBY_CORE_API std::size_t bytes() const;

		/// whether every level is present and the size it should be.
		[[nodiscard]] COLBY_CORE_API bool is_consistent() const;

		[[nodiscard]] bool operator==(const TextureData&) const = default;
	};

	/// one entry of the texture registry.
	using Texture = Entry<TextureData>;

	/// every texture the renderer can sample, addressed by TextureId.
	class Textures {
	public:
		using const_iterator = Registry<TextureData>::const_iterator;

		/// a registry holding the null texture, the white one and the flat normal map.
		COLBY_CORE_API Textures();

		/// looks a texture up by name.
		[[nodiscard]] COLBY_CORE_API TextureId find(std::string_view name) const;

		/// registers pixels under a name, replacing whatever was there.
		COLBY_CORE_API TextureId insert(std::string_view name, TextureData data);

		/// one texture, by handle.
		[[nodiscard]] COLBY_CORE_API const Texture* get(TextureId id) const;

		/// which of these an identity belongs to, or nothing.
		[[nodiscard]] COLBY_CORE_API TextureId find_by_id(Id id) const;

		/// files a name against an identity, moving an entry that already has it.
		COLBY_CORE_API TextureId adopt(std::string_view name, Id id);

		/// how many textures there are, counting the null one.
		[[nodiscard]] std::size_t size() const {
			return entries_.size();
		}

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return entries_.is_empty();
		}

		/// every texture, in slot order.
		[[nodiscard]] const_iterator begin() const {
			return entries_.begin();
		}

		/// the end of the textures.
		[[nodiscard]] const_iterator end() const {
			return entries_.end();
		}

	private:
		Registry<TextureData> entries_;
	};

} // namespace colby::core::abi
