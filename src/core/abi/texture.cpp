#include "core/abi/texture.hpp"

#include <utility>

namespace colby::core::abi {

	TextureData TextureData::white() {
		return TextureData{};
	}

	TextureData TextureData::white_cube() {
		TextureData held;
		held.faces = CUBE_FACES;
		held.texel = Texel::Rgba16Float;
		held.levels.clear();
		held.levels.emplace_back();
		held.levels.front().reserve(static_cast<std::size_t>(CUBE_FACES) * 8U);

		for (std::uint32_t face = 0; face < CUBE_FACES; ++face) {
			for (std::size_t channel = 0; channel < 4; ++channel) {
				held.levels.front().push_back(0x00U);
				held.levels.front().push_back(0x3CU);
			}
		}
		return held;
	}

	TextureData TextureData::flat_normal() {
		TextureData held;
		held.texel = Texel::Rgba8Unorm;
		held.levels = {{0x80U, 0x80U, 0xFFU, 0xFFU}};
		return held;
	}

	std::size_t TextureData::bytes() const {
		std::size_t held = 0;
		for (const std::vector<std::uint8_t>& level : levels) {
			held += level.size();
		}
		return held;
	}

	bool TextureData::is_consistent() const {
		if (width == 0 || height == 0 || levels.empty()) {
			return false;
		}

		// one face or six, and a cube's faces are square.
		if (faces != 1 && (faces != CUBE_FACES || width != height)) {
			return false;
		}
		if (levels.size() > UINT32_MAX) {
			return false;
		}

		const auto count = static_cast<std::uint32_t>(levels.size());
		if (count > full_chain(width, height)) {
			return false;
		}

		for (std::uint32_t level = 0; level < count; ++level) {
			if (levels.at(level).size() != level_bytes(level)) {
				return false;
			}
		}
		return true;
	}

	Textures::Textures(): entries_(TextureData::white()) {
		insert(WHITE_NAME, TextureData::white());
		insert(FLAT_NORMAL_NAME, TextureData::flat_normal());
	}

	TextureId Textures::find(std::string_view name) const {
		return TextureId(entries_.find(name));
	}

	TextureId Textures::insert(std::string_view name, TextureData data) {
		return TextureId(entries_.insert(name, std::move(data)));
	}

	const Texture* Textures::get(TextureId id) const {
		return entries_.entry(id.index());
	}

	TextureId Textures::find_by_id(Id id) const {
		return TextureId(entries_.find_by_id(id));
	}

	TextureId Textures::adopt(std::string_view name, Id id) {
		return TextureId(entries_.adopt(name, id));
	}

} // namespace colby::core::abi
