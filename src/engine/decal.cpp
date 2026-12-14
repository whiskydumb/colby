#include "engine/decal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace colby::engine::decal {
	namespace {
		using core::Vec3;
		using core::Vec4;
		using core::abi::TextureData;
		using core::abi::TextureId;

		[[nodiscard]] float whole(std::uint32_t texels) {
			return static_cast<float>(texels <= UINT16_MAX ? texels : UINT16_MAX);
		}

		[[nodiscard]] std::optional<std::pair<std::uint32_t, std::uint32_t>>
		settle(std::vector<std::uint32_t>& skyline, std::uint32_t width, std::uint32_t height) {
			const std::size_t span = width;
			if (span == 0 || span > skyline.size()) {
				return std::nullopt;
			}
			std::size_t best = 0;
			std::uint32_t lowest = UINT32_MAX;
			for (std::size_t start = 0; start + span <= skyline.size(); ++start) {
				std::uint32_t under = 0;
				for (std::size_t column = start; column < start + span; ++column) {
					under = std::max(under, skyline[column]);
				}
				if (under < lowest) {
					best = start;
					lowest = under;
				}
			}
			for (std::size_t column = best; column < best + span; ++column) {
				skyline[column] = lowest + height;
			}
			return std::pair{static_cast<std::uint32_t>(best), lowest};
		}

		[[nodiscard]] std::optional<Packed>
		packed_across(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes,
					  const std::vector<std::pair<std::uint32_t, std::uint32_t>>& cells,
					  const std::vector<std::size_t>& order, std::uint32_t across) {
			std::vector<std::uint32_t> skyline(across, 0);
			std::vector<std::array<std::uint32_t, 4>> spots(cells.size());
			std::uint32_t tallest = 0;
			for (const std::size_t at : order) {
				const auto [width, height] = cells[at];
				const auto settled = settle(skyline, width, height);
				if (!settled) {
					return std::nullopt;
				}
				const auto [x, y] = *settled;
				const auto [texels_across, texels_down] = sizes[at];
				spots[at] = {(x * CELL) + (CELL / 2U), (y * CELL) + (CELL / 2U), texels_across, texels_down};
				tallest = std::max(tallest, y + height);
			}
			const std::uint32_t texels_down = tallest > UINT32_MAX / CELL ? UINT32_MAX : tallest * CELL;
			std::uint32_t down = texels_down;
			if ((down & (down - 1U)) != 0U) {
				if (down >= 0x80000000U) {
					return std::nullopt;
				}
				down = std::bit_ceil(down);
			}
			down = std::max(down, CELL);
			if (tallest > across * 2U || down > MAX_SIDE) {
				return std::nullopt;
			}
			return Packed{.size = {across * CELL, down}, .spots = std::move(spots)};
		}
	} // namespace

	const Paint Paint::NOTHING{
		.rows = {{{0.0F, 0.0F, 0.0F, 2.0F}, {0.0F, 0.0F, 0.0F, 2.0F}, {0.0F, 0.0F, 0.0F, 2.0F}}},
		.color = {0.0F, 0.0F, 0.0F, 0.0F},
		.normal = {0.0F, 0.0F, 0.0F, 0.0F},
		.tint = {0.0F, 0.0F, 0.0F, 0.0F},
		.surface = {0.0F, 0.0F, 0.0F, 0.0F},
	};

	std::array<std::optional<TextureId>, 2> Chosen::pictures() const {
		return thrown(material);
	}

	std::optional<Paint> Paint::of(const Chosen& chosen, const std::array<float, 4>& color,
								   const std::array<float, 4>& normal) {
		const core::Mat4 inverse = core::detail::glam_mat4_inverse(chosen.at.matrix());
		Paint out;
		for (std::size_t row = 0; row < 3; ++row) {
			const Vec4 held(inverse[0][static_cast<int>(row)], inverse[1][static_cast<int>(row)],
							inverse[2][static_cast<int>(row)], inverse[3][static_cast<int>(row)]);
			out.rows[row] = {held.x, held.y, held.z, held.w};
		}
		bool finite = true;
		for (const auto& row : out.rows) {
			for (const float value : row) {
				finite = finite && std::isfinite(value);
			}
		}
		if (!finite) {
			return std::nullopt;
		}
		out.color = color;
		out.normal = normal;
		const Vec3 tint = chosen.material.base_color * chosen.tint;
		out.tint = {tint.x, tint.y, tint.z, chosen.material.opacity};
		out.surface = {chosen.material.metallic, chosen.material.roughness, chosen.decal.fading(), 0.0F};
		return out;
	}

	std::uint32_t room(float asked) {
		if (std::isnan(asked)) {
			return MAX_DECALS;
		}
		return static_cast<std::uint32_t>(core::detail::rust_clamp(asked, 0.0F, static_cast<float>(MAX_DECALS)));
	}

	std::optional<float> reach(const core::abi::Transform& at) {
		const Vec3 size = core::detail::glam_abs(at.scale);
		if (core::detail::glam_min_element(size) <= FLAT) {
			return std::nullopt;
		}
		return core::detail::glam_length(size) * 0.5F;
	}

	std::optional<Key> key(const core::abi::Textures& textures, TextureId picture) {
		const auto* entry = textures.get(picture);
		if (entry == nullptr) {
			return std::nullopt;
		}
		return Key{picture.index(), entry->revision()};
	}

	std::array<std::optional<TextureId>, 2> thrown(const core::abi::Material& material) {
		std::array<std::optional<TextureId>, 2> out;
		if (material.albedo != TextureId::NONE) {
			out[0] = material.albedo;
		}
		if (material.normal != TextureId::FLAT_NORMAL && material.normal != TextureId::NONE) {
			out[1] = material.normal;
		}
		return out;
	}

	std::pair<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> shrunk(const TextureData& data,
																			 std::uint32_t cap) {
		const std::uint32_t last = data.levels.empty() ? 0U : static_cast<std::uint32_t>(data.levels.size() - 1U);
		std::uint32_t first = 0;
		while (first < last && (std::max(data.width, data.height) >> first) > cap) {
			++first;
		}
		return {first, data.level_size(first)};
	}

	std::optional<Packed> pack(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes) {
		std::vector<std::pair<std::uint32_t, std::uint32_t>> cells;
		cells.reserve(sizes.size());
		for (const auto& [width, height] : sizes) {
			cells.emplace_back(units(width), units(height));
		}
		std::vector<std::size_t> order(cells.size());
		for (std::size_t index = 0; index < order.size(); ++index) {
			order[index] = index;
		}
		std::ranges::stable_sort(order, [&cells](std::size_t one, std::size_t two) { return cells[one] > cells[two]; });
		std::uint32_t widest = 1;
		for (const auto [width, height] : cells) {
			static_cast<void>(height);
			widest = std::max(widest, width);
		}
		if (widest >= 0x80000000U) {
			return std::nullopt;
		}
		std::uint32_t across = std::bit_width(widest);
		across = (widest & (widest - 1U)) == 0 ? widest : 1U << across;
		across = std::max(across, 8U);
		while (across <= MAX_SIDE / CELL) {
			if (auto packed = packed_across(sizes, cells, order, across)) {
				return packed;
			}
			if (across > UINT32_MAX / 2U) {
				break;
			}
			across *= 2U;
		}
		return std::nullopt;
	}

	std::array<float, 4> inset(const std::array<std::uint32_t, 4>& spot,
							   const std::pair<std::uint32_t, std::uint32_t>& size) {
		const float across = whole(size.first);
		const float down = whole(size.second);
		return {
			(whole(spot[0]) + 0.5F) / across,
			(whole(spot[1]) + 0.5F) / down,
			std::max(whole(spot[2]) - 1.0F, 0.0F) / across,
			std::max(whole(spot[3]) - 1.0F, 0.0F) / down,
		};
	}

	std::optional<AtlasImage> laid_out(const core::abi::Textures& textures, const std::vector<Key>& wanted) {
		std::vector<const TextureData*> pictures;
		pictures.reserve(wanted.size());
		for (const auto& [slot, revision] : wanted) {
			static_cast<void>(revision);
			const auto* entry = textures.get(TextureId(slot));
			pictures.emplace_back(entry == nullptr ? nullptr : &entry->value());
		}

		std::uint32_t cap = MAX_PICTURE;
		std::vector<std::uint32_t> firsts;
		std::optional<Packed> packed;
		while (true) {
			firsts.clear();
			std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes;
			for (const TextureData* picture : pictures) {
				if (picture == nullptr) {
					firsts.push_back(0);
					sizes.emplace_back(1, 1);
				} else {
					const auto [first, size] = shrunk(*picture, cap);
					firsts.push_back(first);
					sizes.push_back(size);
				}
			}
			packed = pack(sizes);
			if (packed) {
				break;
			}
			if (cap <= MIN_PICTURE) {
				return std::nullopt;
			}
			cap /= 2U;
		}

		AtlasImage out;
		out.size = packed->size;
		out.keys = wanted;
		out.spots = packed->spots;
		out.firsts = firsts;
		out.levels.resize(LEVELS);
		for (std::uint32_t level = 0; level < LEVELS; ++level) {
			const std::uint32_t width = std::max(1U, out.size.first >> level);
			const std::uint32_t height = std::max(1U, out.size.second >> level);
			out.levels[level].assign(static_cast<std::size_t>(width) * height * 4U, 0);
		}

		for (std::size_t at = 0; at < pictures.size(); ++at) {
			const TextureData* data = pictures[at];
			if (data == nullptr) {
				continue;
			}
			const auto spot = out.spots[at];
			const std::uint32_t last = data->levels.empty() ? 0U : static_cast<std::uint32_t>(data->levels.size() - 1U);
			const std::size_t texel = core::abi::texel_bytes(data->texel);
			for (std::uint32_t level = 0; level < LEVELS; ++level) {
				const std::uint32_t source = std::min(out.firsts[at] + level, last);
				const auto [width, height] = data->level_size(source);
				const std::pair room{std::max(1U, spot[2] >> level), std::max(1U, spot[3] >> level)};
				if (source >= data->levels.size() || data->levels[source].size() != data->level_bytes(source) ||
					width > room.first || height > room.second) {
					continue;
				}
				const std::uint32_t atlas_width = std::max(1U, out.size.first >> level);
				const std::uint32_t x = spot[0] >> level;
				const std::uint32_t y = spot[1] >> level;
				for (std::uint32_t row = 0; row < height; ++row) {
					const std::size_t source_at = static_cast<std::size_t>(row) * width * texel;
					const std::size_t target_at = ((static_cast<std::size_t>(y + row) * atlas_width) + x) * 4U;
					const std::size_t bytes = static_cast<std::size_t>(width) * std::min<std::size_t>(texel, 4U);
					if (texel >= 4U && target_at + bytes <= out.levels[level].size() &&
						source_at + bytes <= data->levels[source].size()) {
						std::memcpy(out.levels[level].data() + target_at, data->levels[source].data() + source_at,
									bytes);
					}
				}
			}
		}
		return out;
	}

} // namespace colby::engine::decal
