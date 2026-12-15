#include "atlas.hpp"

#include "core/unwrap.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <format>
#include <limits>
#include <numeric>

namespace colby::bake {

	namespace {
		constexpr std::uint32_t MARGIN = core::unwrap::GUTTER / 2;
		constexpr double SLACK = 1.0 / 16.0;
		constexpr std::uint64_t WIDTHS = 16;

		[[nodiscard]] std::uint64_t integer_sqrt(std::uint64_t value) {
			auto root = static_cast<std::uint64_t>(std::sqrt(static_cast<long double>(value)));
			while ((root + 1) <= value / (root + 1) && (root + 1) * (root + 1) <= value) {
				++root;
			}
			while (root != 0 && root > value / root) {
				--root;
			}
			return root;
		}

		[[nodiscard]] std::uint32_t clamped(std::uint64_t value) {
			return value > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(value);
		}

		[[nodiscard]] std::uint32_t whole_up(double size) {
			const double held = std::isnan(size) ? 0.0 : std::clamp(size, 0.0, static_cast<double>(MAX_SIDE));
			return static_cast<std::uint32_t>(std::ceil(held));
		}

		[[nodiscard]] std::array<double, 3> minus(const core::Vec3& from, const core::Vec3& less) {
			return {
				static_cast<double>(from.x) - less.x,
				static_cast<double>(from.y) - less.y,
				static_cast<double>(from.z) - less.z,
			};
		}

		[[nodiscard]] std::array<double, 3> cross(const std::array<double, 3>& one,
												  const std::array<double, 3>& other) {
			const auto term = [&](std::size_t first, std::size_t second) {
				return (one[first] * other[second]) - (one[second] * other[first]);
			};
			return {term(1, 2), term(2, 0), term(0, 1)};
		}

		[[nodiscard]] double length(const std::array<double, 3>& vector) {
			const double x = vector[0] * vector[0];
			const double y = vector[1] * vector[1];
			const double z = vector[2] * vector[2];
			return std::sqrt(x + y + z);
		}

		[[nodiscard]] std::uint32_t side(std::uint32_t sheet, double scale) {
			const double grown = static_cast<double>(sheet) * scale;
			return std::max(whole_up(grown - SLACK), sheet);
		}

		[[nodiscard]] double scale_of(const AtlasScene& scene, const AtlasPiece& piece, float texels) {
			double world = 0.0;
			double laid = 0.0;
			const std::array sheet{static_cast<double>(piece.sheet[0]), static_cast<double>(piece.sheet[1])};
			const std::size_t first = std::min<std::size_t>(piece.first, scene.triangles.size());
			const std::size_t count = std::min<std::size_t>(piece.count, scene.triangles.size() - first);
			for (std::size_t at = first; at < first + count; ++at) {
				const auto& triangle = scene.triangles[at];
				std::array<const AtlasCorner*, 3> corners{};
				bool whole = true;
				for (std::size_t corner = 0; corner < 3; ++corner) {
					if (triangle[corner] >= scene.corners.size()) {
						whole = false;
						break;
					}
					corners[corner] = &scene.corners[triangle[corner]];
				}
				if (!whole) {
					continue;
				}
				const auto& one = *corners[0];
				const auto& two = *corners[1];
				const auto& three = *corners[2];
				world += length(cross(minus(one.position, two.position), minus(one.position, three.position)));
				const std::array along{
					(static_cast<double>(two.uv2.x) - one.uv2.x) * sheet[0],
					(static_cast<double>(two.uv2.y) - one.uv2.y) * sheet[1],
				};
				const std::array across{
					(static_cast<double>(three.uv2.x) - one.uv2.x) * sheet[0],
					(static_cast<double>(three.uv2.y) - one.uv2.y) * sheet[1],
				};
				laid += std::abs((along[0] * across[1]) - (along[1] * across[0]));
			}
			const double scale = static_cast<double>(texels) * std::sqrt(world / laid);
			return std::isnan(scale) ? 1.0 : std::clamp(scale, 1.0, static_cast<double>(MAX_SIDE));
		}

		[[nodiscard]] std::pair<std::size_t, std::uint64_t> lowest(const std::vector<std::uint64_t>& sky,
																   std::size_t wide) {
			std::deque<std::size_t> window;
			std::optional<std::pair<std::size_t, std::uint64_t>> best;
			for (std::size_t at = 0; at < sky.size(); ++at) {
				const std::uint64_t height = sky[at];
				while (!window.empty() && sky[window.back()] <= height) {
					window.pop_back();
				}
				window.push_back(at);
				if (!window.empty() && window.front() + wide <= at) {
					window.pop_front();
				}
				if (at + 1 < wide) {
					continue;
				}
				const std::uint64_t under = window.empty() ? 0 : sky[window.front()];
				if (!best || under < best->second) {
					best = std::pair(at + 1 - wide, under);
				}
			}
			return best.value_or(std::pair<std::size_t, std::uint64_t>(0, 0));
		}

		[[nodiscard]] std::pair<std::vector<std::array<std::uint32_t, 2>>, std::uint64_t>
		skyline(const std::vector<std::array<std::uint32_t, 2>>& cells, const std::vector<std::size_t>& order,
				std::uint64_t width) {
			const std::size_t columns = width > std::numeric_limits<std::size_t>::max() ?
											std::numeric_limits<std::size_t>::max() :
											static_cast<std::size_t>(width);
			std::vector<std::uint64_t> sky(columns, 0);
			std::vector<std::array<std::uint32_t, 2>> corners(cells.size());
			for (const std::size_t at : order) {
				const auto [wide_in, high] = cells[at];
				const std::size_t wide = std::clamp<std::size_t>(wide_in, 1, columns);
				const auto [left, floor] = lowest(sky, wide);
				const std::uint64_t top = floor + high;
				for (std::size_t column = left; column < left + wide && column < sky.size(); ++column) {
					sky[column] = top;
				}
				corners[at] = {clamped(left), clamped(floor)};
			}
			return {corners, sky.empty() ? 0 : *std::ranges::max_element(sky)};
		}
	} // namespace

	std::pair<std::vector<std::array<std::uint32_t, 2>>, std::array<std::uint32_t, 2>>
	packed(const std::vector<std::array<std::uint32_t, 2>>& cells) {
		std::vector<std::size_t> order(cells.size());
		std::ranges::iota(order, 0);
		std::ranges::stable_sort(order, [&](std::size_t one, std::size_t two) {
			if (cells[one][1] != cells[two][1]) {
				return cells[one][1] > cells[two][1];
			}
			if (cells[one][0] != cells[two][0]) {
				return cells[one][0] > cells[two][0];
			}
			return one < two;
		});
		std::uint64_t area = 0;
		std::uint64_t widest = 1;
		for (const auto& cell : cells) {
			area += static_cast<std::uint64_t>(cell[0]) * cell[1];
			widest = std::max<std::uint64_t>(widest, cell[0]);
		}
		const std::uint64_t square = integer_sqrt(area);
		const std::uint64_t narrowest = std::max(widest, square * 7 / 10);
		const std::uint64_t broadest = std::max(narrowest, ((square * 16) + 9) / 10);
		std::vector<std::uint64_t> tried;
		if (broadest - narrowest < WIDTHS) {
			for (std::uint64_t width = narrowest; width <= broadest; ++width) {
				tried.push_back(width);
			}
		} else {
			for (std::uint64_t step = 0; step < WIDTHS; ++step) {
				tried.push_back(narrowest + (((broadest - narrowest) * step) / (WIDTHS - 1)));
			}
		}
		struct Sheet {
			std::uint64_t area = 0;
			std::uint64_t longest = 0;
			std::uint64_t width = 0;
			std::vector<std::array<std::uint32_t, 2>> corners;
			std::array<std::uint32_t, 2> size{0, 0};
		};
		std::optional<Sheet> best;
		for (const std::uint64_t width : tried) {
			auto [corners, height] = skyline(cells, order, width);
			const std::uint64_t sheet_area = width * height;
			const std::uint64_t longest = std::max(width, height);
			if (!best || sheet_area < best->area ||
				(sheet_area == best->area &&
				 (longest < best->longest || (longest == best->longest && width < best->width)))) {
				best = Sheet{
					.area = sheet_area,
					.longest = longest,
					.width = width,
					.corners = std::move(corners),
					.size = {clamped(width), clamped(height)},
				};
			}
		}
		if (!best) {
			return {{}, {0, 0}};
		}
		return {std::move(best->corners), best->size};
	}

	core::Result<Atlas> Atlas::of(const AtlasScene& scene, float texels) {
		Atlas out;
		out.places.resize(scene.pieces.size());
		std::vector<std::pair<std::size_t, std::array<std::uint32_t, 2>>> sized;
		for (std::size_t index = 0; index < scene.pieces.size(); ++index) {
			const AtlasPiece& piece = scene.pieces[index];
			if (piece.unlit) {
				out.placeless.emplace_back(static_cast<std::uint32_t>(index), Placeless::Unlit);
				continue;
			}
			if (piece.sheet[0] == 0 || piece.sheet[1] == 0) {
				out.placeless.emplace_back(static_cast<std::uint32_t>(index), Placeless::NoSheet);
				continue;
			}
			const double scale = scale_of(scene, piece, texels);
			const std::array size{side(piece.sheet[0], scale), side(piece.sheet[1], scale)};
			if (size[0] > MAX_SIDE - core::unwrap::GUTTER || size[1] > MAX_SIDE - core::unwrap::GUTTER) {
				out.placeless.emplace_back(static_cast<std::uint32_t>(index), Placeless::Oversized);
				continue;
			}
			sized.emplace_back(index, size);
		}
		std::vector<std::array<std::uint32_t, 2>> cells;
		for (const auto& [piece_index, size] : sized) {
			static_cast<void>(piece_index);
			cells.push_back({size[0] + core::unwrap::GUTTER, size[1] + core::unwrap::GUTTER});
		}
		const auto [corners, sheet] = packed(cells);
		if (sheet[0] > MAX_SIDE || sheet[1] > MAX_SIDE) {
			std::uint64_t asked = 0;
			for (const auto& cell : cells) {
				asked += static_cast<std::uint64_t>(cell[0]) * cell[1];
			}
			return std::unexpected(
				core::Error::asset(std::format("the light of {} still things at {} texels a unit takes {}x{} texels "
											   "({} in their places), past the {} a side a lightmap can be",
											   cells.size(), texels, sheet[0], sheet[1], asked, MAX_SIDE)));
		}
		for (std::size_t index = 0; index < sized.size(); ++index) {
			const auto [piece_index, size] = sized[index];
			const auto corner = corners[index];
			out.places[piece_index] =
				Rect{.left = corner[0] + MARGIN, .top = corner[1] + MARGIN, .width = size[0], .height = size[1]};
		}
		out.width = sheet[0];
		out.height = sheet[1];
		return out;
	}

	std::optional<Rect> Atlas::place(std::uint32_t piece) const {
		return piece < places.size() ? places[piece] : std::nullopt;
	}

} // namespace colby::bake
