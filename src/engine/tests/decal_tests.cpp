#include "engine/decal.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <optional>
#include <stdexcept>

namespace colby::engine {
	namespace {
		using core::Vec3;
		using core::abi::Decal;
		using core::abi::Material;
		using core::abi::Texel;
		using core::abi::TextureData;
		using core::abi::Transform;

		template <class T>
		[[nodiscard]] const T& required(const std::optional<T>& value) {
			if (!value) {
				throw std::logic_error("required optional is empty");
			}
			return *value;
		}

		[[nodiscard]] bool close(float one, float two) {
			return std::abs(one - two) < 1.0e-6F;
		}

		[[nodiscard]] bool crowd(const std::array<std::uint32_t, 4>& one, const std::array<std::uint32_t, 4>& other) {
			const auto span = [](const std::array<std::uint32_t, 4>& spot, std::size_t axis) {
				constexpr std::uint32_t half = decal::CELL / 2U;
				return std::pair{spot[axis] - half, spot[axis] + spot[axis + 2U] + half};
			};
			const auto [left, right] = span(one, 0);
			const auto [top, bottom] = span(one, 1);
			const auto [other_left, other_right] = span(other, 0);
			const auto [other_top, other_bottom] = span(other, 1);
			return left < other_right && other_left < right && top < other_bottom && other_top < bottom;
		}

		[[nodiscard]] TextureData chain(std::uint32_t width, std::uint32_t height) {
			TextureData data;
			data.width = width;
			data.height = height;
			data.faces = 1;
			data.texel = Texel::Rgba8Srgb;
			data.levels.clear();
			for (std::uint32_t level = 0; level < TextureData::full_chain(width, height); ++level) {
				data.levels.emplace_back(data.level_bytes(level), 0);
			}
			return data;
		}

		TEST_CASE("decal units leave half a cell on both sides") {
			for (const std::uint32_t texels : {1U, 15U, 16U, 31U, 32U, 33U, 50U, 64U, 100U, 1024U}) {
				const std::uint32_t room = decal::units(texels) * decal::CELL;
				CHECK(room >= texels + decal::CELL);
				CHECK(room < texels + (2U * decal::CELL));
			}
		}

		TEST_CASE("decal packing is on the mip grid and uncrowded") {
			const std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes{
				{512, 512}, {256, 128}, {50, 70}, {1, 1}, {1024, 256}, {64, 64}, {33, 900},
			};
			const auto packed = decal::pack(sizes);
			REQUIRE(packed.has_value());
			CHECK((required(packed).size.first & (required(packed).size.first - 1U)) == 0U);
			CHECK((required(packed).size.second & (required(packed).size.second - 1U)) == 0U);
			CHECK(required(packed).size.second <= required(packed).size.first * 2U);
			for (std::size_t at = 0; at < required(packed).spots.size(); ++at) {
				const auto spot = required(packed).spots[at];
				CHECK(std::pair{spot[2], spot[3]} == sizes[at]);
				CHECK(spot[0] % (decal::CELL / 2U) == 0U);
				CHECK(spot[1] % (decal::CELL / 2U) == 0U);
				CHECK(spot[0] + spot[2] + (decal::CELL / 2U) <= required(packed).size.first);
				CHECK(spot[1] + spot[3] + (decal::CELL / 2U) <= required(packed).size.second);
				for (std::size_t other = at + 1; other < required(packed).spots.size(); ++other) {
					CHECK(!crowd(spot, required(packed).spots[other]));
				}
			}
		}

		TEST_CASE("decal packing counts the full clearance cell in texels") {
			const auto packed = decal::pack({{64, 32}, {32, 32}});
			REQUIRE(packed.has_value());
			CHECK(required(packed).size == std::pair{256U, 64U});
			REQUIRE(required(packed).spots.size() == 2U);
			CHECK(required(packed).spots[0] == std::array<std::uint32_t, 4>{16U, 16U, 64U, 32U});
			CHECK(required(packed).spots[1] == std::array<std::uint32_t, 4>{112U, 16U, 32U, 32U});
		}

		TEST_CASE("decal packing refuses what cannot fit and empty is the rust strip") {
			CHECK(!decal::pack({{9000, 16}}));
			CHECK(!decal::pack(std::vector<std::pair<std::uint32_t, std::uint32_t>>(8, {4096, 4096})));
			const auto empty = decal::pack({});
			REQUIRE(empty.has_value());
			CHECK(required(empty).size == std::pair{256U, decal::CELL});
		}

		TEST_CASE("decal shrinking picks the first level under the cap") {
			const TextureData wide = chain(2048, 512);
			CHECK(decal::shrunk(wide, 512) == std::pair{2U, std::pair{512U, 128U}});
			const TextureData small = chain(64, 64);
			CHECK(decal::shrunk(small, 512) == std::pair{0U, std::pair{64U, 64U}});
		}

		TEST_CASE("decal inset is half a texel inside the spot") {
			const auto rect = decal::inset({16, 48, 64, 32}, {256, 128});
			CHECK(close(rect[0], 16.5F / 256.0F));
			CHECK(close(rect[1], 48.5F / 128.0F));
			CHECK(close(rect[2], 63.0F / 256.0F));
			CHECK(close(rect[3], 31.0F / 128.0F));
			const auto one = decal::inset({16, 16, 1, 1}, {64, 64});
			CHECK(close(one[2], 0.0F));
			CHECK(close(one[3], 0.0F));
		}

		TEST_CASE("decal paint carries transform inverse material tint and fade") {
			decal::Chosen chosen;
			chosen.at = Transform::IDENTITY;
			chosen.material = Material::DEFAULT;
			chosen.material.base_color = Vec3(0.5F, 1.0F, 1.0F);
			chosen.material.metallic = 0.25F;
			chosen.material.roughness = 0.75F;
			chosen.material.opacity = 0.5F;
			chosen.tint = Vec3(1.0F, 0.5F, 1.0F);
			chosen.decal = Decal::BOX;
			chosen.decal.fade = 3.0F;
			const auto paint = decal::Paint::of(chosen, {0.1F, 0.2F, 0.3F, 0.4F}, decal::NO_PICTURE);
			REQUIRE(paint.has_value());
			CHECK(close(required(paint).tint[0], 0.5F));
			CHECK(close(required(paint).tint[1], 0.5F));
			CHECK(close(required(paint).tint[2], 1.0F));
			CHECK(close(required(paint).tint[3], 0.5F));
			CHECK(close(required(paint).surface[0], 0.25F));
			CHECK(close(required(paint).surface[1], 0.75F));
			CHECK(close(required(paint).surface[2], core::abi::MAX_FADE));
			CHECK(close(required(paint).color[0], 0.1F));
		}

		TEST_CASE("decal rows carry a point into its turned box") {
			Transform at = Transform::IDENTITY;
			at.position = Vec3(3.0F, 1.0F, -2.0F);
			const float angle = -1.57079632679489661923F * 0.5F;
			at.rotation = core::Quat(std::cos(angle), std::sin(angle), 0.0F, 0.0F);
			at.scale = Vec3(2.0F, 4.0F, 0.5F);
			decal::Chosen chosen;
			chosen.at = at;
			chosen.material = Material::DEFAULT;
			chosen.tint = Vec3(1.0F);
			chosen.decal = Decal::BOX;
			const auto paint = decal::Paint::of(chosen, decal::NO_PICTURE, decal::NO_PICTURE);
			REQUIRE(paint.has_value());
			const auto inside = [&paint](const Vec3& point) {
				Vec3 out;
				for (std::size_t axis = 0; axis < 3; ++axis) {
					out[static_cast<int>(axis)] =
						(required(paint).rows[axis][0] * point.x) + (required(paint).rows[axis][1] * point.y) +
						(required(paint).rows[axis][2] * point.z) + required(paint).rows[axis][3];
				}
				return out;
			};
			const Vec3 middle = inside(at.position);
			CHECK(std::abs(middle.x) < 1.0e-5F);
			CHECK(std::abs(middle.y) < 1.0e-5F);
			CHECK(std::abs(middle.z) < 1.0e-5F);
			const Vec3 corner_world = core::detail::glam_mat4_transform_point3(at.matrix(), Vec3(0.5F));
			const Vec3 corner = inside(corner_world);
			CHECK(std::abs(corner.x - 0.5F) < 1.0e-5F);
			CHECK(std::abs(corner.y - 0.5F) < 1.0e-5F);
			CHECK(std::abs(corner.z - 0.5F) < 1.0e-5F);
			CHECK(inside(at.position + Vec3(0.0F, -0.2F, 0.0F)).z < 0.0F);
		}

		TEST_CASE("a flattened decal box is not packed") {
			Transform flat = Transform::IDENTITY;
			flat.scale = Vec3(1.0F, 0.0F, 1.0F);
			decal::Chosen chosen;
			chosen.at = flat;
			chosen.decal = Decal::BOX;
			CHECK(!decal::Paint::of(chosen, decal::NO_PICTURE, decal::NO_PICTURE));
		}

		TEST_CASE("decal budget clamps like the rust cvar") {
			CHECK(decal::room(decal::DEFAULT_DECALS) == decal::MAX_DECALS);
			CHECK(decal::room(-4.0F) == 0U);
			CHECK(decal::room(7.9F) == 7U);
			CHECK(decal::room(1.0e9F) == decal::MAX_DECALS);
			CHECK(decal::room(std::numeric_limits<float>::quiet_NaN()) == decal::MAX_DECALS);
		}
	} // namespace
} // namespace colby::engine
