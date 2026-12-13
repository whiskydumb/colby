#include "engine/shadow.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace colby::engine {
	namespace {
		using core::Mat4;
		using core::Vec3;
		using core::abi::Camera;

		constexpr std::array<std::uint32_t, 72> FIT0_BITS{
			0x3E10F475U, 0xBE30C202U, 0xBBF0B285U, 0x00000000U, 0x00000000U, 0x3E03AF41U, 0xBC70B285U, 0x00000000U,
			0xBE4F1414U, 0xBDF77602U, 0xBBA87CF7U, 0x00000000U, 0x3EED0000U, 0x3F0E8000U, 0x3F7F70CAU, 0x3F800000U,
			0x3D8303D0U, 0xBD9FC269U, 0xBBCDE0FBU, 0x00000000U, 0x00000000U, 0x3D6E0AA3U, 0xBC4DE0FBU, 0x00000000U,
			0xBDBB2A05U, 0xBD5FA9C6U, 0xBB901D7CU, 0x00000000U, 0xBB800000U, 0xBB800000U, 0x3F5DF96FU, 0x3F800000U,
			0x3CFF0725U, 0xBD1B7D8AU, 0xBBA10A80U, 0x00000000U, 0x00000000U, 0x3CE7AE41U, 0xBC210A80U, 0x00000000U,
			0xBD3629ADU, 0xBCD9AFC0U, 0xBB617519U, 0x00000000U, 0xBE4E0000U, 0xBE760000U, 0x3F32E0C1U, 0x3F800000U,
			0x3C3E57F7U, 0xBC681AD4U, 0xBB3C119FU, 0x00000000U, 0x00000000U, 0x3C2CEB07U, 0xBBBC119FU, 0x00000000U,
			0xBC87F5B1U, 0xBC22792DU, 0xBB03A5EFU, 0x00000000U, 0xBEA30000U, 0xBEC40000U, 0x3EE4F28FU, 0x3F800000U,
			0x40834FF4U, 0x411148B2U, 0x419545D6U, 0x42480000U, 0x3C01A289U, 0x3C8F6D97U, 0x3D135DAFU, 0x3DC571F6U,
		};
		constexpr std::array<std::uint32_t, 72> FIT1_BITS{
			0x3DA436A1U, 0xBDE7B7EEU, 0xBB90DDB4U, 0x00000000U, 0x00000000U, 0x3D48D29BU, 0xBC71717FU, 0x00000000U,
			0xBDF651F3U, 0xBD9A7A9EU, 0xBB41279AU, 0x00000000U, 0xBEBE0000U, 0xBE340000U, 0x3F62DB89U, 0x3F800000U,
			0x3D12F5DCU, 0xBD4F5F83U, 0xBB648FB8U, 0x00000000U, 0x00000000U, 0x3CB3B92EU, 0xBC3E77C3U, 0x00000000U,
			0xBD5C70CBU, 0xBD0A3FACU, 0xBB185FD0U, 0x00000000U, 0xBF040000U, 0xBEDE0000U, 0x3F5063B5U, 0x3F800000U,
			0x3C8EA045U, 0xBCC941C9U, 0xBB22A36FU, 0x00000000U, 0x00000000U, 0x3C2E6C36U, 0xBC078832U, 0x00000000U,
			0xBCD5F069U, 0xBC862BDAU, 0xBAD8D9E9U, 0x00000000U, 0xBF130000U, 0xBF0A0000U, 0x3F3C7C94U, 0x3F800000U,
			0x3BE11E17U, 0xBC1ED460U, 0xBAAEE8FEU, 0x00000000U, 0x00000000U, 0x3B89A6FEU, 0xBB91C228U, 0x00000000U,
			0xBC28D692U, 0xBBD3C5D4U, 0xBA6936A7U, 0x00000000U, 0xBF1C0000U, 0xBF1A0000U, 0x3F25C9B7U, 0x3F800000U,
			0x40C8262BU, 0x415FA57CU, 0x41E67163U, 0x42920000U, 0x3C5D6023U, 0x3CF75D65U, 0x3D7EE1D2U, 0x3E217BD8U,
		};
		constexpr std::array<std::uint32_t, 72> FIT2_BITS{
			0xC457E54BU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBCA3D518U, 0x00000000U,
			0x00000000U, 0x4457E54BU, 0x00000000U, 0x00000000U, 0x00000000U, 0x3FEE4000U, 0x3F7FFE7BU, 0x3F800000U,
			0xC41983A1U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBCA3D44EU, 0x00000000U,
			0x00000000U, 0x441983A0U, 0x00000000U, 0x00000000U, 0x00000000U, 0x40412000U, 0x3F7FFDDDU, 0x3F800000U,
			0xC3BE4712U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBCA3D2A2U, 0x00000000U,
			0x00000000U, 0x43BE4712U, 0x00000000U, 0x00000000U, 0x00000000U, 0x405DE000U, 0x3F7FFC8FU, 0x3F800000U,
			0xC3526756U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBCA3CF11U, 0x00000000U,
			0x00000000U, 0x43526756U, 0x00000000U, 0x00000000U, 0x00000000U, 0x405C8000U, 0x3F7FF9C5U, 0x3F800000U,
			0x3B582B6DU, 0x3BD53F68U, 0x3C3F26A5U, 0x3CAC0831U, 0x3617C6EAU, 0x365573DEU, 0x36AC3627U, 0x371BBD1EU,
		};
		constexpr std::array<std::uint32_t, 96> FACES_BITS{
			0x00000000U, 0x00000000U, 0x3F814AFEU, 0x3F800000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x40400000U, 0xC0000000U, 0xBF8E38E4U, 0xBF800000U,
			0x00000000U, 0x00000000U, 0xBF814AFEU, 0xBF800000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0xBF800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xC0400000U, 0xC0000000U, 0x3F68BA30U, 0x3F800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F814AFEU, 0x3F800000U,
			0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x40400000U, 0xC007C1F1U, 0xC0000000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBF814AFEU, 0xBF800000U,
			0x00000000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0xC0400000U, 0x3FF5A816U, 0x40000000U,
			0xBF800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0x3F814AFEU, 0x3F800000U, 0x3F800000U, 0xC0000000U, 0x403B798AU, 0x40400000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0xBF814AFEU, 0xBF800000U, 0xBF800000U, 0xC0000000U, 0xC0486770U, 0xC0400000U,
		};
		constexpr std::array<std::uint32_t, 16> CONE_BITS{
			0xBFBB18DAU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0xBF814AFDU, 0xBF800000U,
			0x00000000U, 0x3FBB18DAU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x407AD40AU, 0x40800000U,
		};
		constexpr std::array<std::uint32_t, 3> SPREAD_BITS{
			0x3C000000U,
			0x3B8BDA7BU,
			0x3CA49E23U,
		};
		constexpr std::array<std::uint32_t, 160> TILES_BITS{
			0x00000000U, 0x00000000U, 0x3F800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x3F800000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x40000000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x40400000U,
			0x3A000000U, 0x3A000000U, 0x3E7F8000U, 0x3E7F8000U, 0x00000000U, 0x00000000U, 0x3E800000U, 0x40800000U,
			0x3E804000U, 0x3A000000U, 0x3EFFC000U, 0x3E7F8000U, 0x3E800000U, 0x00000000U, 0x3E800000U, 0x40800000U,
			0x3F002000U, 0x3A000000U, 0x3F3FE000U, 0x3E7F8000U, 0x3F000000U, 0x00000000U, 0x3E800000U, 0x40800000U,
			0x3F402000U, 0x3A000000U, 0x3F7FE000U, 0x3E7F8000U, 0x3F400000U, 0x00000000U, 0x3E800000U, 0x40800000U,
			0x3A000000U, 0x3E804000U, 0x3E7F8000U, 0x3EFFC000U, 0x00000000U, 0x3E800000U, 0x3E800000U, 0x40800000U,
			0x3E804000U, 0x3E804000U, 0x3EFFC000U, 0x3EFFC000U, 0x3E800000U, 0x3E800000U, 0x3E800000U, 0x40800000U,
			0x3F002000U, 0x3E804000U, 0x3F3FE000U, 0x3EFFC000U, 0x3F000000U, 0x3E800000U, 0x3E800000U, 0x40800000U,
			0x3F402000U, 0x3E804000U, 0x3F7FE000U, 0x3EFFC000U, 0x3F400000U, 0x3E800000U, 0x3E800000U, 0x40800000U,
			0x3A000000U, 0x3F002000U, 0x3E7F8000U, 0x3F3FE000U, 0x00000000U, 0x3F000000U, 0x3E800000U, 0x40800000U,
			0x3E804000U, 0x3F002000U, 0x3EFFC000U, 0x3F3FE000U, 0x3E800000U, 0x3F000000U, 0x3E800000U, 0x40800000U,
			0x3F002000U, 0x3F002000U, 0x3F3FE000U, 0x3F3FE000U, 0x3F000000U, 0x3F000000U, 0x3E800000U, 0x40800000U,
			0x3F402000U, 0x3F002000U, 0x3F7FE000U, 0x3F3FE000U, 0x3F400000U, 0x3F000000U, 0x3E800000U, 0x40800000U,
			0x3A000000U, 0x3F402000U, 0x3E7F8000U, 0x3F7FE000U, 0x00000000U, 0x3F400000U, 0x3E800000U, 0x40800000U,
			0x3E804000U, 0x3F402000U, 0x3EFFC000U, 0x3F7FE000U, 0x3E800000U, 0x3F400000U, 0x3E800000U, 0x40800000U,
			0x3F002000U, 0x3F402000U, 0x3F3FE000U, 0x3F7FE000U, 0x3F000000U, 0x3F400000U, 0x3E800000U, 0x40800000U,
			0x3F402000U, 0x3F402000U, 0x3F7FE000U, 0x3F7FE000U, 0x3F400000U, 0x3F400000U, 0x3E800000U, 0x40800000U,
		};

		void append_matrix(std::vector<std::uint32_t>& out, const Mat4& matrix) {
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					out.push_back(std::bit_cast<std::uint32_t>(matrix[column][row]));
				}
			}
		}

		[[nodiscard]] std::vector<std::uint32_t> fit_bits(const shadow::Cascades& cascades) {
			std::vector<std::uint32_t> out;
			for (const Mat4& matrix : cascades.matrices) {
				append_matrix(out, matrix);
			}
			for (const float split : cascades.splits) {
				out.push_back(std::bit_cast<std::uint32_t>(split));
			}
			for (const float texel : cascades.texels) {
				out.push_back(std::bit_cast<std::uint32_t>(texel));
			}
			return out;
		}

		[[nodiscard]] std::vector<std::uint32_t> vector_of(const std::uint32_t* bits, std::size_t count) {
			return {bits, bits + count};
		}

		template <std::size_t N>
		[[nodiscard]] std::vector<std::uint32_t> vector_of(const std::array<std::uint32_t, N>& bits) {
			return vector_of(bits.data(), bits.size());
		}
	} // namespace

	TEST_CASE("shadow cascade arithmetic matches the rust bits exactly") {
		Camera golden;
		golden.position = Vec3(4.0F, 4.0F, 7.0F);
		golden.target = Vec3(0.0F);
		golden.up = Vec3(0.0F, 1.0F, 0.0F);
		golden.fov_y = 0.9F;
		golden.near = 0.1F;
		golden.far = 200.0F;
		CHECK(fit_bits(shadow::fit(golden, 1280.0F / 720.0F, Vec3(-0.5F, -1.0F, -0.35F), 50.0F)) ==
			  vector_of(FIT0_BITS));

		Camera moved;
		moved.position = Vec3(1.25F, -2.0F, 3.0F);
		moved.target = Vec3(0.2F, 0.5F, -4.0F);
		moved.up = Vec3(0.0F, 1.0F, 0.0F);
		moved.fov_y = 1.17F;
		moved.near = 0.25F;
		moved.far = 160.0F;
		CHECK(fit_bits(shadow::fit(moved, 4.0F / 3.0F, Vec3(-0.3F, -1.0F, -0.2F), 73.0F)) == vector_of(FIT1_BITS));

		Camera broken;
		broken.position = Vec3(0.0F);
		broken.target = Vec3(0.0F);
		broken.up = Vec3(0.0F, 1.0F, 0.0F);
		broken.fov_y = 0.0F;
		broken.near = 0.0F;
		broken.far = 0.0F;
		CHECK(fit_bits(shadow::fit(broken, 0.0F, Vec3(0.0F), 0.0F)) == vector_of(FIT2_BITS));
	}

	TEST_CASE("shadow local view arithmetic matches the rust bits exactly") {
		std::vector<std::uint32_t> actual_faces;
		for (const Mat4& matrix : shadow::faces(Vec3(1.0F, 2.0F, -3.0F), 10.0F)) {
			append_matrix(actual_faces, matrix);
		}
		CHECK(actual_faces == vector_of(FACES_BITS));

		std::vector<std::uint32_t> actual_cone;
		append_matrix(actual_cone, shadow::cone(Vec3(0.0F, 4.0F, 0.0F), Vec3(0.0F, -1.0F, 0.0F), 12.0F, 0.6F));
		CHECK(actual_cone == vector_of(CONE_BITS));

		const std::vector<std::uint32_t> actual_spread{
			std::bit_cast<std::uint32_t>(shadow::point_spread()),
			std::bit_cast<std::uint32_t>(shadow::cone_spread(0.5F)),
			std::bit_cast<std::uint32_t>(shadow::cone_spread(1.2F)),
		};
		CHECK(actual_spread == vector_of(SPREAD_BITS));
	}

	TEST_CASE("shadow atlas tile arithmetic matches the rust bits exactly") {
		std::vector<std::uint32_t> actual;
		const auto append_tile = [&actual](const shadow::Tile& tile) {
			for (const float value : tile.bounds) {
				actual.push_back(std::bit_cast<std::uint32_t>(value));
			}
			for (const float value : tile.place) {
				actual.push_back(std::bit_cast<std::uint32_t>(value));
			}
		};
		for (const shadow::Tile& tile : shadow::cascade_tiles()) {
			append_tile(tile);
		}
		for (std::uint32_t slot = 0; slot < shadow::LOCAL_TILES; ++slot) {
			append_tile(shadow::Tile::local(slot));
		}
		CHECK(actual == vector_of(TILES_BITS));
	}

	TEST_CASE("shadow tile and slot semantics match the rust contract") {
		for (std::uint32_t slice = 0; slice < shadow::CASCADES; ++slice) {
			const shadow::Tile tile = shadow::Tile::layer(slice);
			CHECK(tile.layer_index() == slice);
			CHECK(tile.viewport() == std::array<std::uint32_t, 3>{0, 0, shadow::RESOLUTION});
		}
		shadow::Slots slots = shadow::Slots::with_room(shadow::LOCAL_TILES);
		CHECK(slots.take(6) == 0);
		CHECK(slots.take(6) == 6);
		CHECK(slots.take(6) == std::nullopt);
		CHECK(slots.take(1) == 12);
		CHECK(slots.used() == 13);
		CHECK(slots.take(0) == std::nullopt);
		CHECK(shadow::Slots::with_room(0).take(1) == std::nullopt);
	}

} // namespace colby::engine
