#include "engine/mesh_capture.hpp"

#include <doctest/doctest.h>

#include <array>
#include <vector>

namespace colby::engine {

	namespace {

		template <std::size_t N>
		[[nodiscard]] std::vector<std::uint32_t> words(const std::array<std::uint32_t, N>& bits) {
			return {bits.begin(), bits.end()};
		}

	} // namespace

	TEST_CASE("mesh_capture_camera_matches_the_rust_golden_bits") {
		constexpr std::array<std::uint32_t, 16> expected{
			0x3F8169AEU, 0xBEE9B816U, 0xBEE3AB5EU, 0xBEE38E39U, 0x00000000U, 0x3FED5EF6U, 0xBEE3AB5EU, 0xBEE38E39U,
			0xBF13E67EU, 0xBF4C8113U, 0xBF4735F3U, 0xBF471C72U, 0x00000000U, 0x00000000U, 0x410E78A4U, 0x41100000U,
		};

		CHECK(control_view_projection_bits() == words(expected));
	}

	TEST_CASE("mesh_capture_models_match_the_rust_golden_bits") {
		constexpr std::array<std::uint32_t, 16> floor{
			0x41600000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0x41600000U, 0x00000000U, 0x00000000U, 0xBF000000U, 0x00000000U, 0x3F800000U,
		};
		constexpr std::array<std::uint32_t, 16> identity{
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U,
		};
		constexpr std::array<std::uint32_t, 16> pyramid{
			0x3F800000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0x00000000U, 0x40200000U, 0x00000000U, 0x00000000U, 0x3F800000U,
		};

		CHECK(control_model_bits(0) == words(floor));
		CHECK(control_model_bits(1) == words(identity));
		CHECK(control_model_bits(2) == words(pyramid));
		CHECK(control_model_bits(3).empty());
	}

} // namespace colby::engine
