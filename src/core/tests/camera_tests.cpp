#include "core/abi/camera.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>

namespace colby::core::abi {

	namespace {

		[[nodiscard]] std::array<std::uint32_t, 16> matrix_bits(const Mat4& matrix) {
			std::array<std::uint32_t, 16> bits{};
			std::size_t at = 0;
			for (glm::length_t column = 0; column < 4; ++column) {
				for (glm::length_t row = 0; row < 4; ++row) {
					bits.at(at++) = std::bit_cast<std::uint32_t>(matrix[column][row]);
				}
			}
			return bits;
		}

		[[nodiscard]] float length_of(const Vec3& held) {
			return std::sqrt((held.x * held.x) + (held.y * held.y) + (held.z * held.z));
		}

		[[nodiscard]] bool close(float one, float two, float tolerance = 1.0e-5F) {
			return std::abs(one - two) <= tolerance;
		}

	} // namespace

	TEST_CASE("camera_projection_matches_the_rust_golden_bits") {
		const float aspect = 16.0F / 9.0F;
		CHECK_EQ(std::bit_cast<std::uint32_t>(aspect), 0x3FE38E39U);

		constexpr std::array<std::uint32_t, 16> expected{
			0x3F83CB8CU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3FEA4D6BU, 0x00000000U, 0x00000000U,
			0x00000000U, 0x00000000U, 0xBF801065U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBDCCE708U, 0x00000000U,
		};
		CHECK_EQ(matrix_bits(Camera::DEFAULT.projection(aspect)), expected);
	}

	TEST_CASE("camera_view_matches_the_rust_golden_bits") {
		constexpr std::array<std::uint32_t, 16> expected{
			0x3F7FFFFFU, 0x00000000U, 0x80000000U, 0x00000000U, 0x80000000U, 0x3F6DB0A5U, 0x3EBE26EBU, 0x00000000U,
			0x00000000U, 0xBEBE26EAU, 0x3F6DB0A6U, 0x00000000U, 0x80000000U, 0xB4000000U, 0xC0AC5345U, 0x3F800000U,
		};
		CHECK_EQ(matrix_bits(Camera::DEFAULT.view()), expected);
	}

	TEST_CASE("camera_view_projection_matches_the_rust_golden_bits") {
		constexpr std::array<std::uint32_t, 16> expected{
			0x3F83CB8BU, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x3FD98B58U, 0xBEBE3F46U, 0xBEBE26EBU,
			0x00000000U, 0xBF2E0913U, 0xBF6DCF18U, 0xBF6DB0A6U, 0x00000000U, 0xB46A4D6BU, 0x40A935BBU, 0x40AC5345U,
		};
		CHECK_EQ(matrix_bits(Camera::DEFAULT.view_projection(16.0F / 9.0F)), expected);
	}

	TEST_CASE("camera_center_direction_is_the_line_of_sight_at_any_aspect") {
		const Camera camera = Camera::DEFAULT;
		const Vec3 center = camera.direction(Vec2(0.0F), 1.0F);
		const Vec3 wide = camera.direction(Vec2(0.0F), 16.0F / 9.0F);
		const Vec3 forward = ::colby::core::detail::glam_normalized(camera.target - camera.position);

		CHECK_EQ(std::bit_cast<std::uint32_t>(center.x), std::bit_cast<std::uint32_t>(forward.x));
		CHECK_EQ(std::bit_cast<std::uint32_t>(center.y), std::bit_cast<std::uint32_t>(forward.y));
		CHECK_EQ(std::bit_cast<std::uint32_t>(center.z), std::bit_cast<std::uint32_t>(forward.z));
		CHECK_EQ(std::bit_cast<std::uint32_t>(wide.x), std::bit_cast<std::uint32_t>(forward.x));
		CHECK_EQ(std::bit_cast<std::uint32_t>(wide.y), std::bit_cast<std::uint32_t>(forward.y));
		CHECK_EQ(std::bit_cast<std::uint32_t>(wide.z), std::bit_cast<std::uint32_t>(forward.z));
	}

	TEST_CASE("camera_direction_reaches_half_the_vertical_fov_at_the_top") {
		const Camera camera = Camera::DEFAULT;
		const Vec3 center = camera.direction(Vec2(0.0F), 1.0F);
		const Vec3 top = camera.direction(Vec2(0.0F, 1.0F), 1.0F);
		const float cosine = ::colby::core::detail::glam_dot(center, top);
		CHECK(close(std::acos(cosine), camera.fov_y * 0.5F, 1.0e-4F));
		CHECK(close(length_of(top), 1.0F));
	}

	TEST_CASE("camera_pixel_direction_measures_y_from_the_top") {
		const Camera camera = Camera::DEFAULT;
		const Vec2 viewport(1600.0F, 900.0F);
		const Vec3 center = camera.pixel_direction(Vec2(800.0F, 450.0F), viewport);
		const Vec3 ndc = camera.direction(Vec2(0.0F), 16.0F / 9.0F);
		CHECK_EQ(std::bit_cast<std::uint32_t>(center.x), std::bit_cast<std::uint32_t>(ndc.x));
		CHECK_EQ(std::bit_cast<std::uint32_t>(center.y), std::bit_cast<std::uint32_t>(ndc.y));
		CHECK_EQ(std::bit_cast<std::uint32_t>(center.z), std::bit_cast<std::uint32_t>(ndc.z));

		const Vec3 first_row = camera.pixel_direction(Vec2(800.0F, 0.0F), viewport);
		const Vec3 last_row = camera.pixel_direction(Vec2(800.0F, 900.0F), viewport);
		CHECK(first_row.y > center.y);
		CHECK(last_row.y < center.y);

		const Vec3 finite = camera.pixel_direction(Vec2(3.0F, 4.0F), Vec2(0.0F));
		CHECK(std::isfinite(finite.x));
		CHECK(std::isfinite(finite.y));
		CHECK(std::isfinite(finite.z));
	}

	TEST_CASE("camera_orbit_holds_pitch_short_of_the_poles") {
		Camera camera = Camera::DEFAULT;
		camera.orbit(0.0F, 10.0F, 3.0F);
		const Vec3 line = ::colby::core::detail::glam_normalized(camera.position - camera.target);
		CHECK(std::abs(::colby::core::detail::glam_dot(line, camera.up)) < 0.9999F);
		CHECK(close(length_of(camera.position - camera.target), 3.0F, 1.0e-5F));
	}

	TEST_CASE("camera_lerp_takes_exact_ends_and_blends_the_lens") {
		Camera one = Camera::DEFAULT;
		Camera two = Camera::DEFAULT;
		one.position = Vec3(1.0F, 2.0F, 3.0F);
		one.target = Vec3(0.0F, 1.0F, 0.0F);
		one.fov_y = 0.8F;
		one.focus = 2.0F;
		one.focus_range = 4.0F;
		one.blur = 8.0F;
		two.position = Vec3(4.0F, 1.0F, 2.0F);
		two.target = Vec3(1.0F, 0.0F, 0.0F);
		two.up = Vec3(0.0F, 0.0F, 1.0F);
		two.fov_y = 1.2F;
		two.focus = 6.0F;
		two.focus_range = 12.0F;
		two.blur = 20.0F;
		two.near = 0.5F;
		two.far = 50.0F;

		CHECK(one.lerp(two, 0.0F) == one);
		CHECK(one.lerp(two, 1.0F) == two);

		const Camera half = one.lerp(two, 0.5F);
		CHECK(close(half.position.x, 2.5F));
		CHECK(close(half.position.y, 1.5F));
		CHECK(close(half.position.z, 2.5F));
		CHECK(close(half.fov_y, 1.0F));
		CHECK(close(half.focus, 4.0F));
		CHECK(close(half.focus_range, 8.0F));
		CHECK(close(half.blur, 14.0F));
		CHECK(half.up == two.up);
		CHECK(close(half.near, two.near));
		CHECK(close(half.far, two.far));
	}

	TEST_CASE("camera_field_table_covers_the_whole_record") {
		CHECK_EQ(CAMERA_FIELDS.size(), 9U);
		CHECK_EQ(CAMERA_FIELDS[0].name, "position");
		CHECK_EQ(CAMERA_FIELDS[8].name, "blur");
		// NOLINTNEXTLINE(misc-const-correctness) the field table writes through a function pointer
		Camera camera = Camera::DEFAULT;
		REQUIRE(CAMERA_FIELDS[3].set(camera, Value::Float(1.5F)));
		CHECK_EQ(camera.fov_y, 1.5F);
		const Value held = CAMERA_FIELDS[3].get(camera);
		const auto* number = std::get_if<float>(&held.storage());
		REQUIRE(number != nullptr);
		CHECK_EQ(*number, 1.5F);
	}

} // namespace colby::core::abi
