#include "engine/detail.hpp"

#include "core/abi/camera.hpp"
#include "core/abi/entity.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <numbers>
#include <vector>

namespace colby::engine {
	namespace {
		using detail_lod::Eye;
		using detail_lod::PlacedBox;

		[[nodiscard]] PlacedBox box(const core::Vec3& center, const core::Vec3& half) {
			return PlacedBox{
				.center = center,
				.edges =
					{
						core::Vec3(half.x, 0.0F, 0.0F),
						core::Vec3(0.0F, half.y, 0.0F),
						core::Vec3(0.0F, 0.0F, half.z),
					},
				.round = core::detail::glam_length(half),
			};
		}

		/// rust Bounds::carried: transform the middle and carry each half-edge
		/// down its own matrix column.
		[[nodiscard]] PlacedBox carried(const core::Vec3& center, const core::Vec3& half,
										const core::abi::Transform& transform) {
			const core::Mat4 matrix = transform.matrix();
			PlacedBox out;
			out.center = core::detail::glam_mat4_transform_point3(matrix, center);
			out.edges[0] = core::Vec3(matrix[0]) * half.x;
			out.edges[1] = core::Vec3(matrix[1]) * half.y;
			out.edges[2] = core::Vec3(matrix[2]) * half.z;
			out.round = (core::detail::glam_length(out.edges[0]) + core::detail::glam_length(out.edges[1]) +
						 core::detail::glam_length(out.edges[2])) *
						std::fma(4.0F, FLT_EPSILON, 1.0F);
			return out;
		}

		[[nodiscard]] PlacedBox unit_at(float z) {
			return carried(core::Vec3(0.0F), core::Vec3(0.5F), core::abi::Transform::at(core::Vec3(0.0F, 0.0F, z)));
		}

		[[nodiscard]] Eye looking(float threshold) {
			core::abi::Camera camera = core::abi::Camera::DEFAULT;
			camera.position = core::Vec3(0.0F);
			camera.target = core::Vec3(0.0F, 0.0F, -1.0F);
			camera.fov_y = 1.0F;
			return Eye::create(camera.position, camera.projection(16.0F / 9.0F), 720, threshold);
		}

		TEST_CASE("detail nearest oriented-box distance matches rust's rotated and degenerate cases") {
			const PlacedBox upright = box(core::Vec3(0.0F, 0.0F, -10.0F), core::Vec3(0.5F));
			CHECK(std::abs(detail_lod::distance(upright, core::Vec3(0.0F)) - 9.5F) < 1.0e-5F);
			CHECK(detail_lod::distance(upright, core::Vec3(0.0F, 0.0F, -10.2F)) < 1.0e-6F);
			const float corner = detail_lod::distance(upright, core::Vec3(3.5F, 4.5F, -10.0F));
			CHECK(std::abs(corner - std::sqrt(25.0F)) < 1.0e-4F);

			constexpr float quarter = std::numbers::pi_v<float> / 4.0F;
			core::abi::Transform turned = core::abi::Transform::IDENTITY;
			turned.position = core::Vec3(0.0F, 0.0F, -20.0F);
			turned.rotation = core::Quat(std::cos(quarter * 0.5F), 0.0F, std::sin(quarter * 0.5F), 0.0F);
			turned.scale = core::Vec3(20.0F, 1.0F, 1.0F);
			const PlacedBox bar = carried(core::Vec3(0.0F), core::Vec3(0.5F), turned);
			const float along = detail_lod::distance(bar, core::Vec3(0.0F));
			CHECK(std::abs(along - 14.265F) < 0.01F);
			CHECK(along < 20.0F);
			CHECK(along > 20.0F - bar.round);

			const core::abi::Transform sheet_at = core::abi::Transform::at(core::Vec3(0.0F, -2.0F, -10.0F));
			const PlacedBox sheet = carried(core::Vec3(0.0F), core::Vec3(0.5F, 0.0F, 0.5F), sheet_at);
			const float flat = detail_lod::distance(sheet, core::Vec3(0.0F));
			CHECK(std::abs(flat - std::sqrt(94.25F)) < 1.0e-4F);
		}

		TEST_CASE("detail level threshold is multiplication, exact and inclusive") {
			const Eye exact{.eye = core::Vec3(0.0F), .pixels = 256.0F, .threshold = 1.0F};
			const PlacedBox eight = box(core::Vec3(0.0F, 0.0F, -8.5F), core::Vec3(0.5F));
			const std::vector<float> fits{1.0F / 32.0F};
			const std::vector<float> past{(1.0F / 32.0F) + 1.0e-6F};
			CHECK(std::bit_cast<std::uint32_t>(detail_lod::distance(eight, core::Vec3(0.0F))) ==
				  std::bit_cast<std::uint32_t>(8.0F));
			CHECK(exact.level(eight, 1.0F, fits) == 1);
			CHECK(exact.level(eight, 1.0F, past) == 0);

			const Eye view = looking(1.0F);
			const PlacedBox unit = unit_at(-100.5F);
			const float per_unit = 720.0F / (2.0F * std::tan(0.5F)) / 100.0F;
			const std::vector<float> errors{0.4F / per_unit, 0.9F / per_unit, 1.9F / per_unit};
			CHECK(view.level(unit, 1.0F, errors) == 2);
			CHECK(view.level(unit, 2.0F, errors) == 1);
			CHECK(looking(2.0F).level(unit, 1.0F, errors) == 3);
			CHECK(view.level(unit, 1.0F, {}) == 0);
		}

		TEST_CASE("detail eye construction clamps height and does not use view direction") {
			core::abi::Camera camera = core::abi::Camera::DEFAULT;
			camera.position = core::Vec3(0.0F);
			camera.target = core::Vec3(0.0F, 0.0F, -1.0F);
			camera.fov_y = 1.0F;
			const core::Mat4 projection = camera.projection(16.0F / 9.0F);
			const Eye eye = Eye::create(camera.position, projection, 720, 1.0F);
			CHECK(std::bit_cast<std::uint32_t>(eye.pixels) ==
				  std::bit_cast<std::uint32_t>(projection[1][1] * 720.0F * 0.5F));
			const Eye clamped = Eye::create(camera.position, projection, 70000, 1.0F);
			CHECK(std::bit_cast<std::uint32_t>(clamped.pixels) ==
				  std::bit_cast<std::uint32_t>(projection[1][1] * 65535.0F * 0.5F));
			CHECK(detail_lod::level_byte(2) == 2);
			CHECK(detail_lod::level_byte(255) == 255);
			CHECK(detail_lod::level_byte(256) == 255);
			CHECK(detail_lod::level_byte(1000) == 255);
		}

		TEST_CASE("detail thresholds, nan and eye inside semantics") {
			const PlacedBox far = box(core::Vec3(0.0F, 0.0F, -1000000.0F), core::Vec3(0.5F));
			const Eye eye{.eye = core::Vec3(0.0F), .pixels = 256.0F, .threshold = 1.0F};
			const std::vector<float> errors{0.0F, 2.0e-9F};
			CHECK(eye.level(far, 1.0F, errors) == 2);
			for (const float threshold : {0.0F, -1.0F, NAN}) {
				const Eye off{.eye = core::Vec3(0.0F), .pixels = 256.0F, .threshold = threshold};
				CHECK(off.level(far, 1.0F, errors) == 0);
			}
			const PlacedBox around = box(core::Vec3(0.0F), core::Vec3(2.0F));
			CHECK(eye.level(around, 1.0F, std::vector<float>{1.0e-12F}) == 0);
			const std::vector<float> broken{1.0e-6F, NAN, 2.0e-6F};
			CHECK(eye.level(far, 1.0F, broken) == 1);
		}

		TEST_CASE("detail smallness uses nearest point with exact inclusive boundaries") {
			const Eye eye{.eye = core::Vec3(0.0F), .pixels = 256.0F, .threshold = 1.0F};
			const PlacedBox rod = box(core::Vec3(0.0F, 0.0F, -8.0F), core::Vec3(0.5F, 0.0F, 0.0F));
			CHECK(std::bit_cast<std::uint32_t>(detail_lod::distance(rod, core::Vec3(0.0F))) ==
				  std::bit_cast<std::uint32_t>(8.0F));
			CHECK(!eye.under(rod, 32.0F));
			CHECK(eye.under(rod, 32.000008F));
			CHECK(eye.under(rod, 64.0F));

			core::abi::Transform plate_at = core::abi::Transform::at(core::Vec3(0.0F, 0.0F, -8.5F));
			plate_at.scale = core::Vec3(0.75F, 0.0F, 1.0F);
			const PlacedBox plate = carried(core::Vec3(0.0F), core::Vec3(0.5F), plate_at);
			CHECK(std::bit_cast<std::uint32_t>(detail_lod::distance(plate, core::Vec3(0.0F))) ==
				  std::bit_cast<std::uint32_t>(8.0F));
			CHECK(!eye.under(plate, 40.0F));
			CHECK(eye.under(plate, 40.000004F));
			for (const float size : {0.0F, -1.0F, NAN}) {
				CHECK(!eye.under(rod, size));
			}
			const PlacedBox around = box(core::Vec3(0.0F), core::Vec3(2.0F));
			CHECK(!eye.under(around, 1000000.0F));
		}

		TEST_CASE("detail further away is never finer on rust's exact walk") {
			const std::vector<float> errors{0.001F, 0.002F, 0.004F, 0.008F, 0.016F, 0.032F, 0.064F};
			const Eye view = looking(1.0F);
			std::size_t before = 0;
			for (std::uint32_t step = 1; step < 400; ++step) {
				const float away = static_cast<float>(step) * 0.5F;
				const std::size_t level = view.level(unit_at(-away), 1.0F, errors);
				CHECK(level >= before);
				before = level;
			}
			CHECK(before == errors.size());
		}
	} // namespace
} // namespace colby::engine
