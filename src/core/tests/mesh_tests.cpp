#include "core/abi/mesh.hpp"
#include "core/unwrap.hpp"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace colby::core::abi {

	namespace {

		[[nodiscard]] std::uint32_t bits(float held) {
			return std::bit_cast<std::uint32_t>(held);
		}

		[[nodiscard]] MeshData flat_triangle() {
			MeshData mesh;
			mesh.vertices.emplace_back(Vec3(0.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F, 0.0F));
			mesh.vertices.emplace_back(Vec3(1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(1.0F, 0.0F));
			mesh.vertices.emplace_back(Vec3(0.0F, 0.0F, 1.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F, 1.0F));
			mesh.indices = {0, 1, 2};
			return mesh;
		}

	} // namespace

	TEST_CASE("mesh_vertex_blocks_have_the_asset_layout") {
		CHECK_EQ(sizeof(MeshVertex), 48U);
		CHECK_EQ(sizeof(SkinVertex), 12U);
		CHECK_EQ(sizeof(PaintVertex), 16U);
		CHECK_EQ(offsetof(MeshVertex, tangent), 32U);
		CHECK_EQ(offsetof(SkinVertex, weights), 8U);
		CHECK_EQ(offsetof(PaintVertex, uv2), 8U);
	}

	TEST_CASE("paint_vertex_rounds_colors_and_defaults_to_plain") {
		CHECK(PaintVertex::PLAIN.color == std::array<std::uint16_t, 4>{UINT16_MAX, UINT16_MAX, UINT16_MAX, UINT16_MAX});
		CHECK(PaintVertex::PLAIN.uv2 == std::array<float, 2>{0.0F, 0.0F});

		const PaintVertex painted(Vec4(0.5F, 0.25F, 1.0F, -1.0F), Vec2(0.25F, 0.75F));
		CHECK_EQ(painted.color[0], 32768U);
		CHECK_EQ(painted.color[1], 16384U);
		CHECK_EQ(painted.color[2], UINT16_MAX);
		CHECK_EQ(painted.color[3], 0U);
		CHECK_EQ(painted.uv2[0], 0.25F);
		CHECK_EQ(painted.uv2[1], 0.75F);

		const Vec4 color = painted.color_fractions();
		CHECK(std::abs(color.x - (32768.0F / 65535.0F)) < 1.0e-7F);
		CHECK_EQ(color.z, 1.0F);
		CHECK_EQ(color.w, 0.0F);
	}

	TEST_CASE("skin_vertex_counts_only_weighted_bones") {
		SkinVertex vertex = SkinVertex::rigid(7);
		CHECK(vertex.is_sound());
		CHECK(vertex.bones_below(8));
		CHECK_FALSE(vertex.bones_below(7));

		vertex.weights[1] = 1;
		vertex.weights[0] = 254;
		vertex.bones[1] = 20;
		CHECK(vertex.is_sound());
		CHECK_FALSE(vertex.bones_below(20));

		vertex.bones[2] = 30;
		CHECK(vertex.bones_below(21));
		vertex.weights[0] = 255;
		CHECK_FALSE(vertex.is_sound());
	}

	TEST_CASE("mesh_validation_uses_the_rust_edge_rules") {
		const MeshData empty;
		CHECK_EQ(empty.triangles(), 0U);
		CHECK(empty.is_empty());
		CHECK(empty.indices_are_in_range());
		CHECK(empty.skin_fits());
		CHECK(empty.paint_fits());
		CHECK(empty.sheet_fits());
		CHECK(empty.levels_are_in_range());
		CHECK(empty.levels_thin_out());
		const auto [low, high] = empty.bounds();
		CHECK(low == Vec3(0.0F));
		CHECK(high == Vec3(0.0F));

		MeshData mesh = flat_triangle();
		CHECK_EQ(mesh.triangles(), 1U);
		CHECK(mesh.indices_are_in_range());
		mesh.indices[1] = 3;
		CHECK_FALSE(mesh.indices_are_in_range());
		mesh.indices[1] = 1;

		mesh.skin.resize(2);
		CHECK(mesh.is_skinned());
		CHECK_FALSE(mesh.skin_fits());
		mesh.skin.resize(3);
		for (std::size_t index = 0; index < mesh.skin.size(); ++index) {
			mesh.skin[index] = SkinVertex::rigid(static_cast<std::uint16_t>(index));
		}
		CHECK(mesh.skin_fits());
		CHECK(mesh.weights_are_whole());
		mesh.skin[0].weights[0] = 1;
		mesh.skin[0].weights[1] = 0;
		CHECK_FALSE(mesh.weights_are_whole());
		mesh.skin[0] = SkinVertex::rigid(0);
		CHECK(mesh.bones_are_in_range(3));
		CHECK_FALSE(mesh.bones_are_in_range(2));

		mesh.paint.resize(2);
		CHECK(mesh.is_painted());
		CHECK_FALSE(mesh.paint_fits());
		mesh.paint.resize(3);
		CHECK(mesh.paint_fits());
		mesh.sheet = {8, 0};
		CHECK_FALSE(mesh.sheet_fits());
		mesh.sheet = {8, 8};
		CHECK(mesh.sheet_fits());
	}

	TEST_CASE("mesh_level_validation_requires_whole_thinning_finite_levels") {
		MeshData mesh = flat_triangle();
		mesh.vertices.emplace_back(Vec3(1.0F, 0.0F, 1.0F), Vec3(0.0F, 1.0F, 0.0F), Vec2(1.0F, 1.0F));

		Level level{.indices = {0, 1, 2}, .error = 0.0F};
		mesh.levels.push_back(level);
		CHECK(mesh.levels_are_in_range());
		CHECK_FALSE(mesh.levels_thin_out());

		level.error = 0.25F;
		mesh.levels[0] = level;
		CHECK_FALSE(mesh.levels_thin_out());

		mesh.indices = {0, 1, 2, 0, 2, 3};
		CHECK(mesh.levels_thin_out());
		mesh.levels[0].error = -0.1F;
		CHECK_FALSE(mesh.levels_thin_out());
		mesh.levels[0].error = std::numeric_limits<float>::infinity();
		CHECK_FALSE(mesh.levels_thin_out());
		mesh.levels[0].error = 0.25F;
		mesh.levels[0].indices.resize(2);
		CHECK_FALSE(mesh.levels_are_in_range());
		mesh.levels[0].indices = {0, 1, 4};
		CHECK_FALSE(mesh.levels_are_in_range());

		mesh.levels.clear();
		for (std::size_t index = 0; index <= MAX_LEVELS; ++index) {
			mesh.levels.push_back({.indices = {0, 1, 2}, .error = static_cast<float>(index)});
		}
		CHECK_FALSE(mesh.levels_are_in_range());
	}

	TEST_CASE("tangents_spread_and_orthogonalize_exactly") {
		MeshData mesh = flat_triangle();
		tangents(mesh);
		for (const MeshVertex& vertex : mesh.vertices) {
			CHECK_EQ(bits(vertex.tangent[0]), 0x3F800000U);
			CHECK_EQ(bits(vertex.tangent[1]), 0x00000000U);
			CHECK_EQ(bits(vertex.tangent[2]), 0x00000000U);
			CHECK_EQ(bits(vertex.tangent[3]), 0xBF800000U);
		}

		mesh.vertices[0].uv = {0.0F, 0.0F};
		mesh.vertices[1].uv = {0.0F, 0.0F};
		mesh.vertices[2].uv = {0.0F, 0.0F};
		tangents(mesh);
		for (const MeshVertex& vertex : mesh.vertices) {
			CHECK(std::isfinite(vertex.tangent[0]));
			CHECK(std::isfinite(vertex.tangent[1]));
			CHECK(std::isfinite(vertex.tangent[2]));
		}
	}

	TEST_CASE("primitive_shapes_have_the_specified_counts_and_bounds") {
		const MeshData box = cube();
		CHECK_EQ(box.vertices.size(), 24U);
		CHECK_EQ(box.indices.size(), 36U);
		CHECK_EQ(box.paint.size(), 24U);
		CHECK(box.sheet == std::array<std::uint32_t, 2>{14U, 21U});
		const auto [box_low, box_high] = box.bounds();
		CHECK(box_low == Vec3(-0.5F));
		CHECK(box_high == Vec3(0.5F));

		const MeshData square = quad();
		CHECK_EQ(square.vertices.size(), 4U);
		CHECK_EQ(square.indices.size(), 6U);
		CHECK_EQ(square.paint.size(), 4U);
		CHECK(square.sheet == std::array<std::uint32_t, 2>{7U, 7U});
		for (const MeshVertex& vertex : square.vertices) {
			CHECK(vertex.normal == std::array<float, 3>{0.0F, 1.0F, 0.0F});
		}

		const MeshData ball = sphere();
		CHECK_EQ(ball.vertices.size(), 17U * 25U);
		CHECK_EQ(ball.indices.size(), 16U * 24U * 6U);
		CHECK_EQ(ball.paint.size(), ball.vertices.size());
		CHECK(ball.sheet == SPHERE_SHEET);
		const auto [ball_low, ball_high] = ball.bounds();
		CHECK(std::abs(ball_low.x + 0.5F) < 1.0e-6F);
		CHECK(std::abs(ball_high.x - 0.5F) < 1.0e-6F);
		CHECK(std::abs(ball_low.y + 0.5F) < 1.0e-6F);
		CHECK(std::abs(ball_high.y - 0.5F) < 1.0e-6F);
	}

	TEST_CASE("cube_tangents_match_the_rust_golden_bits") {
		constexpr std::array<std::uint32_t, 96> expected{
			0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U,
			0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0xBF800000U,
			0x00000000U, 0x00000000U, 0x3F800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0x3F800000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0x3F800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
			0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U, 0xBF800000U, 0x00000000U, 0x00000000U, 0xBF800000U,
		};
		const MeshData mesh = cube();
		for (std::size_t vertex = 0; vertex < mesh.vertices.size(); ++vertex) {
			for (std::size_t component = 0; component < 4; ++component) {
				CHECK_EQ(bits(mesh.vertices.at(vertex).tangent.at(component)), expected.at((vertex * 4) + component));
			}
		}
	}

	TEST_CASE("primitive_uv2_layouts_match_the_rust_golden_bits") {
		constexpr std::array<std::array<std::uint32_t, 2>, 24> cube_uv2{
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3E924925U},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3E924925U},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3D430C31U},
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3D430C31U},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3E924925U},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3E924925U},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3D430C31U},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3D430C31U},
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3F1E79E8U},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3F1E79E8U},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3EC30C31U},
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3EC30C31U},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3F1E79E8U},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3F1E79E8U},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3EC30C31U},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3EC30C31U},
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3F73CF3DU},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3F73CF3DU},
			std::array<std::uint32_t, 2>{0x3EDB6DB7U, 0x3F36DB6EU},
			std::array<std::uint32_t, 2>{0x3D924925U, 0x3F36DB6EU},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3F73CF3DU},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3F73CF3DU},
			std::array<std::uint32_t, 2>{0x3F6DB6DBU, 0x3F36DB6EU},
			std::array<std::uint32_t, 2>{0x3F124925U, 0x3F36DB6EU},
		};
		const MeshData box = cube();
		for (std::size_t index = 0; index < cube_uv2.size(); ++index) {
			CHECK_EQ(bits(box.paint.at(index).uv2[0]), cube_uv2.at(index).at(0));
			CHECK_EQ(bits(box.paint.at(index).uv2[1]), cube_uv2.at(index).at(1));
		}

		constexpr std::array<std::array<std::uint32_t, 2>, 4> quad_uv2{
			std::array<std::uint32_t, 2>{0x3E124925U, 0x3F5B6DB7U},
			std::array<std::uint32_t, 2>{0x3F5B6DB7U, 0x3F5B6DB7U},
			std::array<std::uint32_t, 2>{0x3F5B6DB7U, 0x3E124925U},
			std::array<std::uint32_t, 2>{0x3E124925U, 0x3E124925U},
		};
		const MeshData square = quad();
		for (std::size_t index = 0; index < quad_uv2.size(); ++index) {
			CHECK_EQ(bits(square.paint.at(index).uv2[0]), quad_uv2.at(index).at(0));
			CHECK_EQ(bits(square.paint.at(index).uv2[1]), quad_uv2.at(index).at(1));
		}
	}

	TEST_CASE("unwrap_onto_matches_the_sheet_fractions_bit_exactly") {
		CHECK_EQ(bits(unwrap::onto(0.0F, 7)), bits(1.0F / 7.0F));
		CHECK_EQ(bits(unwrap::onto(1.0F, 7)), bits(6.0F / 7.0F));
		CHECK_EQ(bits(unwrap::onto(0.0F, 12)), bits(1.0F / 12.0F));
		CHECK_EQ(bits(unwrap::onto(1.0F, 12)), bits(11.0F / 12.0F));
	}

	TEST_CASE("mesh_registry_seeds_the_primitives_and_tracks_identity") {
		const Meshes meshes;
		CHECK_EQ(meshes.size(), 4U);
		CHECK_FALSE(meshes.is_empty());
		CHECK(meshes.find(CUBE_NAME) == MeshId::CUBE);
		CHECK(meshes.find(QUAD_NAME) == MeshId::QUAD);
		CHECK(meshes.find(SPHERE_NAME) == MeshId::SPHERE);
		REQUIRE(meshes.get(MeshId::NONE) != nullptr);
		CHECK(meshes.get(MeshId::NONE)->value().is_empty());
		REQUIRE(meshes.get(MeshId::CUBE) != nullptr);
		CHECK_EQ(meshes.get(MeshId::CUBE)->value().vertices.size(), 24U);
		CHECK_EQ(meshes.get(MeshId::QUAD)->value().vertices.size(), 4U);
		CHECK_EQ(meshes.get(MeshId::SPHERE)->value().vertices.size(), 425U);

		Meshes changed;
		const MeshId first = changed.insert("rock", flat_triangle());
		const MeshId second = changed.insert("rock", flat_triangle());
		CHECK(first == second);
		CHECK_EQ(changed.size(), 5U);

		const Id identity = Id::from_bits(123456);
		const MeshId adopted = changed.adopt("rock", identity);
		CHECK(adopted == first);
		const MeshId renamed = changed.adopt("renamed", identity);
		CHECK(renamed == first);
		CHECK(changed.find_by_id(identity) == renamed);
		CHECK(changed.find("renamed") == renamed);
		CHECK(changed.adopt("never_loaded", Id::from_bits(999)) == MeshId::NONE);
	}

} // namespace colby::core::abi
