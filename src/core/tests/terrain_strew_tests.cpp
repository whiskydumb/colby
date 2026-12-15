#include "core/abi/strew_layout.hpp"
#include "core/abi/terrain.hpp"
#include "core/unwrap.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>

namespace colby::core::abi {

	namespace {
		[[nodiscard]] Vec3 piece_at(const Piece& piece) {
			return {piece.at[0], piece.at[1], piece.at[2]};
		}

		[[nodiscard]] MeshData flat_square(float extent) {
			MeshData mesh;
			mesh.vertices.emplace_back(Vec3(-extent, 0.0F, -extent), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F));
			mesh.vertices.emplace_back(Vec3(extent, 0.0F, -extent), Vec3(0.0F, 1.0F, 0.0F), Vec2(1.0F, 0.0F));
			mesh.vertices.emplace_back(Vec3(-extent, 0.0F, extent), Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F, 1.0F));
			mesh.vertices.emplace_back(Vec3(extent, 0.0F, extent), Vec3(0.0F, 1.0F, 0.0F), Vec2(1.0F));
			mesh.indices = {0, 2, 1, 1, 2, 3};
			return mesh;
		}

		[[nodiscard]] MeshData flat_ground() {
			return flat_square(32.0F);
		}
	} // namespace

	TEST_CASE("terrain_none_builds_nothing_and_a_small_grid_has_the_rust_shape") {
		CHECK(Terrain::NONE.build().vertices.empty());
		CHECK(Terrain::NONE.build().indices.empty());

		Terrain terrain = Terrain::hills();
		terrain.side = 5.0F;
		const MeshData mesh = terrain.build();
		CHECK_EQ(mesh.vertices.size(), 25U);
		CHECK_EQ(mesh.indices.size(), 4U * 4U * 6U);
		CHECK_EQ(mesh.triangles(), 32U);
		for (const std::uint32_t index : mesh.indices) {
			CHECK(index < mesh.vertices.size());
		}
		CHECK_EQ(mesh.paint.size(), mesh.vertices.size());
	}

	TEST_CASE("terrain_mesh_is_seeded_centered_tiled_and_unwrapped") {
		Terrain terrain = Terrain::hills();
		terrain.side = 3.0F;
		terrain.size = 64.0F;
		terrain.tiling = 8.0F;
		const MeshData mesh = terrain.build();
		CHECK_EQ(mesh.vertices.size(), 9U);
		CHECK_EQ(mesh.vertices.front().position[0], doctest::Approx(-32.0F));
		CHECK_EQ(mesh.vertices.back().position[0], doctest::Approx(32.0F));
		CHECK_EQ(mesh.vertices.back().uv[0], doctest::Approx(8.0F));
		const std::uint32_t sheet = unwrap::square(64.0F);
		CHECK(sheet == 322U);
		CHECK(mesh.sheet[0] == sheet);
		CHECK(mesh.sheet[1] == sheet);
		CHECK_EQ(mesh.paint.front().uv2[0], 1.0F / 322.0F);
		CHECK_EQ(mesh.paint.back().uv2[0], 321.0F / 322.0F);
		CHECK_EQ(mesh.paint[1].uv2[0], 161.0F / 322.0F);
		CHECK_EQ(mesh.paint[1].uv2[1], 1.0F / 322.0F);
		for (const PaintVertex& paint : mesh.paint) {
			CHECK(paint.color[0] == UINT16_MAX);
			CHECK(paint.color[1] == UINT16_MAX);
			CHECK(paint.color[2] == UINT16_MAX);
			CHECK(paint.color[3] == UINT16_MAX);
		}

		Terrain other = terrain;
		other.seed = 8;
		CHECK(mesh.vertices[4].position != other.build().vertices[4].position);
	}

	TEST_CASE("strew_laying_is_deterministic_and_matches_the_rust_digest") {
		const Terrain ground_rule = Terrain::of(1971);
		const MeshData ground = ground_rule.build();
		Strewing rule = Strewing::NONE;
		rule.strews = 1;
		rule.density = 0.5F;
		rule.seed = 42;
		rule.slope = 20.0F;
		rule.band = std::array<float, 2>{-2.0F, 3.0F};
		rule.size = std::array<float, 2>{0.5F, 1.5F};
		rule.sink = std::array<float, 2>{0.0F, 0.25F};
		rule.align = 0.5F;
		rule.tilt = 12.0F;
		rule.shade = 0.3F;
		Transform local = Transform::IDENTITY;
		const float half = std::sqrt(0.5F);
		local.rotation = Quat(half, -half, 0.0F, 0.0F);
		local.scale = Vec3(1.0F, 2.0F, 1.0F);
		const Laid one = lay_out(ground, rule, local, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		const Laid two = lay_out(ground, rule, local, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		CHECK(one == two);
		CHECK_EQ(one.pieces.size(), 7815U);
		CHECK_EQ(one.digest, 0x5AF8835570F4A0AAULL);
	}

	TEST_CASE("strew_density_prefix_band_mask_and_ceiling_behave_as_written") {
		Strewing rule = Strewing::NONE;
		rule.density = 0.2F;
		rule.seed = 3;
		const MeshData ground = flat_ground();
		const Laid thin = lay_out(ground, rule, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		rule.density = 0.4F;
		const Laid dense = lay_out(ground, rule, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		CHECK(dense.pieces.size() > thin.pieces.size());
		for (const Piece& piece : thin.pieces) {
			CHECK(std::ranges::find(dense.pieces, piece) != dense.pieces.end());
		}

		Strewing banded = rule;
		banded.band = std::array<float, 2>{1.0F, 2.0F};
		CHECK(lay_out(ground, banded, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, nullptr).pieces.empty());

		auto open_made = Mask::over(Vec3(-32.0F, 0.0F, -32.0F), Vec3(32.0F, 0.0F, 32.0F));
		if (!open_made.has_value()) {
			FAIL("an open mask over a flat box exists");
			return;
		}
		const Mask& open = *open_made;
		const Laid through_open = lay_out(ground, rule, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, &open);
		CHECK(through_open.pieces == dense.pieces);
		CHECK_EQ(through_open.masked, 0U);
	}

	TEST_CASE("strew_patches_are_contiguous_sorted_and_box_their_copies") {
		Strewing rule = Strewing::NONE;
		rule.strews = 1;
		rule.density = 2.0F;
		rule.seed = 11;
		const Laid laid = lay_out(flat_ground(), rule, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		REQUIRE(!laid.patches.empty());
		std::size_t first = 0;
		for (const Patch& patch : laid.patches) {
			const auto [begin, end] = patch.run();
			CHECK_EQ(begin, first);
			CHECK(end > begin);
			CHECK(end <= laid.pieces.size());
			Vec3 low(1.0e30F);
			Vec3 high(-1.0e30F);
			for (std::size_t index = begin; index < end; ++index) {
				const Vec3 at(piece_at(laid.pieces[index]));
				low = colby::core::detail::glam_min(low, at);
				high = colby::core::detail::glam_max(high, at);
			}
			CHECK(patch.low[0] <= low.x);
			CHECK(patch.low[1] <= low.y);
			CHECK(patch.low[2] <= low.z);
			CHECK(patch.high[0] >= high.x);
			CHECK(patch.high[1] >= high.y);
			CHECK(patch.high[2] >= high.z);
			CHECK(patch.largest > 0.0F);
			first = end;
		}
		CHECK_EQ(first, laid.pieces.size());
	}

	TEST_CASE("mask_interpolation_digest_paint_clear_and_fitting_are_exact") {
		auto made = Mask::create(std::array<float, 2>{0.0F, 0.0F}, 2.0F, std::array<std::uint32_t, 2>{2U, 1U},
								 std::vector<std::uint8_t>{0U, OPEN});
		if (!made.has_value()) {
			FAIL("a two-cell mask exists");
			return;
		}
		Mask mask = *made;
		CHECK_EQ(mask.at(1.0F, 1.0F), 0.0F);
		CHECK_EQ(mask.at(3.0F, 1.0F), 1.0F);
		CHECK(std::abs(mask.at(2.0F, 1.0F) - 0.5F) < 1.0e-6F);
		CHECK_EQ(mask.at(100.0F, 1.0F), 1.0F);
		CHECK(mask.digest() != 0U);

		auto grown = mask.fitted(Vec3(-4.0F, 0.0F, -4.0F), Vec3(8.0F, 0.0F, 4.0F));
		if (!grown.has_value()) {
			FAIL("a widened mask exists");
			return;
		}
		CHECK(grown->counts()[0] > mask.counts()[0]);
		CHECK_EQ(grown->at(1.0F, 1.0F), 0.0F);
		CHECK_EQ(grown->at(3.0F, 1.0F), 1.0F);

		CHECK(mask.paint(Vec2(3.0F, 1.0F), 2.0F, 1.0F));
		CHECK(mask.clear());
		CHECK(!mask.clear());
		CHECK(!mask.paint(Vec2(1.0F), 0.0F, 1.0F));
		CHECK(!mask.paint(Vec2(1.0F), 2.0F, 0.0F));
	}

	TEST_CASE("solid_uses_the_coarsest_level_and_round_trips_through_entity_space") {
		MeshData mesh = cube();
		Level coarse;
		coarse.indices.assign(mesh.indices.begin(), mesh.indices.begin() + 6U);
		coarse.error = 0.3F;
		Level fine;
		fine.indices.assign(mesh.indices.begin(), mesh.indices.begin() + 18U);
		fine.error = 0.1F;
		mesh.levels = {fine, coarse};

		Transform local = Transform::IDENTITY;
		local.position = Vec3(3.0F, 1.0F, -2.0F);
		local.rotation = colby::core::detail::glam_quat_from_scaled_axis(Vec3(0.0F, 0.4F, 0.0F));
		local.scale = Vec3(0.5F, 2.0F, 0.5F);
		Strewing rule = Strewing::NONE;
		rule.strews = 1;
		rule.density = 1.0F;
		const Laid laid = lay_out(flat_square(2.0F), rule, local, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		REQUIRE(!laid.pieces.empty());
		const MeshData merged = solid(laid, mesh, local);
		CHECK_EQ(merged.vertices.size(), mesh.vertices.size() * laid.pieces.size());
		CHECK_EQ(merged.indices.size(), 6U * laid.pieces.size());
		for (std::size_t piece_index = 0; piece_index < laid.pieces.size(); ++piece_index) {
			const Mat4 placed = laid.pieces[piece_index].transform(local.scale).matrix();
			for (std::size_t offset = 0; offset < mesh.vertices.size(); ++offset) {
				const Vec3 there = colby::core::detail::glam_mat4_transform_point3(
					placed, Vec3(mesh.vertices[offset].position[0], mesh.vertices[offset].position[1],
								 mesh.vertices[offset].position[2]));
				const auto& flat = merged.vertices[(piece_index * mesh.vertices.size()) + offset].position;
				const Vec3 here =
					colby::core::detail::glam_mat4_transform_point3(local.matrix(), Vec3(flat[0], flat[1], flat[2]));
				CHECK(colby::core::detail::glam_length(there - here) < 1.0e-4F);
			}
		}

		Transform flattened = local;
		flattened.scale.y = 0.0F;
		CHECK(solid(laid, mesh, flattened).vertices.empty());
	}

	TEST_CASE("strewn_revisions_key_bits_and_solid_mesh_shape") {
		Strewn strewn;
		const Layout layout;
		strewn.put(2, layout);
		CHECK_EQ(strewn.revision(), 1U);
		CHECK(strewn.get(2) != nullptr);
		CHECK(strewn.take(2).has_value());
		CHECK_EQ(strewn.revision(), 2U);

		StrewKey key;
		StrewKey same = key;
		CHECK(key.same(same));
		same.local.position.x += 1.0F;
		CHECK(!key.same(same));
		same = key;
		same.rule.density = std::nanf("");
		key.rule.density = std::nanf("");
		CHECK(key.same(same));

		const MeshData ground = flat_ground();
		Strewing rule = Strewing::NONE;
		rule.density = 1.0F;
		const Laid laid = lay_out(ground, rule, Transform::IDENTITY, {Vec3(-0.5F), Vec3(0.5F)}, nullptr);
		const MeshData merged = solid(laid, ground, Transform::IDENTITY);
		CHECK(!merged.indices.empty());
		CHECK(merged.indices.size() == ground.indices.size() * laid.pieces.size());
		CHECK(merged.paint.empty());
		CHECK(merged.sheet[0] == 0U);
	}

	TEST_CASE("sparks_pool_bounds_owed_sweep_and_forget") {
		Sparks sparks;
		const EntityId owner = EntityId::at(0, 1);
		Spark spark;
		spark.life = 1.0F;
		spark.owner = owner;
		for (std::size_t index = 0; index < MAX_SPARKS; ++index) {
			CHECK(sparks.push(spark));
		}
		CHECK(!sparks.push(spark));
		CHECK_EQ(sparks.refused, 1U);
		sparks.set_owed(3, 0.5F);
		CHECK_EQ(sparks.owed(3), doctest::Approx(0.5F));
		sparks.clear();
		CHECK(sparks.is_empty());
		CHECK_EQ(sparks.owed(3), 0.0F);
		CHECK_EQ(sparks.refused, 0U);

		spark.life = 1.0F;
		CHECK(sparks.push(spark));
		spark.age = 2.0F;
		CHECK(sparks.push(spark));
		sparks.sweep([](EntityId) { return true; });
		CHECK_EQ(sparks.size(), 1U);
		sparks.forget(owner);
		CHECK(sparks.is_empty());
	}

} // namespace colby::core::abi
