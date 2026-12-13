#include "core/abi/mesh_file.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#ifndef COLBY_TEST_SOURCE_DIR
	#define COLBY_TEST_SOURCE_DIR "."
#endif

namespace colby::core::abi {

	namespace {

		[[nodiscard]] std::vector<std::byte> read_fixture() {
			const std::filesystem::path path =
				std::filesystem::path(COLBY_TEST_SOURCE_DIR) / "tests" / "golden" / "pyramid.cmesh";
			std::ifstream input(path, std::ios::binary);
			REQUIRE(input);
			input.seekg(0, std::ios::end);
			const std::streamoff length = input.tellg();
			REQUIRE(length > 0);
			std::vector<std::byte> bytes(static_cast<std::size_t>(length));
			input.seekg(0, std::ios::beg);
			input.read(reinterpret_cast<char*>(bytes.data()), length);
			REQUIRE(input);
			return bytes;
		}

		[[nodiscard]] std::vector<std::byte> corrupt(std::vector<std::byte> bytes, std::size_t offset,
													 std::byte value) {
			REQUIRE(offset < bytes.size());
			bytes.at(offset) = value;
			return bytes;
		}

		[[nodiscard]] bool fails(const std::vector<std::byte>& bytes, std::string_view text) {
			const auto file = MeshFile::from_bytes(bytes);
			if (file) {
				return false;
			}
			return file.error().message().contains(text);
		}

		constexpr std::size_t FILE_BYTES = 968;
		constexpr std::size_t SKIN_STRIDE_OFFSET = 64;
		constexpr std::size_t SKIN_COUNT_OFFSET = 68;
		constexpr std::size_t SKIN_OFFSET_OFFSET = 72;
		constexpr std::size_t LEVEL_STRIDE_OFFSET = 76;
		constexpr std::size_t LEVEL_COUNT_OFFSET = 80;
		constexpr std::size_t LEVEL_OFFSET_OFFSET = 84;
		constexpr std::size_t COARSE_COUNT_OFFSET = 88;
		constexpr std::size_t COARSE_OFFSET_OFFSET = 92;
		constexpr std::size_t PAINT_STRIDE_OFFSET = 96;
		constexpr std::size_t PAINT_COUNT_OFFSET = 100;
		constexpr std::size_t PAINT_OFFSET_OFFSET = 104;
		constexpr std::size_t SHEET_OFFSET = 108;

		void put_u32(std::vector<std::byte>& bytes, std::size_t offset, std::uint32_t value) {
			REQUIRE(offset + sizeof(value) <= bytes.size());
			std::memcpy(bytes.data() + offset, &value, sizeof(value));
		}

		void append_u32(std::vector<std::byte>& bytes, std::uint32_t value) {
			const auto* first = reinterpret_cast<const std::byte*>(&value);
			bytes.insert(bytes.end(), first, first + sizeof(value));
		}

		void append_f32(std::vector<std::byte>& bytes, float value) {
			const auto* first = reinterpret_cast<const std::byte*>(&value);
			bytes.insert(bytes.end(), first, first + sizeof(value));
		}

		[[nodiscard]] std::vector<std::byte> valid_skin_file() {
			std::vector<std::byte> bytes = read_fixture();
			put_u32(bytes, SKIN_STRIDE_OFFSET, 12);
			put_u32(bytes, SKIN_COUNT_OFFSET, 16);
			put_u32(bytes, SKIN_OFFSET_OFFSET, FILE_BYTES);
			for (std::size_t vertex = 0; vertex < 16; ++vertex) {
				append_u32(bytes, 0);
				append_u32(bytes, 0);
				bytes.push_back(std::byte{255});
				bytes.insert(bytes.end(), 3, std::byte{0});
			}
			return bytes;
		}

		[[nodiscard]] std::vector<std::byte> valid_level_file() {
			std::vector<std::byte> bytes = read_fixture();
			put_u32(bytes, LEVEL_STRIDE_OFFSET, 16);
			put_u32(bytes, LEVEL_COUNT_OFFSET, 1);
			put_u32(bytes, LEVEL_OFFSET_OFFSET, FILE_BYTES);
			put_u32(bytes, COARSE_COUNT_OFFSET, 3);
			put_u32(bytes, COARSE_OFFSET_OFFSET, FILE_BYTES + 16);
			append_u32(bytes, 0);
			append_u32(bytes, 3);
			append_f32(bytes, 0.5F);
			append_u32(bytes, 0);
			append_u32(bytes, 0);
			append_u32(bytes, 1);
			append_u32(bytes, 2);
			return bytes;
		}

		[[nodiscard]] std::vector<std::byte> valid_paint_file() {
			std::vector<std::byte> bytes = read_fixture();
			put_u32(bytes, PAINT_STRIDE_OFFSET, 16);
			put_u32(bytes, PAINT_COUNT_OFFSET, 16);
			put_u32(bytes, PAINT_OFFSET_OFFSET, FILE_BYTES);
			bytes.insert(bytes.end(), std::size_t{16} * 16, std::byte{0});
			return bytes;
		}

	} // namespace

	TEST_CASE("mesh_file_loads_the_golden_pyramid_bit_exactly") {
		const std::filesystem::path path =
			std::filesystem::path(COLBY_TEST_SOURCE_DIR) / "tests" / "golden" / "pyramid.cmesh";
		auto loaded = MeshFile::open(path);
		REQUIRE(loaded);

		CHECK_EQ(loaded->header().vertex_count, 16U);
		CHECK_EQ(loaded->header().index_count, 18U);
		CHECK_EQ(loaded->vertices().size(), 16U);
		CHECK_EQ(loaded->indices().size(), 18U);
		CHECK(loaded->skin().empty());
		CHECK(loaded->levels().empty());
		CHECK(loaded->coarse().empty());
		CHECK(loaded->paint().empty());
		CHECK(loaded->sheet() == std::array<std::uint32_t, 2>{0U, 0U});

		const auto [low, high] = loaded->bounds();
		CHECK_EQ(std::bit_cast<std::uint32_t>(low.x), 0xBF800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(low.y), 0xBF000000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(low.z), 0xBF800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(high.x), 0x3F800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(high.y), 0x3F800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(high.z), 0x3F800000U);

		const MeshVertex& first = loaded->vertices()[0];
		CHECK_EQ(std::bit_cast<std::uint32_t>(first.position[0]), 0xBF800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(first.position[1]), 0xBF000000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(first.position[2]), 0xBF800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(first.normal[1]), 0xBF800000U);

		const MeshVertex& side = loaded->vertices()[4];
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.position[0]), 0x3F800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.position[1]), 0xBF000000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.position[2]), 0xBF800000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.normal[0]), 0x00000000U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.normal[1]), 0x3F0E00D5U);
		CHECK_EQ(std::bit_cast<std::uint32_t>(side.normal[2]), 0xBF550140U);

		constexpr std::array<std::uint32_t, 18> expected_indices{
			0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
		};
		for (std::size_t at = 0; at < expected_indices.size(); ++at) {
			CHECK_EQ(loaded->indices()[at], expected_indices.at(at));
		}

		const MeshData mesh = loaded->to_mesh_data();
		CHECK(mesh.vertices == std::vector<MeshVertex>(loaded->vertices().begin(), loaded->vertices().end()));
		CHECK(mesh.indices == std::vector<std::uint32_t>(loaded->indices().begin(), loaded->indices().end()));
		CHECK(mesh.indices_are_in_range());
	}

	TEST_CASE("mesh_file_refuses_corrupt_headers_and_blocks") {
		const std::vector<std::byte> valid = read_fixture();
		CHECK(fails(std::vector<std::byte>(valid.begin(), valid.begin() + 100), "too short"));
		CHECK(fails(corrupt(valid, 0, std::byte{'X'}), "not a colby mesh"));
		CHECK(fails(corrupt(valid, 8, std::byte{7}), "asset format version"));
		CHECK(fails(corrupt(valid, 16, std::byte{47}), "vertices"));
		CHECK(fails(corrupt(valid, 28, std::byte{17}), "indices"));
		CHECK(fails(corrupt(valid, 28, std::byte{1}), "whole number of triangles"));
		CHECK(fails(corrupt(valid, 36, std::byte{2}), "four-aligned"));
		CHECK(fails(corrupt(valid, 120, std::byte{1}), "spare words"));

		const std::vector<std::byte> truncated(valid.begin(), valid.end() - 1);
		CHECK(fails(truncated, "ending at"));

		std::vector<std::byte> bad_index = valid;
		constexpr std::size_t first_index = 896;
		constexpr std::uint32_t past = 16;
		std::memcpy(bad_index.data() + first_index, &past, sizeof(past));
		CHECK(fails(bad_index, "against only 16 vertices"));
	}

	TEST_CASE("mesh_file_loads_optional_skin_level_and_paint_blocks") {
		const auto skin_file = MeshFile::from_bytes(valid_skin_file());
		REQUIRE(skin_file);
		CHECK_EQ(skin_file->skin().size(), 16U);
		CHECK(skin_file->skin()[0].is_sound());

		const auto level_file = MeshFile::from_bytes(valid_level_file());
		REQUIRE(level_file);
		CHECK_EQ(level_file->levels().size(), 1U);
		CHECK_EQ(level_file->coarse().size(), 3U);
		CHECK_EQ(level_file->levels()[0].first, 0U);
		CHECK_EQ(level_file->levels()[0].count, 3U);
		CHECK_EQ(level_file->levels()[0].error, 0.5F);
		const MeshData with_level = level_file->to_mesh_data();
		REQUIRE_EQ(with_level.levels.size(), 1U);
		CHECK(with_level.levels[0].indices == std::vector<std::uint32_t>{0U, 1U, 2U});

		const auto paint_file = MeshFile::from_bytes(valid_paint_file());
		REQUIRE(paint_file);
		CHECK_EQ(paint_file->paint().size(), 16U);
	}

	TEST_CASE("mesh_file_refuses_malformed_skin_blocks") {
		std::vector<std::byte> count_mismatch = valid_skin_file();
		put_u32(count_mismatch, SKIN_COUNT_OFFSET, 15);
		CHECK(fails(count_mismatch, "skinned all the way through"));

		std::vector<std::byte> absent_with_offset = valid_skin_file();
		put_u32(absent_with_offset, SKIN_STRIDE_OFFSET, 0);
		put_u32(absent_with_offset, SKIN_COUNT_OFFSET, 0);
		CHECK(fails(absent_with_offset, "then says it has no entries"));

		std::vector<std::byte> wrong_stride = valid_skin_file();
		put_u32(wrong_stride, SKIN_STRIDE_OFFSET, 11);
		CHECK(fails(wrong_stride, "skin entries"));

		std::vector<std::byte> bad_alignment = valid_skin_file();
		put_u32(bad_alignment, SKIN_OFFSET_OFFSET, FILE_BYTES + 2);
		bad_alignment.insert(bad_alignment.end(), 2, std::byte{0});
		CHECK(fails(bad_alignment, "four-aligned"));

		std::vector<std::byte> out_of_bounds = valid_skin_file();
		put_u32(out_of_bounds, SKIN_OFFSET_OFFSET, static_cast<std::uint32_t>(out_of_bounds.size() - 4));
		CHECK(fails(out_of_bounds, "ending at"));

		std::vector<std::byte> bad_weights = valid_skin_file();
		bad_weights[FILE_BYTES + 8] = std::byte{254};
		CHECK(fails(bad_weights, "bone weights add up"));

		std::vector<std::byte> bad_bone = valid_skin_file();
		bad_bone[FILE_BYTES + 1] = std::byte{1};
		CHECK(fails(bad_bone, "naming a bone past"));
	}

	TEST_CASE("mesh_file_refuses_malformed_level_blocks") {
		std::vector<std::byte> too_many = valid_level_file();
		put_u32(too_many, LEVEL_COUNT_OFFSET, MAX_LEVELS + 1);
		too_many.insert(too_many.end(), MAX_LEVELS * 16U, std::byte{0});
		CHECK(fails(too_many, "carries at most"));

		std::vector<std::byte> absent_with_offsets = valid_level_file();
		put_u32(absent_with_offsets, LEVEL_STRIDE_OFFSET, 0);
		put_u32(absent_with_offsets, LEVEL_COUNT_OFFSET, 0);
		put_u32(absent_with_offsets, COARSE_COUNT_OFFSET, 0);
		put_u32(absent_with_offsets, COARSE_OFFSET_OFFSET, 0);
		CHECK(fails(absent_with_offsets, "no levels"));

		std::vector<std::byte> wrong_stride = valid_level_file();
		put_u32(wrong_stride, LEVEL_STRIDE_OFFSET, 15);
		CHECK(fails(wrong_stride, "level records"));

		std::vector<std::byte> bad_alignment = valid_level_file();
		put_u32(bad_alignment, LEVEL_OFFSET_OFFSET, FILE_BYTES + 2);
		CHECK(fails(bad_alignment, "four-aligned"));

		std::vector<std::byte> truncated(valid_level_file());
		truncated.pop_back();
		CHECK(fails(truncated, "ending at"));

		std::vector<std::byte> wrong_first = valid_level_file();
		put_u32(wrong_first, FILE_BYTES, 1);
		CHECK(fails(wrong_first, "starts at index"));

		std::vector<std::byte> empty_level = valid_level_file();
		put_u32(empty_level, FILE_BYTES + 4, 0);
		CHECK(fails(empty_level, "whole number of triangles"));

		std::vector<std::byte> partial_triangle = valid_level_file();
		put_u32(partial_triangle, FILE_BYTES + 4, 4);
		CHECK(fails(partial_triangle, "whole number of triangles"));

		std::vector<std::byte> not_thinner = valid_level_file();
		put_u32(not_thinner, FILE_BYTES + 4, 18);
		CHECK(fails(not_thinner, "thinner and no nearer"));

		std::vector<std::byte> backwards_error = valid_level_file();
		put_u32(backwards_error, FILE_BYTES + 8, 0xBF800000U);
		CHECK(fails(backwards_error, "thinner and no nearer"));

		std::vector<std::byte> spare = valid_level_file();
		put_u32(spare, FILE_BYTES + 12, 1);
		CHECK(fails(spare, "spare word"));

		std::vector<std::byte> coarse_mismatch = valid_level_file();
		put_u32(coarse_mismatch, COARSE_COUNT_OFFSET, 4);
		coarse_mismatch.insert(coarse_mismatch.end(), 4, std::byte{0});
		CHECK(fails(coarse_mismatch, "between them and a run"));

		std::vector<std::byte> bad_coarse_index = valid_level_file();
		put_u32(bad_coarse_index, FILE_BYTES + 16, 16);
		CHECK(fails(bad_coarse_index, "level index"));
	}

	TEST_CASE("mesh_file_refuses_malformed_paint_and_sheet_blocks") {
		std::vector<std::byte> count_mismatch = valid_paint_file();
		put_u32(count_mismatch, PAINT_COUNT_OFFSET, 15);
		CHECK(fails(count_mismatch, "painted all the way through"));

		std::vector<std::byte> absent_with_offset = valid_paint_file();
		put_u32(absent_with_offset, PAINT_STRIDE_OFFSET, 0);
		put_u32(absent_with_offset, PAINT_COUNT_OFFSET, 0);
		CHECK(fails(absent_with_offset, "then says it has no entries"));

		std::vector<std::byte> wrong_stride = valid_paint_file();
		put_u32(wrong_stride, PAINT_STRIDE_OFFSET, 15);
		CHECK(fails(wrong_stride, "paint entries"));

		std::vector<std::byte> bad_alignment = valid_paint_file();
		put_u32(bad_alignment, PAINT_OFFSET_OFFSET, FILE_BYTES + 2);
		bad_alignment.insert(bad_alignment.end(), 2, std::byte{0});
		CHECK(fails(bad_alignment, "four-aligned"));

		std::vector<std::byte> truncated(valid_paint_file());
		truncated.pop_back();
		CHECK(fails(truncated, "ending at"));

		std::vector<std::byte> one_sided = valid_paint_file();
		put_u32(one_sided, SHEET_OFFSET, 4);
		put_u32(one_sided, SHEET_OFFSET + 4, 0);
		CHECK(fails(one_sided, "one side"));

		std::vector<std::byte> sheet_without_paint = read_fixture();
		put_u32(sheet_without_paint, SHEET_OFFSET, 4);
		put_u32(sheet_without_paint, SHEET_OFFSET + 4, 4);
		CHECK(fails(sheet_without_paint, "no paint block"));
	}

} // namespace colby::core::abi
