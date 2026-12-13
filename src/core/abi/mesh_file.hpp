#pragma once

// the runtime half of `.cmesh`: validation of the fixed header and typed,
// owned access to the blocks that follow it.
//
// rust keeps one aligned byte buffer and borrows Pod slices out of it. c++
// cannot express that slice provenance safely without carrying the aligned
// allocation type through the public api, so this port copies the checked
// blocks once into typed vectors and lends spans of those. `to_mesh_data`
// remains the second, registry-owning copy exactly as in rust.

#include "core/abi/mesh.hpp"
#include "core/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	/// the eight bytes every `.cmesh` starts with.
	inline constexpr std::array<std::byte, 8> MESH_FILE_MAGIC{
		std::byte{'C'}, std::byte{'O'}, std::byte{'L'}, std::byte{'B'},
		std::byte{'Y'}, std::byte{'M'}, std::byte{'S'}, std::byte{'H'},
	};

	/// the revision of the `.cmesh` layout this build reads.
	inline constexpr std::uint32_t MESH_FILE_FORMAT_VERSION = 8;

	/// the extension a compiled mesh is written with.
	inline constexpr std::string_view MESH_FILE_EXTENSION{"cmesh"};

	/// [`MeshHeader::flags`]: a sidecar beside the source was read into this.
	inline constexpr std::uint32_t MESH_FILE_GUIDED = 1U << 0U;

	/// how big [`MeshHeader`] is, and where the vertex block canonically starts.
	inline constexpr std::size_t MESH_FILE_HEADER_BYTES = 128;

	/// the fixed head of a `.cmesh`, byte for byte as the asset format stores it.
	struct MeshFileHeader {
		/// [`MESH_FILE_MAGIC`]. anything else is not one of these files.
		std::array<std::byte, 8> magic{};

		/// [`MESH_FILE_FORMAT_VERSION`] at the time the file was written.
		std::uint32_t version = 0;

		/// what was true of this file when it was written, one bit each.
		std::uint32_t flags = 0;

		/// bytes per vertex. must be `sizeof(MeshVertex)`.
		std::uint32_t vertex_stride = 0;

		/// bytes per index. must be four.
		std::uint32_t index_stride = 0;

		/// how many vertices the vertex block holds.
		std::uint32_t vertex_count = 0;

		/// how many indices the index block holds. always a multiple of three.
		std::uint32_t index_count = 0;

		/// where the vertex block starts, in bytes from the start of the file.
		std::uint32_t vertex_offset = 0;

		/// where the index block starts, in bytes from the start of the file.
		std::uint32_t index_offset = 0;

		/// the low corner of the mesh's axis-aligned bounding box.
		std::array<float, 3> bounds_min{};

		/// the high corner of the same box.
		std::array<float, 3> bounds_max{};

		/// bytes per skin entry, or zero when there is no skin block.
		std::uint32_t skin_stride = 0;

		/// either zero or `vertex_count`; the only thing saying whether the block is here.
		std::uint32_t skin_count = 0;

		/// where the skin block starts, or zero when there is none.
		std::uint32_t skin_offset = 0;

		/// bytes per level record, or zero when there are no levels.
		std::uint32_t level_stride = 0;

		/// how many coarser levels the mesh carries, from none to [`MAX_LEVELS`].
		std::uint32_t level_count = 0;

		/// where the level records start, or zero when there are none.
		std::uint32_t level_offset = 0;

		/// how many indices every level holds, added together.
		std::uint32_t coarse_count = 0;

		/// where those indices start, or zero when there are none.
		std::uint32_t coarse_offset = 0;

		/// bytes per paint entry, or zero when nobody painted the mesh.
		std::uint32_t paint_stride = 0;

		/// either zero or `vertex_count`; the only thing saying whether the block is here.
		std::uint32_t paint_count = 0;

		/// where the paint block starts, or zero when there is none.
		std::uint32_t paint_offset = 0;

		/// how many texels across and down the second set was laid out for, or zero and zero.
		std::array<std::uint32_t, 2> sheet{};

		/// nothing yet; a reader refuses a file that puts something here.
		std::array<std::uint32_t, 3> spare{};
	};

	static_assert(sizeof(MeshFileHeader) == MESH_FILE_HEADER_BYTES);
	static_assert(alignof(MeshFileHeader) == 4);
	static_assert(offsetof(MeshFileHeader, bounds_min) == 40);
	static_assert(offsetof(MeshFileHeader, skin_stride) == 64);
	static_assert(offsetof(MeshFileHeader, sheet) == 108);

	/// one coarser level, as the file holds it.
	struct MeshFileLevel {
		/// where the level's indices start in the coarse block, counted in indices.
		std::uint32_t first = 0;

		/// how many indices the level draws. always a multiple of three.
		std::uint32_t count = 0;

		/// how far the level may stand from the mesh itself, in the mesh's units.
		float error = 0.0F;

		/// nothing yet; a reader refuses a record that puts something here.
		std::uint32_t spare = 0;
	};

	static_assert(sizeof(MeshFileLevel) == 16);
	static_assert(alignof(MeshFileLevel) == 4);

	/// a `.cmesh` read, checked, and copied into typed blocks.
	class COLBY_CORE_API MeshFile {
	public:
		/// reads and checks a compiled mesh.
		///
		/// @param path - the `.cmesh` to read
		/// @return the file, or an asset error naming the path and the first inconsistency
		[[nodiscard]] static Result<MeshFile> open(const std::filesystem::path& path);

		/// checks bytes already in memory.
		///
		/// @param bytes - the whole file
		/// @return the file, or an asset error naming the first inconsistency
		[[nodiscard]] static Result<MeshFile> from_bytes(const std::vector<std::byte>& bytes);

		/// the header, as it was read.
		[[nodiscard]] const MeshFileHeader& header() const;

		/// the vertex block.
		[[nodiscard]] std::span<const MeshVertex> vertices() const;

		/// the index block.
		[[nodiscard]] std::span<const std::uint32_t> indices() const;

		/// the skin block; empty for a mesh nothing moves.
		[[nodiscard]] std::span<const SkinVertex> skin() const;

		/// the level records; empty for a mesh only ever drawn whole.
		[[nodiscard]] std::span<const MeshFileLevel> levels() const;

		/// every level's indices back to back.
		[[nodiscard]] std::span<const std::uint32_t> coarse() const;

		/// the paint block; empty for a mesh nobody painted.
		[[nodiscard]] std::span<const PaintVertex> paint() const;

		/// how many texels across and down the second set was laid out for.
		[[nodiscard]] std::array<std::uint32_t, 2> sheet() const;

		/// the bounding box the compiler measured.
		[[nodiscard]] std::pair<Vec3, Vec3> bounds() const;

		/// copies the blocks into an owned mesh.
		[[nodiscard]] MeshData to_mesh_data() const;

	private:
		/// copies checked blocks into typed ownership.
		static MeshFile unpack(const MeshFileHeader& header, const std::vector<std::byte>& bytes);

		MeshFileHeader header_{};
		std::vector<MeshVertex> vertices_;
		std::vector<std::uint32_t> indices_;
		std::vector<SkinVertex> skin_;
		std::vector<MeshFileLevel> levels_;
		std::vector<std::uint32_t> coarse_;
		std::vector<PaintVertex> paint_;
	};

} // namespace colby::core::abi
