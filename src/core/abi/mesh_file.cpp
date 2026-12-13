#include "core/abi/mesh_file.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <system_error>
#include <type_traits>

namespace colby::core::abi {

	namespace {

		constexpr std::uint32_t KNOWN_FLAGS = MESH_FILE_GUIDED;
		constexpr std::size_t FORMAT_MAX_BONES = 256;

		[[nodiscard]] constexpr std::uint32_t stride_u32(std::size_t bytes) {
			return bytes > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(bytes);
		}

		struct BlockSpan {
			std::uint64_t begin = 0;
			std::uint64_t end = 0;
		};

		[[nodiscard]] constexpr BlockSpan span_of(std::uint32_t offset, std::uint32_t count, std::size_t stride) {
			const std::uint64_t begin = offset;
			const std::uint64_t bytes = static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(stride);
			return {.begin = begin, .end = begin + bytes};
		}

		[[nodiscard]] Error invalid(std::string_view reason) {
			return Error::asset(std::string(reason));
		}

		[[nodiscard]] Result<> check_strides(const MeshFileHeader& header) {
			if (header.vertex_stride != stride_u32(sizeof(MeshVertex))) {
				return std::unexpected(invalid(std::format("has {}-byte vertices, and this build reads {}-byte ones",
														   header.vertex_stride, sizeof(MeshVertex))));
			}
			if (header.index_stride != stride_u32(sizeof(std::uint32_t))) {
				return std::unexpected(invalid(std::format("has {}-byte indices, and this build reads {}-byte ones",
														   header.index_stride, sizeof(std::uint32_t))));
			}
			if (header.index_count % 3 != 0) {
				return std::unexpected(invalid(
					std::format("has {} indices, which is not a whole number of triangles", header.index_count)));
			}

			const std::uint32_t skin_stride = header.skin_count == 0 ? 0U : stride_u32(sizeof(SkinVertex));
			if (header.skin_stride != skin_stride) {
				return std::unexpected(invalid(std::format(
					"has {}-byte skin entries, and this build reads {}-byte ones", header.skin_stride, skin_stride)));
			}

			const std::uint32_t level_stride = header.level_count == 0 ? 0U : stride_u32(sizeof(MeshFileLevel));
			if (header.level_stride != level_stride) {
				return std::unexpected(
					invalid(std::format("has {}-byte level records, and this build reads {}-byte ones",
										header.level_stride, level_stride)));
			}

			const std::uint32_t paint_stride = header.paint_count == 0 ? 0U : stride_u32(sizeof(PaintVertex));
			if (header.paint_stride != paint_stride) {
				return std::unexpected(
					invalid(std::format("has {}-byte paint entries, and this build reads {}-byte ones",
										header.paint_stride, paint_stride)));
			}

			return {};
		}

		[[nodiscard]] Result<> check_one_block(std::string_view name, std::uint32_t offset, std::uint32_t count,
											   std::size_t stride, std::uint64_t length) {
			const BlockSpan span = span_of(offset, count, stride);
			if (span.end < span.begin) {
				return std::unexpected(invalid(std::format("declares a {} block that overflows its offsets", name)));
			}
			if (span.end > length) {
				return std::unexpected(invalid(
					std::format("declares a {} block ending at {} in a file {} bytes long", name, span.end, length)));
			}
			if (offset % 4 != 0) {
				return std::unexpected(
					invalid(std::format("puts its {} block at {}, which is not four-aligned", name, offset)));
			}

			return {};
		}

		[[nodiscard]] Result<> check_blocks(const MeshFileHeader& header, std::uint64_t length) {
			if (const auto result =
					check_one_block("vertex", header.vertex_offset, header.vertex_count, sizeof(MeshVertex), length);
				!result) {
				return result;
			}
			if (const auto result =
					check_one_block("index", header.index_offset, header.index_count, sizeof(std::uint32_t), length);
				!result) {
				return result;
			}
			if (const auto result =
					check_one_block("skin", header.skin_offset, header.skin_count, sizeof(SkinVertex), length);
				!result) {
				return result;
			}
			if (const auto result =
					check_one_block("level", header.level_offset, header.level_count, sizeof(MeshFileLevel), length);
				!result) {
				return result;
			}
			if (const auto result = check_one_block("coarse index", header.coarse_offset, header.coarse_count,
													sizeof(std::uint32_t), length);
				!result) {
				return result;
			}
			if (const auto result =
					check_one_block("paint", header.paint_offset, header.paint_count, sizeof(PaintVertex), length);
				!result) {
				return result;
			}

			return {};
		}

		template <class T>
		[[nodiscard]] std::vector<T> read_block(const std::vector<std::byte>& bytes, std::uint32_t offset,
												std::uint32_t count) {
			static_assert(std::is_trivially_copyable_v<T>);
			const auto begin = static_cast<std::size_t>(offset);
			const auto length = static_cast<std::size_t>(count) * sizeof(T);
			std::vector<T> out(count);
			if (begin + length <= bytes.size() && length != 0) {
				std::memcpy(out.data(), bytes.data() + begin, length);
			}
			return out;
		}

		template <class T>
		void copy_block(const std::vector<std::byte>& bytes, std::uint32_t offset, std::uint32_t count,
						std::vector<T>& out) {
			const auto begin = static_cast<std::size_t>(offset);
			const auto length = static_cast<std::size_t>(count) * sizeof(T);
			out.resize(count);
			if (length != 0) {
				std::memcpy(out.data(), bytes.data() + begin, length);
			}
		}

		[[nodiscard]] Result<> check_indices(const std::vector<std::byte>& bytes, const MeshFileHeader& header) {
			const auto indices = read_block<std::uint32_t>(bytes, header.index_offset, header.index_count);
			if (indices.size() != header.index_count) {
				return std::unexpected(invalid("has an index block that cannot be read in place"));
			}
			if (read_block<MeshVertex>(bytes, header.vertex_offset, header.vertex_count).size() !=
				header.vertex_count) {
				return std::unexpected(invalid("has a vertex block that cannot be read in place"));
			}

			for (const std::uint32_t index : indices) {
				if (index >= header.vertex_count) {
					return std::unexpected(invalid(
						std::format("has an index of {} against only {} vertices", index, header.vertex_count)));
				}
			}

			return {};
		}

		[[nodiscard]] Result<> check_skin(const std::vector<std::byte>& bytes, const MeshFileHeader& header) {
			if (header.skin_count == 0) {
				if (header.skin_offset != 0) {
					return std::unexpected(invalid(std::format(
						"says its skin block is at {} and then says it has no entries", header.skin_offset)));
				}
				return {};
			}
			if (header.skin_count != header.vertex_count) {
				return std::unexpected(invalid(std::format(
					"has {} skin entries against {} vertices, and a mesh is either skinned all the way through or "
					"not at all",
					header.skin_count, header.vertex_count)));
			}

			const auto skin = read_block<SkinVertex>(bytes, header.skin_offset, header.skin_count);
			if (skin.size() != header.skin_count) {
				return std::unexpected(invalid("has a skin block that cannot be read in place"));
			}
			for (std::size_t at = 0; at < skin.size(); ++at) {
				if (!skin[at].is_sound()) {
					return std::unexpected(
						invalid(std::format("has a vertex at {} whose bone weights add up to {} rather than {}", at,
											skin[at].total(), SkinVertex::WHOLE)));
				}
				if (!skin[at].bones_below(FORMAT_MAX_BONES)) {
					return std::unexpected(invalid(std::format(
						"has a vertex at {} naming a bone past the {} a skeleton may hold", at, FORMAT_MAX_BONES)));
				}
			}

			return {};
		}

		[[nodiscard]] Result<> check_levels(const std::vector<std::byte>& bytes, const MeshFileHeader& header) {
			if (header.level_count == 0) {
				if (header.level_offset != 0 || header.coarse_count != 0 || header.coarse_offset != 0) {
					return std::unexpected(
						invalid("says it has no levels and then says where their records or indices are"));
				}
				return {};
			}
			if (header.level_count > MAX_LEVELS) {
				return std::unexpected(invalid(
					std::format("has {} levels, and a mesh carries at most {}", header.level_count, MAX_LEVELS)));
			}

			const auto records = read_block<MeshFileLevel>(bytes, header.level_offset, header.level_count);
			const auto coarse = read_block<std::uint32_t>(bytes, header.coarse_offset, header.coarse_count);
			if (records.size() != header.level_count) {
				return std::unexpected(invalid("has level records that cannot be read in place"));
			}
			if (coarse.size() != header.coarse_count) {
				return std::unexpected(invalid("has level indices that cannot be read in place"));
			}

			std::uint32_t before_indices = header.index_count;
			float before_error = 0.0F;
			std::uint32_t first = 0;
			for (std::size_t at = 0; at < records.size(); ++at) {
				const MeshFileLevel& record = records[at];
				if (record.spare != 0) {
					return std::unexpected(
						invalid(std::format("puts 0x{:08x} in level {}'s spare word", record.spare, at)));
				}
				if (record.first != first) {
					return std::unexpected(invalid(std::format(
						"says level {} starts at index {} of its run, where the level before it stopped at {}", at,
						record.first, first)));
				}
				if (record.count == 0 || record.count % 3 != 0) {
					return std::unexpected(invalid(std::format(
						"has {} indices in level {}, which is not a whole number of triangles", record.count, at)));
				}
				if (record.count >= before_indices || !std::isfinite(record.error) || record.error < before_error) {
					return std::unexpected(invalid(std::format(
						"has a level {} of {} indices standing {} from the mesh, after one of {} standing {}: each "
						"level has to be thinner and no nearer",
						at, record.count, record.error, before_indices, before_error)));
				}

				first += record.count;
				before_indices = record.count;
				before_error = record.error;
			}

			if (first != header.coarse_count) {
				return std::unexpected(invalid(std::format("has levels holding {} indices between them and a run of {}",
														   first, header.coarse_count)));
			}
			for (const std::uint32_t index : coarse) {
				if (index >= header.vertex_count) {
					return std::unexpected(invalid(
						std::format("has a level index of {} against only {} vertices", index, header.vertex_count)));
				}
			}

			return {};
		}

		[[nodiscard]] Result<> check_paint(const MeshFileHeader& header) {
			for (const std::uint32_t word : header.spare) {
				if (word != 0) {
					return std::unexpected(
						invalid(std::format("puts 0x{:08x} in one of the header's spare words", word)));
				}
			}

			if (header.paint_count == 0) {
				if (header.paint_offset != 0) {
					return std::unexpected(invalid(std::format(
						"says its paint block is at {} and then says it has no entries", header.paint_offset)));
				}
				return {};
			}
			if (header.paint_count != header.vertex_count) {
				return std::unexpected(invalid(std::format(
					"has {} paint entries against {} vertices, and a mesh is either painted all the way through or "
					"not at all",
					header.paint_count, header.vertex_count)));
			}

			return {};
		}

		[[nodiscard]] Result<> check_sheet(const MeshFileHeader& header) {
			const bool empty = header.sheet[0] == 0 && header.sheet[1] == 0;
			if (empty) {
				return {};
			}
			if (header.sheet[0] == 0 || header.sheet[1] == 0) {
				return std::unexpected(invalid(
					std::format("says its second set was laid out on a sheet of {} by {} texels, which has one side",
								header.sheet[0], header.sheet[1])));
			}
			if (header.paint_count == 0) {
				return std::unexpected(invalid(std::format(
					"says its second set was laid out on a sheet of {} by {} texels, and has no paint block to hold "
					"the set",
					header.sheet[0], header.sheet[1])));
			}

			return {};
		}

		[[nodiscard]] Result<MeshFileHeader> check(const std::vector<std::byte>& bytes) {
			if (bytes.size() < MESH_FILE_HEADER_BYTES) {
				return std::unexpected(invalid(std::format("only {} bytes long, too short to hold a {}-byte header",
														   bytes.size(), MESH_FILE_HEADER_BYTES)));
			}

			MeshFileHeader header{};
			static_assert(std::is_trivially_copyable_v<MeshFileHeader>);
			std::memcpy(&header, bytes.data(), sizeof(header));

			if (!std::equal(header.magic.begin(), header.magic.end(), MESH_FILE_MAGIC.begin())) {
				return std::unexpected(invalid("not a colby mesh: expected COLBYMSH at the start"));
			}
			if (header.version != MESH_FILE_FORMAT_VERSION) {
				return std::unexpected(invalid(std::format(
					"written by asset format version {}, and this build reads version {}; run the asset compiler "
					"again to recompile it",
					header.version, MESH_FILE_FORMAT_VERSION)));
			}
			if ((header.flags & ~KNOWN_FLAGS) != 0) {
				return std::unexpected(invalid(std::format(
					"sets flag bits 0x{:08x} that this build does not know about", header.flags & ~KNOWN_FLAGS)));
			}

			for (const auto& result : {
					 check_strides(header),
					 check_blocks(header, bytes.size()),
					 check_indices(bytes, header),
					 check_skin(bytes, header),
					 check_levels(bytes, header),
					 check_paint(header),
					 check_sheet(header),
				 }) {
				if (!result) {
					return std::unexpected(result.error());
				}
			}

			return header;
		}

		[[nodiscard]] Result<std::vector<std::byte>> read_bytes(const std::filesystem::path& path) {
			std::ifstream input(path, std::ios::binary);
			if (!input) {
				return std::unexpected(Error::asset(std::format("{}: opening the file failed", path.string())));
			}
			input.seekg(0, std::ios::end);
			const std::streamoff end = input.tellg();
			if (end < 0) {
				return std::unexpected(Error::asset(std::format("{}: measuring the file failed", path.string())));
			}
			input.seekg(0, std::ios::beg);

			std::vector<std::byte> bytes(static_cast<std::size_t>(end));
			if (end != 0) {
				input.read(reinterpret_cast<char*>(bytes.data()), end);
			}
			if (!input) {
				return std::unexpected(Error::asset(std::format("{}: reading the file failed", path.string())));
			}

			return bytes;
		}

	} // namespace

	MeshFile MeshFile::unpack(const MeshFileHeader& header, const std::vector<std::byte>& bytes) {
		MeshFile file;
		file.header_ = header;
		copy_block(bytes, header.vertex_offset, header.vertex_count, file.vertices_);
		copy_block(bytes, header.index_offset, header.index_count, file.indices_);
		copy_block(bytes, header.skin_offset, header.skin_count, file.skin_);
		copy_block(bytes, header.level_offset, header.level_count, file.levels_);
		copy_block(bytes, header.coarse_offset, header.coarse_count, file.coarse_);
		copy_block(bytes, header.paint_offset, header.paint_count, file.paint_);
		return file;
	}

	Result<MeshFile> MeshFile::open(const std::filesystem::path& path) {
		auto bytes = read_bytes(path);
		if (!bytes) {
			return std::unexpected(bytes.error());
		}

		auto checked = check(*bytes);
		if (!checked) {
			return std::unexpected(Error::asset(std::format("{}: {}", path.string(), checked.error().message())));
		}

		return unpack(*checked, *bytes);
	}

	Result<MeshFile> MeshFile::from_bytes(const std::vector<std::byte>& bytes) {
		auto checked = check(bytes);
		if (!checked) {
			return std::unexpected(checked.error());
		}

		return unpack(*checked, bytes);
	}

	const MeshFileHeader& MeshFile::header() const {
		return header_;
	}

	std::span<const MeshVertex> MeshFile::vertices() const {
		return vertices_;
	}

	std::span<const std::uint32_t> MeshFile::indices() const {
		return indices_;
	}

	std::span<const SkinVertex> MeshFile::skin() const {
		return skin_;
	}

	std::span<const MeshFileLevel> MeshFile::levels() const {
		return levels_;
	}

	std::span<const std::uint32_t> MeshFile::coarse() const {
		return coarse_;
	}

	std::span<const PaintVertex> MeshFile::paint() const {
		return paint_;
	}

	std::array<std::uint32_t, 2> MeshFile::sheet() const {
		return header_.sheet;
	}

	std::pair<Vec3, Vec3> MeshFile::bounds() const {
		return {Vec3(header_.bounds_min[0], header_.bounds_min[1], header_.bounds_min[2]),
				Vec3(header_.bounds_max[0], header_.bounds_max[1], header_.bounds_max[2])};
	}

	MeshData MeshFile::to_mesh_data() const {
		MeshData mesh;
		mesh.vertices.assign(vertices_.begin(), vertices_.end());
		mesh.indices.assign(indices_.begin(), indices_.end());
		mesh.skin.assign(skin_.begin(), skin_.end());
		mesh.levels.reserve(levels_.size());
		for (const MeshFileLevel& level : levels_) {
			Level held;
			const auto first = static_cast<std::size_t>(level.first);
			const auto count = static_cast<std::size_t>(level.count);
			if (first + count <= coarse_.size()) {
				held.indices.assign(coarse_.begin() + static_cast<std::ptrdiff_t>(first),
									coarse_.begin() + static_cast<std::ptrdiff_t>(first + count));
			}
			held.error = level.error;
			mesh.levels.push_back(std::move(held));
		}
		mesh.paint.assign(paint_.begin(), paint_.end());
		mesh.sheet = header_.sheet;
		return mesh;
	}

} // namespace colby::core::abi
