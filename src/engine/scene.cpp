#include "engine/scene.hpp"

#include "core/half.hpp"
#include "core/log.hpp"
#include "engine/brdf.hpp"
#include "engine/decal.hpp"
#include "engine/detail.hpp"
#include "engine/gpu.hpp"
#include "engine/post.hpp"
#include "engine/shader.hpp"
#include "engine/shadow.hpp"
#include "engine/vma_raii.hpp"
#include "engine/vulkan_util.hpp"

#include <vk_mem_alloc.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace colby::engine {
	namespace {
		using core::Mat4;
		using core::Result;
		using core::Vec3;
		using core::Vec4;
		using core::abi::Blend;
		using core::abi::Light;
		using core::abi::LightKind;
		using core::abi::Material;
		using core::abi::MaterialId;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::PaintVertex;
		using core::abi::PoseId;
		using core::abi::Texel;
		using core::abi::TextureData;
		using core::abi::TextureId;
		using core::abi::Wrap;

		constexpr std::uint32_t CASCADES = 4;
		constexpr std::uint32_t LOCAL_TILES = 16;
		constexpr std::uint32_t MAX_LAMPS = 32;
		constexpr std::uint32_t MAX_DECALS = 32;
		constexpr std::uint32_t FINISH_UNLIT = 1;
		constexpr std::uint32_t FINISH_OCCLUSION_UV2 = 2;
		constexpr std::uint32_t FINISH_GLOW_UV2 = 4;
		constexpr float CULL_SLACK = 1.0e-4F;
		constexpr std::array<std::uint32_t, 4> NO_JOINTS{0, 0, 0, 0};
		constexpr std::size_t JOINT_MATRICES = core::abi::MAX_POSES * core::abi::MAX_BONES;
		constexpr std::size_t JOINT_BYTES = JOINT_MATRICES * 64U;
		constexpr std::uint32_t COVER_TILE = 8;
		constexpr std::uint32_t COVER_ROW = 64;
		constexpr std::uint32_t COVER_CHUNK = 16;
		constexpr std::uint32_t COVER_COMMAND_SIZE = 20;
		constexpr std::size_t COVER_PLACEMENT_BYTES = 128;
		constexpr std::uint32_t STREW_MAPS = CASCADES + LOCAL_TILES;
		constexpr std::uint32_t STREW_MASKED = 1;
		constexpr std::uint32_t STREW_UNLIT = 2;
		constexpr std::uint32_t STREW_UNPAINTED = 4;
		constexpr std::uint32_t AMBIENT_SKY = 0;
		constexpr std::uint32_t AMBIENT_LIGHTMAP = 1;
		constexpr std::uint32_t AMBIENT_PROBES = 2;
		constexpr std::uint32_t LIGHTMAP_PLACE_BYTES = 16;

		struct CoverReach {
			std::array<float, 3> center{};
			std::uint32_t batch = 0;
			std::array<float, 3> x{};
			std::uint32_t first = 0;
			std::array<float, 3> y{};
			std::uint32_t triangles = 0;
			std::array<float, 3> z{};
			std::uint32_t spare = 0;
		};
		static_assert(sizeof(CoverReach) == 64);

		struct CoverTuning {
			std::array<float, 16> view_projection{};
			std::array<float, 4> rect{};
			std::array<std::uint32_t, 4> counts{};
		};
		static_assert(sizeof(CoverTuning) == 96);

		struct CoverLevel {
			std::uint32_t index = 0;
			std::array<std::uint32_t, 3> spare{};
		};
		static_assert(sizeof(CoverLevel) == 16);

// exact vulkan/abi layouts and one result-moving helper are deliberately
// written in the shape the api and the shader use.
// NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define COLBY_SCENE_TAKE(field, expression)        \
	do {                                           \
		auto held_ = (expression);                 \
		if (!held_) {                              \
			return std::unexpected(held_.error()); \
		}                                          \
		(field) = std::move(*held_);               \
	} while (false)

		struct Tile {
			float bounds[4]{};
			float place[4]{};
		};
		struct Lamp {
			float position_range[4]{};
			float color[4]{};
			float direction[4]{};
			float shadow[4]{};
		};
		struct Paint {
			float rows[3][4]{};
			float color[4]{};
			float normal[4]{};
			float tint[4]{};
			float surface[4]{};
		};
		struct Globals {
			std::array<float, 16> view_projection{};
			float inverse_view_projection[16]{};
			float light[4]{};
			float ambient[4]{};
			float eye[4]{};
			float forward[4]{};
			float light_view_projection[CASCADES][16]{};
			float splits[4]{};
			float cascade_texels[4]{};
			float shadow[4]{};
			Tile cascade_tiles[CASCADES];
			Tile lamp_tiles[LOCAL_TILES];
			float lamp_views[LOCAL_TILES][16]{};
			float fog[4]{};
			float sky_zenith[4]{};
			float sky_horizon[4]{};
			float sky_ground[4]{};
			std::array<std::uint32_t, 4> counts{};
			float probe_grid[4]{};
			std::uint32_t probe_counts[4]{};
			Lamp lamps[MAX_LAMPS];
			Paint decals[MAX_DECALS];
		};
		static_assert(sizeof(Globals) == 7904);
		static_assert(offsetof(Globals, view_projection) == 0);

		struct Placement {
			float model[16]{};
			float tint[4]{};
			float surface[4]{};
			float normal_scale[4]{};
			std::uint32_t skin[4]{};
		};
		static_assert(sizeof(Placement) == 128);

		struct Finish {
			float glow[4]{};
			float turn[4]{};
			float shift[4]{};
			std::uint32_t flags[4]{};
		};
		static_assert(sizeof(Finish) == 64);

		struct OcclusionTuning {
			float view_x[4]{};
			float view_y[4]{};
			float view_z[4]{};
			float lens[4]{};
			float size[4]{};
		};
		static_assert(sizeof(OcclusionTuning) == 80);

		struct ReflectionTuning {
			float view_x[4]{};
			float view_y[4]{};
			float view_z[4]{};
			float lens[4]{};
			float size[4]{};
			std::array<float, 4> rect{};
		};
		static_assert(sizeof(ReflectionTuning) == 96);

		struct HazeTuning {
			float medium[4]{};
			float size[4]{};
			std::array<float, 4> rect{};
		};
		static_assert(sizeof(HazeTuning) == 48);

		struct FocusTuning {
			float lens[4]{};
			float range[4]{};
			float texel[4]{};
		};
		static_assert(sizeof(FocusTuning) == 48);

		constexpr float OCCLUSION_RADIUS = 0.5F;
		constexpr float HAZE_REACH = 64.0F;
		constexpr float FOCUS_MAX_BLUR = 64.0F;
		constexpr float FOCUS_MIN_RANGE = 1.0e-4F;
		constexpr std::size_t SPARK_INITIAL_CAPACITY = 512;
		constexpr std::size_t LINE_INITIAL_CAPACITY = 4096;

		/// one mip chain waiting for its copy into device memory.
		struct UploadedTexture {
			VmaImage image;
			detail::UniqueHandle<VkImageView> view;
			detail::UniqueHandle<VkImageView> second_view;
			VmaBuffer staging;
			std::vector<VkBufferImageCopy> copies;
			std::uint32_t revision = UINT32_MAX;
			std::uint32_t levels = 1;
			std::uint32_t layers = 1;
			bool pending = false;
		};

		struct LevelRun {
			std::uint32_t first = 0;
			std::uint32_t count = 0;
			float error = 0.0F;
		};

		struct BoneBox {
			Vec3 center{0.0F};
			Vec3 half{0.0F};
		};

		struct GpuMesh {
			VmaBuffer vertices;
			VmaBuffer indices;
			VmaBuffer paint;
			VmaBuffer skin;
			std::uint32_t vertex_count = 0;
			std::uint32_t index_count = 0;
			std::uint32_t revision = UINT32_MAX;
			std::vector<LevelRun> levels;
			std::vector<float> errors;
			Vec3 bounds_center{0.0F};
			Vec3 bounds_half{0.0F};
			std::vector<std::optional<BoneBox>> bones;
			[[nodiscard]] bool skinned() const {
				return skin.get() != VK_NULL_HANDLE;
			}
		};

		struct BoundTexture {
			std::uint32_t slot = 0;
			std::uint32_t revision = 0;
			[[nodiscard]] bool operator==(const BoundTexture&) const = default;
		};

		struct GpuMaterial {
			VkDescriptorSet set = VK_NULL_HANDLE;
			VmaBuffer numbers;
			std::uint32_t revision = UINT32_MAX;
			std::array<BoundTexture, 5> pictures{};
		};

		/// one particle exactly as the vertex stage receives it.
		struct SparkInstance {
			float position[3]{};
			float size = 0.0F;
			float color[4]{};
		};
		static_assert(sizeof(SparkInstance) == 32);

		/// one contiguous particle drawing, in the renderer's own numbering.
		struct SparkRun {
			core::abi::SparkBlend blend = core::abi::SparkBlend::Additive;
			std::uint32_t texture = 0;
			std::uint32_t first = 0;
			std::uint32_t count = 0;
		};

		/// a frame's cloud, laid out as instances sorted into runs, with no device in it.
		struct SparkCloud {
			std::vector<SparkInstance> sorted;
			std::vector<SparkRun> runs;
			std::vector<SparkInstance> unsorted;
			std::vector<std::pair<std::uint32_t, std::uint32_t>> keys;
			std::vector<std::uint8_t> shown;
		};

		/// one picture's particle descriptor set and the upload it points at.
		struct SparkPictureGroup {
			VkDescriptorSet set = VK_NULL_HANDLE;
			std::uint32_t revision = UINT32_MAX;
		};

		/// one endpoint of one debug line, tightly matching rust's LineVertex.
		struct LineVertex {
			float position[3]{};
			float color[3]{};
		};
		static_assert(sizeof(LineVertex) == 24);
		static_assert(alignof(LineVertex) == 4);

		struct Batch {
			std::size_t mesh = 0;
			std::size_t material = 0;
			std::uint32_t first = 0;
			std::uint32_t count = 0;
			std::uint8_t level = 0;
			Blend blend = Blend::Opaque;
			std::uint32_t ambient = AMBIENT_SKY;
			bool small = false;
		};

		enum class StrewRefusal : std::uint8_t {
			Blended,
			Boned,
		};

		template <std::size_t N>
		[[nodiscard]] std::array<std::uint32_t, N> float_bits(const std::array<float, N>& values) {
			std::array<std::uint32_t, N> out{};
			for (std::size_t index = 0; index < N; ++index) {
				out[index] = std::bit_cast<std::uint32_t>(values[index]);
			}
			return out;
		}

		struct StrewBuilt {
			std::uint32_t revision = 0;
			std::array<std::uint32_t, 2> digest{};
			std::uint32_t mesh = 0;
			std::uint32_t material = 0;
			std::uint32_t flags = 0;
			std::array<float, 16> ground{};
			std::array<float, 4> tint{};
			std::array<float, 4> surface{};

			/// bit-for-bit, as rust's bytemuck comparison does: NaN bits and zero signs count.
			[[nodiscard]] bool same(const StrewBuilt& other) const {
				return revision == other.revision && digest == other.digest && mesh == other.mesh &&
					   material == other.material && flags == other.flags &&
					   float_bits(ground) == float_bits(other.ground) && float_bits(tint) == float_bits(other.tint) &&
					   float_bits(surface) == float_bits(other.surface);
			}
			[[nodiscard]] bool masked() const {
				return (flags & STREW_MASKED) != 0;
			}
			[[nodiscard]] bool lit() const {
				return (flags & STREW_UNLIT) == 0;
			}
		};
		static_assert(sizeof(StrewBuilt) == 120);

		struct StrewHeld {
			core::abi::EntityId entity = core::abi::EntityId::NONE;
			StrewBuilt built;
			VmaBuffer buffer;
			std::size_t count = 0;
			std::size_t room = 0;
			std::optional<StrewRefusal> refused;
		};

		struct StrewRun {
			std::size_t slot = 0;
			std::size_t mesh = 0;
			std::uint8_t level = 0;
			std::size_t material = 0;
			bool masked = false;
			bool probed = false;
			std::uint32_t first = 0;
			std::uint32_t count = 0;
		};

		struct Ordered {
			std::uint8_t pass = 0;
			std::int32_t depth = 0;
			std::uint32_t mesh = 0;
			std::uint8_t level = 0;
			std::uint32_t material = 0;
			std::uint32_t ambient = 0;
			bool small = false;
			std::size_t entity = 0;
			Blend blend = Blend::Opaque;
			std::uint32_t at = 0;
		};

		struct Shining {
			float near = 0.0F;
			Lamp lamp{};
			Light light = Light::NONE;
			core::abi::Transform at = core::abi::Transform::IDENTITY;
		};

		struct Placed {
			Vec3 center{0.0F};
			Vec3 edges[3]{Vec3(0.0F), Vec3(0.0F), Vec3(0.0F)};
			float round = 0.0F;
		};

		struct Frustum {
			Vec4 planes[6]{Vec4(0.0F), Vec4(0.0F), Vec4(0.0F), Vec4(0.0F), Vec4(0.0F), Vec4(0.0F)};
		};

		[[nodiscard]] std::array<float, 16> columns(const Mat4& matrix) {
			std::array<float, 16> out{};
			for (std::size_t column = 0; column < 4; ++column) {
				for (std::size_t row = 0; row < 4; ++row) {
					out[(column * 4) + row] = matrix[static_cast<int>(column)][static_cast<int>(row)];
				}
			}
			return out;
		}

		[[nodiscard]] Vec4 row_of(const Mat4& matrix, std::size_t row) {
			return {matrix[0][static_cast<int>(row)], matrix[1][static_cast<int>(row)],
					matrix[2][static_cast<int>(row)], matrix[3][static_cast<int>(row)]};
		}

		[[nodiscard]] Vec4 inwards(Vec4 plane) {
			const Vec3 normal(plane.x, plane.y, plane.z);
			const float length = std::sqrt(core::detail::glam_dot(normal, normal));
			if (std::isfinite(length) && length > FLT_MIN) {
				return plane / length;
			}
			return {0.0F, 0.0F, 0.0F, 1.0F};
		}

		[[nodiscard]] Frustum frustum_of(const Mat4& matrix) {
			const Vec4 x = row_of(matrix, 0);
			const Vec4 y = row_of(matrix, 1);
			const Vec4 z = row_of(matrix, 2);
			const Vec4 w = row_of(matrix, 3);
			Frustum out;
			const std::array<Vec4, 6> planes{w + x, w - x, w + y, w - y, z, w - z};
			for (std::size_t index = 0; index < planes.size(); ++index) {
				out.planes[index] = inwards(planes[index]);
			}
			return out;
		}

		/// rust `f32::total_cmp` as a strict less-than key, including nan and signed zero.
		[[nodiscard]] bool total_less(float one, float two) {
			const auto key = [](float value) {
				const auto bits = std::bit_cast<std::uint32_t>(value);
				const std::uint32_t ordered = (bits & 0x80000000U) != 0U ? bits ^ 0x7FFFFFFFU : bits;
				return std::bit_cast<std::int32_t>(ordered);
			};
			return key(one) < key(two);
		}

		/// one thing's place as the vertex stage reads it, rust lightmap::place_of exactly.
		[[nodiscard]] std::optional<std::array<float, 4>> lightmap_place_of(const core::abi::Baking& baking,
																			std::uint32_t width, std::uint32_t height) {
			if (!baking.is_baked() || width == 0 || height == 0) {
				return std::nullopt;
			}
			const auto across = static_cast<double>(width);
			const auto down = static_cast<double>(height);
			return std::array<float, 4>{
				static_cast<float>(static_cast<double>(baking.width) / across),
				static_cast<float>(static_cast<double>(baking.height) / down),
				static_cast<float>(static_cast<double>(baking.left) / across),
				static_cast<float>(static_cast<double>(baking.top) / down),
			};
		}

		/// rust probes::covers: the oriented box's bounding box reaches the grid's box.
		[[nodiscard]] bool probes_cover(const core::abi::ProbeGrid& grid, const Placed& placed) {
			const Vec3 reach = core::detail::glam_abs(placed.edges[0]) + core::detail::glam_abs(placed.edges[1]) +
							   core::detail::glam_abs(placed.edges[2]);
			const Vec3 low = placed.center - reach;
			const Vec3 high = placed.center + reach;
			const Vec3 to = grid.to();
			return high.x >= grid.from.x && high.y >= grid.from.y && high.z >= grid.from.z && low.x <= to.x &&
				   low.y <= to.y && low.z <= to.z;
		}

		/// rust scene::grain: milliparts of a depth, nan as nought, with rust's
		/// comparisons-only clamp before the truncating integer conversion.
		[[nodiscard]] std::int32_t grain(float depth) {
			if (std::isnan(depth)) {
				return 0;
			}
			constexpr float GRAIN = 1000.0F;
			const float scaled = depth * GRAIN;
			const float low = static_cast<float>(INT16_MIN) * GRAIN;
			const float high = static_cast<float>(INT16_MAX) * GRAIN;
			return static_cast<std::int32_t>(core::detail::rust_clamp(scaled, low, high));
		}

		[[nodiscard]] detail_lod::PlacedBox detail_box(const Placed& placed) {
			detail_lod::PlacedBox out;
			out.center = placed.center;
			out.edges[0] = placed.edges[0];
			out.edges[1] = placed.edges[1];
			out.edges[2] = placed.edges[2];
			out.round = placed.round;
			return out;
		}

		[[nodiscard]] bool behind(float distance, float reach) {
			const float margin = CULL_SLACK * (1.0F + std::abs(distance) + reach);
			return distance < -(reach + margin);
		}

		[[nodiscard]] bool frustum_holds(const Frustum& frustum, const Placed& placed) {
			return std::ranges::all_of(frustum.planes, [&placed](const Vec4& plane) {
				const Vec3 normal(plane.x, plane.y, plane.z);
				const float distance = core::detail::glam_dot(normal, placed.center) + plane.w;
				if (distance >= 0.0F) {
					return true;
				}
				if (behind(distance, placed.round)) {
					return false;
				}
				const float reach = (std::abs(core::detail::glam_dot(normal, placed.edges[0])) +
									 std::abs(core::detail::glam_dot(normal, placed.edges[1]))) +
									std::abs(core::detail::glam_dot(normal, placed.edges[2]));
				return !behind(distance, reach);
			});
		}

		[[nodiscard]] bool frustum_holds_ball(const Frustum& frustum, const Vec3& center, float radius) {
			return std::ranges::all_of(frustum.planes, [center, radius](const Vec4& plane) {
				const Vec3 normal(plane.x, plane.y, plane.z);
				const float distance = core::detail::glam_dot(normal, center) + plane.w;
				return !behind(distance, core::detail::rust_max(radius, 0.0F));
			});
		}

		/// one light in the world, packed exactly as rust's `Lamp::of` packs it.
		[[nodiscard]] Lamp lamp_of(const Light& light, const core::abi::Transform& at) {
			Lamp packed{};
			packed.position_range[0] = at.position.x;
			packed.position_range[1] = at.position.y;
			packed.position_range[2] = at.position.z;
			packed.position_range[3] = light.range;
			const Vec3 color = light.color * light.intensity;
			packed.color[0] = color.x;
			packed.color[1] = color.y;
			packed.color[2] = color.z;
			packed.color[3] = 0.0F;
			const Vec3 direction = core::detail::glam_normalize_or(
				core::detail::glam_quat_mul_vec3(at.rotation, Vec3(0.0F, 0.0F, -1.0F)), Vec3(0.0F, 0.0F, -1.0F));
			packed.direction[0] = direction.x;
			packed.direction[1] = direction.y;
			packed.direction[2] = direction.z;
			packed.direction[3] = 1.0F;

			if (light.kind == LightKind::Spot) {
				const auto [inner, outer] = light.cone();
				const float cos_inner = std::cos(inner);
				const float cos_outer = std::cos(outer);
				const float scale = 1.0F / core::detail::rust_max(cos_inner - cos_outer, 1.0e-4F);
				packed.color[3] = scale;
				packed.direction[3] = -cos_outer * scale;
			}
			return packed;
		}

		/// the column-major bytes of a matrix, put back into glm's shape.
		[[nodiscard]] Mat4 matrix_from_columns(const float values[16]) {
			Mat4 out(1.0F);
			for (std::size_t column = 0; column < 4; ++column) {
				for (std::size_t row = 0; row < 4; ++row) {
					out[static_cast<int>(column)][static_cast<int>(row)] = values[(column * 4) + row];
				}
			}
			return out;
		}

		[[nodiscard]] Placed placed_of(const Vec3& center, const Vec3& half, const Mat4& matrix) {
			Placed out;
			out.center = core::detail::glam_mat4_transform_point3(matrix, center);
			out.edges[0] = Vec3(matrix[0]) * half.x;
			out.edges[1] = Vec3(matrix[1]) * half.y;
			out.edges[2] = Vec3(matrix[2]) * half.z;
			const float lengths = (core::detail::glam_length(out.edges[0]) + core::detail::glam_length(out.edges[1])) +
								  core::detail::glam_length(out.edges[2]);
			out.round = lengths * std::fma(4.0F, FLT_EPSILON, 1.0F);
			return out;
		}

		/// rust cull::bones: every vertex a bone moves at all, boxed separately.
		[[nodiscard]] std::vector<std::optional<BoneBox>> bone_boxes(const MeshData& data) {
			std::vector<std::optional<std::pair<Vec3, Vec3>>> corners;
			const std::size_t count = std::min(data.vertices.size(), data.skin.size());
			for (std::size_t vertex = 0; vertex < count; ++vertex) {
				const Vec3 at(data.vertices[vertex].position[0], data.vertices[vertex].position[1],
							  data.vertices[vertex].position[2]);
				for (std::size_t lane = 0; lane < core::abi::BONES_PER_VERTEX; ++lane) {
					if (data.skin[vertex].weights[lane] == 0) {
						continue;
					}
					const std::size_t bone = std::min<std::size_t>(data.skin[vertex].bones[lane], core::abi::MAX_BONES);
					if (corners.size() <= bone) {
						corners.resize(bone + 1);
					}
					auto& slot = corners[bone];
					if (!slot) {
						slot = std::pair(at, at);
					} else {
						slot->first = core::detail::glam_min(slot->first, at);
						slot->second = core::detail::glam_max(slot->second, at);
					}
				}
			}
			std::vector<std::optional<BoneBox>> out(corners.size());
			for (std::size_t bone = 0; bone < corners.size(); ++bone) {
				const auto& held = corners[bone];
				if (!held) {
					continue;
				}
				const auto& corner = *held;
				out[bone] = BoneBox{
					.center = (corner.first + corner.second) * 0.5F,
					.half = (corner.second - corner.first) * 0.5F,
				};
			}
			return out;
		}

		/// rust Bounds::around: the upright box around one carried bone box.
		[[nodiscard]] BoneBox around(const BoneBox& box, const Mat4& matrix) {
			BoneBox out;
			out.center = core::detail::glam_mat4_transform_point3(matrix, box.center);
			const Vec3 x = core::detail::glam_abs(Vec3(matrix[0])) * box.half.x;
			const Vec3 y = core::detail::glam_abs(Vec3(matrix[1])) * box.half.y;
			const Vec3 z = core::detail::glam_abs(Vec3(matrix[2])) * box.half.z;
			out.half = (x + y) + z;
			return out;
		}

		/// rust cull::posed: one upright model-space box around the posed mesh.
		[[nodiscard]] std::optional<BoneBox> posed_bounds(const std::vector<std::optional<BoneBox>>& boxes,
														  std::span<const Mat4> joints) {
			if (joints.empty()) {
				return std::nullopt;
			}
			const std::size_t last = joints.size() - 1;
			std::optional<std::pair<Vec3, Vec3>> corners;
			for (std::size_t bone = 0; bone < boxes.size(); ++bone) {
				const auto& held = boxes[bone];
				if (!held) {
					continue;
				}
				const BoneBox moved = around(*held, joints[std::min(bone, last)]);
				const Vec3 low = moved.center - moved.half;
				const Vec3 high = moved.center + moved.half;
				if (!corners) {
					corners = std::pair(low, high);
				} else {
					corners->first = core::detail::glam_min(corners->first, low);
					corners->second = core::detail::glam_max(corners->second, high);
				}
			}
			if (!corners) {
				return std::nullopt;
			}
			return BoneBox{
				.center = (corners->first + corners->second) * 0.5F,
				.half = (corners->second - corners->first) * 0.5F,
			};
		}

		/// rust skin.rs's cpu half: gather each pose once, address runs by slot.
		class JointsFrame {
		public:
			void begin(std::size_t slots) {
				gathered_.clear();
				runs_.assign(slots, NO_JOINTS);
			}

			[[nodiscard]] std::array<std::uint32_t, 4>
			take(const core::abi::Poses* poses, const core::abi::Skeletons* skeletons, PoseId id, float interpolation) {
				if (poses == nullptr || skeletons == nullptr || id.slot() >= runs_.size() || !poses->alive(id)) {
					return NO_JOINTS;
				}
				std::array<std::uint32_t, 4> held = runs_[id.slot()];
				if (held != NO_JOINTS) {
					return held;
				}
				if (gathered_.size() > UINT32_MAX) {
					return NO_JOINTS;
				}
				const auto at = static_cast<std::uint32_t>(gathered_.size());
				const core::abi::Pose* pose = poses->get(id);
				if (pose == nullptr) {
					return NO_JOINTS;
				}
				const std::size_t bones =
					poses->skinning(id, skeletons->bones(pose->skeleton), interpolation, gathered_);
				if (gathered_.size() > JOINT_MATRICES) {
					gathered_.resize(JOINT_MATRICES);
					return NO_JOINTS;
				}
				if (bones == 0 || bones > UINT32_MAX) {
					return NO_JOINTS;
				}
				held = {at, static_cast<std::uint32_t>(bones), 0, 0};
				runs_[id.slot()] = held;
				return held;
			}

			[[nodiscard]] std::span<const Mat4> run(const std::array<std::uint32_t, 4>& run) const {
				const std::size_t at = run[0];
				const std::size_t bones = run[1];
				if (bones == 0 || at >= gathered_.size() || at + bones > gathered_.size()) {
					return {};
				}
				return {gathered_.data() + at, bones};
			}

			[[nodiscard]] const std::vector<Mat4>& gathered() const {
				return gathered_;
			}

		private:
			std::vector<Mat4> gathered_;
			std::vector<std::array<std::uint32_t, 4>> runs_;
		};

		[[nodiscard]] Vec3 normal_scale(const Vec3& scale) {
			const Vec3 squared = scale * scale;
			Vec3 out(1.0F);
			const Vec3 reciprocal(1.0F / squared.x, 1.0F / squared.y, 1.0F / squared.z);
			if (std::abs(squared.x) > FLT_MIN) {
				out.x = reciprocal.x;
			}
			if (std::abs(squared.y) > FLT_MIN) {
				out.y = reciprocal.y;
			}
			if (std::abs(squared.z) > FLT_MIN) {
				out.z = reciprocal.z;
			}
			return out;
		}

		/// one copy a strewing laid, exactly the five fields an entity placement carries.
		[[nodiscard]] Placement placement_strewn(const core::abi::Transform& placed, const std::array<float, 4>& tint,
												 const std::array<float, 4>& surface, bool unpainted) {
			Placement out;
			const auto model = columns(placed.matrix());
			std::ranges::copy(model, out.model);
			std::ranges::copy(tint, out.tint);
			std::ranges::copy(surface, out.surface);
			const Vec3 normal = normal_scale(placed.scale);
			out.normal_scale[0] = normal.x;
			out.normal_scale[1] = normal.y;
			out.normal_scale[2] = normal.z;
			out.skin[2] = unpainted ? 1U : 0U;
			return out;
		}

		/// whether a generational entity handle resolves in the harness entity table.
		[[nodiscard]] bool scene_entity_alive(const SceneDescription& scene, core::abi::EntityId id) {
			return id.is_some() && id.slot() < scene.entities.size() && scene.entities[id.slot()].id == id;
		}

		/// rust Entities::parent over the harness table: a dead parent is no parent.
		[[nodiscard]] core::abi::EntityId scene_parent(const SceneDescription& scene, core::abi::EntityId id) {
			if (!scene_entity_alive(scene, id)) {
				return core::abi::EntityId::NONE;
			}
			const core::abi::EntityId parent = scene.entities[id.slot()].parent;
			return scene_entity_alive(scene, parent) ? parent : core::abi::EntityId::NONE;
		}

		/// rust Entities::shown over the harness table, ancestors included.
		[[nodiscard]] bool scene_shown(const SceneDescription& scene, core::abi::EntityId id) {
			if (!scene_entity_alive(scene, id)) {
				return false;
			}
			core::abi::EntityId at = id;
			for (std::size_t depth = 0; depth < core::abi::MAX_ENTITIES; ++depth) {
				if (!at.is_some()) {
					return true;
				}
				if (scene_entity_alive(scene, at) && scene.entities[at.slot()].hidden) {
					return false;
				}
				at = scene_parent(scene, at);
			}
			return true;
		}

		/// one debug-line pipeline: the depth-tested half or the always-on-top half.
		[[nodiscard]] Result<detail::UniqueHandle<VkPipeline>>
		line_pipeline(VkDevice device, VkShaderModule shader, VkPipelineLayout layout, bool depth_tested) {
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			stages[0].pName = "vertex_main";
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = "fragment_main";
			VkVertexInputBindingDescription binding{};
			binding.binding = 0;
			binding.stride = sizeof(LineVertex);
			binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
			std::array<VkVertexInputAttributeDescription, 2> attributes{};
			attributes[0].location = 0;
			attributes[0].binding = 0;
			attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
			attributes[0].offset = offsetof(LineVertex, position);
			attributes[1].location = 1;
			attributes[1].binding = 0;
			attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
			attributes[1].offset = offsetof(LineVertex, color);
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertex_input.vertexBindingDescriptionCount = 1;
			vertex_input.pVertexBindingDescriptions = &binding;
			vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
			vertex_input.pVertexAttributeDescriptions = attributes.data();
			VkPipelineInputAssemblyStateCreateInfo assembly{};
			assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
			VkPipelineViewportStateCreateInfo viewport{};
			viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			viewport.viewportCount = 1;
			viewport.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo raster{};
			raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			raster.polygonMode = VK_POLYGON_MODE_FILL;
			raster.cullMode = VK_CULL_MODE_NONE;
			raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			raster.lineWidth = 1.0F;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo depth{};
			depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			depth.depthTestEnable = VK_TRUE;
			depth.depthWriteEnable = depth_tested ? VK_TRUE : VK_FALSE;
			depth.depthCompareOp = depth_tested ? VK_COMPARE_OP_LESS : VK_COMPARE_OP_ALWAYS;
			VkPipelineColorBlendAttachmentState color{};
			color.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blending.attachmentCount = 1;
			blending.pAttachments = &color;
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			const std::array formats{VK_FORMAT_R16G16B16A16_SFLOAT};
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachmentFormats = formats.data();
			rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pDepthStencilState = &depth;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(depth_tested ? "creating the depth-tested line pipeline" :
																	   "creating the on-top line pipeline",
														result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}

		/// the next power of two, with one as the floor exactly as rust's u64::next_power_of_two.
		[[nodiscard]] constexpr std::size_t line_capacity_for(std::size_t wanted) {
			return wanted <= 1 ? 1 : std::bit_ceil(wanted);
		}

		/// rust Cloud::lay_out over the harness table: pool order, visibility cache, run sort and exact arithmetic.
		inline void spark_lay_out(const SceneDescription& scene, std::size_t texture_count, SparkCloud& cloud) {
			cloud.sorted.clear();
			cloud.runs.clear();
			cloud.unsorted.clear();
			cloud.keys.clear();
			cloud.shown.clear();
			cloud.shown.resize(scene.entities.size(), 0);

			const auto showing = [&scene, &cloud](core::abi::EntityId owner) {
				if (owner.slot() >= cloud.shown.size()) {
					return scene_shown(scene, owner);
				}
				std::uint8_t& seen = cloud.shown[owner.slot()];
				if (seen == 0U) {
					seen = scene_shown(scene, owner) ? 1U : 2U;
				}
				return seen == 1U;
			};

			for (const core::abi::Spark& spark : scene.sparks.live()) {
				if (!scene_entity_alive(scene, spark.owner)) {
					continue;
				}
				const SceneEntity& entity = scene.entities[spark.owner.slot()];
				if (!entity.has_emitter) {
					continue;
				}
				if (!showing(spark.owner)) {
					continue;
				}
				const core::abi::Emitter& emitter = entity.emitter;
				const float through = spark.through();
				const std::size_t texture = emitter.texture.slot() < texture_count ? emitter.texture.slot() : 0U;
				const std::uint32_t blend = core::abi::spark_blend_index(emitter.blend);
				const std::uint32_t texture_word = texture > UINT32_MAX ? 0U : static_cast<std::uint32_t>(texture);
				cloud.keys.emplace_back(blend, texture_word);

				SparkInstance instance{};
				instance.position[0] = spark.position.x;
				instance.position[1] = spark.position.y;
				instance.position[2] = spark.position.z;
				instance.size =
					core::detail::rust_max(std::fma(emitter.size_end - emitter.size, through, emitter.size), 0.0F);
				const float red = emitter.color.x + ((emitter.color_end.x - emitter.color.x) * through);
				const float green = emitter.color.y + ((emitter.color_end.y - emitter.color.y) * through);
				const float blue = emitter.color.z + ((emitter.color_end.z - emitter.color.z) * through);
				instance.color[0] = red;
				instance.color[1] = green;
				instance.color[2] = blue;
				instance.color[3] = spark.fade() * core::detail::rust_clamp(emitter.opacity, 0.0F, 1.0F);
				cloud.unsorted.push_back(instance);
			}

			std::vector<std::uint32_t> order(cloud.unsorted.size());
			for (std::uint32_t index = 0; index < order.size(); ++index) {
				order[index] = index;
			}
			// rust spells this as sort_unstable_by_key, but its renderer contract explicitly keeps pool order
			// inside equal keys; the unstable tie permutation is an implementation accident, not semantics.
			std::ranges::stable_sort(
				order, [&cloud](std::uint32_t one, std::uint32_t two) { return cloud.keys[one] < cloud.keys[two]; });

			for (const std::uint32_t at : order) {
				const auto [blend_word, texture] = cloud.keys[at];
				const core::abi::SparkBlend blend =
					blend_word == 1U ? core::abi::SparkBlend::Alpha : core::abi::SparkBlend::Additive;
				const auto first = static_cast<std::uint32_t>(cloud.sorted.size());
				cloud.sorted.push_back(cloud.unsorted[at]);
				if (!cloud.runs.empty() && cloud.runs.back().blend == blend && cloud.runs.back().texture == texture) {
					cloud.runs.back().count += 1U;
				} else {
					cloud.runs.push_back(SparkRun{.blend = blend, .texture = texture, .first = first, .count = 1});
				}
			}
		}

		/// the hierarchy-composed drawn transform over the harness table.
		[[nodiscard]] std::optional<core::abi::Transform> scene_render_transform(const SceneDescription& scene,
																				 core::abi::EntityId id) {
			if (!scene_entity_alive(scene, id)) {
				return std::nullopt;
			}
			core::abi::Transform placed = scene.entities[id.slot()].transform;
			core::abi::EntityId above = scene_parent(scene, id);
			for (std::size_t depth = 0; depth < core::abi::MAX_ENTITIES; ++depth) {
				if (!scene_entity_alive(scene, above)) {
					break;
				}
				placed = scene.entities[above.slot()].transform.then(placed);
				above = scene_parent(scene, above);
			}
			return placed;
		}

		/// the transform an ordinary harness entity draws with; unhandled legacy
		/// rows without ids are roots, while generational rows compose their parents.
		[[nodiscard]] core::abi::Transform scene_drawn_transform(const SceneDescription& scene, std::size_t index) {
			const core::abi::EntityId id = scene.entities[index].id;
			if (id.is_none()) {
				return scene.entities[index].transform;
			}
			return scene_render_transform(scene, id).value_or(scene.entities[index].transform);
		}

		/// whether an ordinary harness entity is drawn; unhandled legacy rows are roots.
		[[nodiscard]] bool scene_drawn_shown(const SceneDescription& scene, std::size_t index) {
			const core::abi::EntityId id = scene.entities[index].id;
			return id.is_none() ? !scene.entities[index].hidden : scene_shown(scene, id);
		}

		/// the most a ground transform stretches anything standing on it.
		[[nodiscard]] float strew_stretch(const Mat4& ground) {
			return std::max({
				core::detail::glam_length(Vec3(ground[0])),
				core::detail::glam_length(Vec3(ground[1])),
				core::detail::glam_length(Vec3(ground[2])),
			});
		}

		/// rust strew::thinned: nearest-point reach fading into an even first-prefix thinning.
		[[nodiscard]] std::uint32_t strew_thinned(const core::abi::Patch& patch, const Placed& placed, const Vec3& eye,
												  float reach, float fade) {
			if (std::isnan(reach) || reach <= 0.0F) {
				return patch.count;
			}
			const float away = detail_lod::distance(detail_box(placed), eye);
			const float near = reach * (1.0F - std::clamp(fade, 0.0F, 1.0F));
			if (away <= near) {
				return patch.count;
			}
			if (away >= reach || near >= reach) {
				return 0;
			}
			const double kept = static_cast<double>(patch.count) *
								static_cast<double>(std::clamp((reach - away) / (reach - near), 0.0F, 1.0F));
			return std::min(patch.count, static_cast<std::uint32_t>(kept));
		}

		/// rust strew::pushed: contiguous equal runs become one draw.
		void strew_push(std::vector<StrewRun>& list, const StrewRun& run) {
			if (!list.empty()) {
				StrewRun& last = list.back();
				if (last.slot == run.slot && last.mesh == run.mesh && last.level == run.level &&
					last.material == run.material && last.masked == run.masked && last.probed == run.probed &&
					last.first + last.count == run.first) {
					last.count += run.count;
					return;
				}
			}
			list.push_back(run);
		}

		[[nodiscard]] VkFormat texel_format(Texel texel) {
			switch (texel) {
			case Texel::Rgba8Srgb:
				return VK_FORMAT_R8G8B8A8_SRGB;
			case Texel::Rgba8Unorm:
				return VK_FORMAT_R8G8B8A8_UNORM;
			case Texel::Rgba16Float:
				return VK_FORMAT_R16G16B16A16_SFLOAT;
			}
			return VK_FORMAT_R8G8B8A8_UNORM;
		}

		[[nodiscard]] Result<VmaBuffer> data_buffer(VmaAllocator allocator, const void* data, std::size_t size,
													VkBufferUsageFlags usage, const char* action) {
			const std::size_t held_size = std::max<std::size_t>(size, 4);
			return vma_detail::buffer(allocator, size == 0 ? nullptr : data, held_size,
									  usage | static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT),
									  action);
		}

		/// one device texture plus the staging copy that fills it.
		[[nodiscard]] Result<UploadedTexture>
		uploaded_image(Gpu const& gpu, std::uint32_t width, std::uint32_t height, VkFormat format, std::uint32_t levels,
					   std::uint32_t layers, VkImageViewType view_type,
					   const std::vector<std::vector<std::uint8_t>>& mip_data,
					   const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes, std::uint32_t texel_bytes,
					   const char* action, VkImageCreateFlags flags = 0, VkFormat view_format = VK_FORMAT_UNDEFINED,
					   VkImageUsageFlags extra_usage = 0) {
			UploadedTexture out;
			out.levels = levels;
			out.layers = layers;
			auto image =
				vma_detail::image(gpu.allocator(), width, height, format,
								  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
									  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT) | extra_usage,
								  action, levels, layers, flags);
			if (!image) {
				return std::unexpected(image.error());
			}
			out.image = std::move(*image);
			auto view = vma_detail::view(gpu.device(), out.image.get(),
										 view_format == VK_FORMAT_UNDEFINED ? format : view_format,
										 VK_IMAGE_ASPECT_COLOR_BIT, view_type, levels, layers);
			if (!view) {
				return std::unexpected(view.error());
			}
			out.view = std::move(*view);

			std::vector<std::uint8_t> packed;
			std::vector<VkBufferImageCopy> copies;
			for (std::uint32_t level = 0; level < levels; ++level) {
				const std::vector<std::uint8_t>* bytes = level < mip_data.size() ? &mip_data[level] : nullptr;
				if (bytes == nullptr || bytes->empty()) {
					continue;
				}
				const auto [level_width, level_height] = level < sizes.size() ? sizes[level] : sizes.front();
				VkBufferImageCopy copy{};
				copy.bufferOffset = packed.size();
				copy.imageSubresource = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
					.mipLevel = level,
					.baseArrayLayer = 0,
					.layerCount = layers,
				};
				copy.imageExtent = {.width = level_width, .height = level_height, .depth = 1};
				static_cast<void>(texel_bytes);
				copies.push_back(copy);
				packed.insert(packed.end(), bytes->begin(), bytes->end());
			}
			if (!copies.empty()) {
				auto staging =
					vma_detail::buffer(gpu.allocator(), packed.data(), packed.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
									   "creating a texture staging buffer");
				if (!staging) {
					return std::unexpected(staging.error());
				}
				out.staging = std::move(*staging);
				out.copies = std::move(copies);
				out.pending = true;
			}
			// NOLINTNEXTLINE(clang-analyzer-core.StackAddressEscape)
			return out;
		}

		[[nodiscard]] Result<UploadedTexture> uploaded_flat(const Gpu& gpu, const TextureData& data,
															const char* action) {
			const std::uint32_t levels = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(data.levels.size()));
			std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes;
			sizes.reserve(levels);
			for (std::uint32_t level = 0; level < levels; ++level) {
				sizes.push_back(data.level_size(level));
			}
			return uploaded_image(gpu, std::max(1U, data.width), std::max(1U, data.height), texel_format(data.texel),
								  levels, 1, VK_IMAGE_VIEW_TYPE_2D, data.levels, sizes,
								  static_cast<std::uint32_t>(core::abi::texel_bytes(data.texel)), action);
		}

		/// rust's one atlas texture: unorm bytes, an srgb color view and a plain number view.
		[[nodiscard]] Result<UploadedTexture> uploaded_decal_atlas(const Gpu& gpu, const decal::AtlasImage& atlas,
																   const char* action) {
			std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes;
			sizes.reserve(decal::LEVELS);
			for (std::uint32_t level = 0; level < decal::LEVELS; ++level) {
				sizes.emplace_back(std::max(1U, atlas.size.first >> level), std::max(1U, atlas.size.second >> level));
			}
			auto out = uploaded_image(gpu, atlas.size.first, atlas.size.second, VK_FORMAT_R8G8B8A8_UNORM, decal::LEVELS,
									  1, VK_IMAGE_VIEW_TYPE_2D, atlas.levels, sizes, 4, action,
									  VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_FORMAT_R8G8B8A8_SRGB,
									  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
			if (!out) {
				return std::unexpected(out.error());
			}
			auto numbers = vma_detail::view(gpu.device(), out->image.get(), VK_FORMAT_R8G8B8A8_UNORM,
											VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D, decal::LEVELS, 1);
			if (!numbers) {
				return std::unexpected(numbers.error());
			}
			out->second_view = std::move(*numbers);
			return out;
		}

		[[nodiscard]] decal::AtlasImage empty_decal_atlas() {
			decal::AtlasImage out;
			out.size = {decal::CELL, decal::CELL};
			out.levels.resize(decal::LEVELS);
			for (std::uint32_t level = 0; level < decal::LEVELS; ++level) {
				const std::uint32_t width = std::max(1U, out.size.first >> level);
				const std::uint32_t height = std::max(1U, out.size.second >> level);
				out.levels[level].assign(static_cast<std::size_t>(width) * height * 4U, 0);
			}
			return out;
		}

		/// one flat two-dimensional stand-in texture from contiguous bytes.
		[[nodiscard]] Result<UploadedTexture> stand_in(const Gpu& gpu, std::uint32_t width, std::uint32_t height,
													   VkFormat format, const std::vector<std::uint8_t>& bytes,
													   const char* action, std::uint32_t layers = 1,
													   VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D) {
			const std::vector<std::vector<std::uint8_t>> mips{bytes};
			const std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes{{width, height}};
			return uploaded_image(
				gpu, width, height, format, 1, layers, view_type, mips, sizes,
				static_cast<std::uint32_t>(bytes.size() / (static_cast<std::size_t>(width) * height * layers)), action);
		}

		[[nodiscard]] Result<detail::UniqueHandle<VkSampler>> make_sampler(VkDevice device, VkSamplerAddressMode mode,
																		   bool anisotropic, bool compare,
																		   bool nearest_mip = false) {
			VkSamplerCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			info.magFilter = VK_FILTER_LINEAR;
			info.minFilter = VK_FILTER_LINEAR;
			info.mipmapMode = nearest_mip ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
			info.addressModeU = mode;
			info.addressModeV = mode;
			info.addressModeW = mode;
			info.anisotropyEnable = anisotropic ? VK_TRUE : VK_FALSE;
			info.maxAnisotropy = anisotropic ? 16.0F : 1.0F;
			info.compareEnable = compare ? VK_TRUE : VK_FALSE;
			info.compareOp = compare ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_NEVER;
			info.maxLod = VK_LOD_CLAMP_NONE;
			VkSampler held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateSampler(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a scene sampler", result));
			}
			return vkutil::device_handle<VkSampler, vkDestroySampler>(device, held);
		}

		/// one static or skinned mesh pipeline of this slice.
		[[nodiscard]] Result<detail::UniqueHandle<VkPipeline>>
		mesh_pipeline(VkDevice device, VkPipelineLayout layout, VkShaderModule shader, const char* fragment,
					  VkFormat format, VkFormat depth_format, std::uint32_t color_count = 1, bool skinned = false,
					  bool alpha = false) {
			const auto& static_layout = vkutil::static_mesh_vertex_input();
			const auto& skinned_layout = vkutil::skinned_mesh_vertex_input();
			const VkVertexInputBindingDescription* bindings =
				skinned ? skinned_layout.bindings.data() : static_layout.bindings.data();
			const auto binding_count =
				static_cast<std::uint32_t>(skinned ? skinned_layout.bindings.size() : static_layout.bindings.size());
			const VkVertexInputAttributeDescription* attributes =
				skinned ? skinned_layout.attributes.data() : static_layout.attributes.data();
			const auto attribute_count = static_cast<std::uint32_t>(skinned ? skinned_layout.attributes.size() :
																			  static_layout.attributes.size());
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			stages[0].pName = skinned ? "vertex_skinned" : "vertex_main";
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = fragment;
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertex_input.vertexBindingDescriptionCount = binding_count;
			vertex_input.pVertexBindingDescriptions = bindings;
			vertex_input.vertexAttributeDescriptionCount = attribute_count;
			vertex_input.pVertexAttributeDescriptions = attributes;
			VkPipelineInputAssemblyStateCreateInfo assembly{};
			assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
			VkPipelineViewportStateCreateInfo viewport{};
			viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			viewport.viewportCount = 1;
			viewport.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo raster{};
			raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			raster.polygonMode = VK_POLYGON_MODE_FILL;
			raster.cullMode = VK_CULL_MODE_BACK_BIT;
			raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			raster.lineWidth = 1.0F;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo depth{};
			depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			depth.depthTestEnable = VK_TRUE;
			depth.depthWriteEnable = alpha ? VK_FALSE : VK_TRUE;
			depth.depthCompareOp = VK_COMPARE_OP_LESS;
			VkPipelineColorBlendAttachmentState color{};
			color.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			if (alpha) {
				color.blendEnable = VK_TRUE;
				color.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				color.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				color.colorBlendOp = VK_BLEND_OP_ADD;
				color.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				color.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				color.alphaBlendOp = VK_BLEND_OP_ADD;
			}
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			const std::array colors{color, color};
			blending.attachmentCount = color_count;
			blending.pAttachments = colors.data();
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			const std::array formats{format, format};
			rendering.colorAttachmentCount = color_count;
			rendering.pColorAttachmentFormats = formats.data();
			rendering.depthAttachmentFormat = depth_format;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pDepthStencilState = &depth;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a scene pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}
		/// one particle pipeline: a camera-facing triangle strip, depth-tested and never depth-written.
		[[nodiscard]] Result<detail::UniqueHandle<VkPipeline>> spark_pipeline(VkDevice device, VkPipelineLayout layout,
																			  VkShaderModule shader, bool additive) {
			VkVertexInputBindingDescription binding{};
			binding.binding = 0;
			binding.stride = sizeof(SparkInstance);
			binding.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
			std::array<VkVertexInputAttributeDescription, 3> attributes{};
			attributes[0].location = 0;
			attributes[0].binding = 0;
			attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
			attributes[0].offset = 0;
			attributes[1].location = 1;
			attributes[1].binding = 0;
			attributes[1].format = VK_FORMAT_R32_SFLOAT;
			attributes[1].offset = 12;
			attributes[2].location = 2;
			attributes[2].binding = 0;
			attributes[2].format = VK_FORMAT_R32G32B32A32_SFLOAT;
			attributes[2].offset = 16;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			stages[0].pName = "vertex_main";
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = "fragment_main";
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertex_input.vertexBindingDescriptionCount = 1;
			vertex_input.pVertexBindingDescriptions = &binding;
			vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
			vertex_input.pVertexAttributeDescriptions = attributes.data();
			VkPipelineInputAssemblyStateCreateInfo assembly{};
			assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
			VkPipelineViewportStateCreateInfo viewport{};
			viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			viewport.viewportCount = 1;
			viewport.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo raster{};
			raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			raster.polygonMode = VK_POLYGON_MODE_FILL;
			raster.cullMode = VK_CULL_MODE_NONE;
			raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			raster.lineWidth = 1.0F;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo depth{};
			depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			depth.depthTestEnable = VK_TRUE;
			depth.depthWriteEnable = VK_FALSE;
			depth.depthCompareOp = VK_COMPARE_OP_LESS;
			VkPipelineColorBlendAttachmentState color{};
			color.blendEnable = VK_TRUE;
			if (additive) {
				color.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				color.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
				color.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
				color.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
			} else {
				color.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				color.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				color.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				color.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
			}
			color.colorBlendOp = VK_BLEND_OP_ADD;
			color.alphaBlendOp = VK_BLEND_OP_ADD;
			color.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blending.attachmentCount = 1;
			blending.pAttachments = &color;
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 1;
			const VkFormat color_format = VK_FORMAT_R16G16B16A16_SFLOAT;
			rendering.pColorAttachmentFormats = &color_format;
			rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pDepthStencilState = &depth;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a particle pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}

		/// one view of exactly one mip level.
		[[nodiscard]] Result<detail::UniqueHandle<VkImageView>> mip_view(VkDevice device, VkImage image,
																		 VkFormat format, std::uint32_t level) {
			VkImageViewCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
			info.image = image;
			info.viewType = VK_IMAGE_VIEW_TYPE_2D;
			info.format = format;
			info.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = level,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			VkImageView held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateImageView(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a cover pyramid level view", result));
			}
			return detail::UniqueHandle<VkImageView>(
				held, [device](VkImageView view) { vkDestroyImageView(device, view, nullptr); });
		}

		/// one compute pipeline of the cover test.
		[[nodiscard]] Result<detail::UniqueHandle<VkPipeline>>
		compute_pipeline(VkDevice device, VkPipelineLayout layout, VkShaderModule shader, const char* entry) {
			const VkPipelineShaderStageCreateInfo stage{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.pNext = nullptr,
				.flags = 0,
				.stage = VK_SHADER_STAGE_COMPUTE_BIT,
				.module = shader,
				.pName = entry,
				.pSpecializationInfo = nullptr,
			};
			const VkComputePipelineCreateInfo info{
				.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
				.pNext = nullptr,
				.flags = 0,
				.stage = stage,
				.layout = layout,
				.basePipelineHandle = VK_NULL_HANDLE,
				.basePipelineIndex = 0,
			};
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a cover compute pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}

		/// one compute-to-compute or compute-to-draw memory dependency.
		inline void memory_barrier(VkCommandBuffer command, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
								   VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
			VkMemoryBarrier2 barrier{};
			barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
			barrier.srcStageMask = src_stage;
			barrier.srcAccessMask = src_access;
			barrier.dstStageMask = dst_stage;
			barrier.dstAccessMask = dst_access;
			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.memoryBarrierCount = 1;
			dependency.pMemoryBarriers = &barrier;
			vkCmdPipelineBarrier2(command, &dependency);
		}

		[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> cover_level_size(std::uint32_t index, std::uint32_t width,
																			   std::uint32_t height) {
			const std::uint32_t shift = std::min(index + 1U, 31U);
			const auto halve = [shift](std::uint32_t length) {
				const std::uint64_t up =
					(static_cast<std::uint64_t>(length) + (static_cast<std::uint64_t>(1) << shift) - 1U) >> shift;
				return std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::max<std::uint64_t>(up, 1)));
			};
			return {halve(width), halve(height)};
		}

		[[nodiscard]] std::uint32_t cover_levels_over(std::uint32_t width, std::uint32_t height) {
			std::uint32_t levels = 1;
			while (cover_level_size(levels - 1U, width, height) != std::pair(1U, 1U) && levels < 32U) {
				++levels;
			}
			return levels;
		}

		/// one full-screen triangle pipeline of the sky-visibility passes.
		[[nodiscard]] Result<detail::UniqueHandle<VkPipeline>>
		screen_pipeline(VkDevice device, VkPipelineLayout layout, VkShaderModule shader, const char* fragment,
						VkFormat format = VK_FORMAT_R32G32_SFLOAT, const char* vertex = "vertex_screen",
						const std::optional<std::pair<VkBlendFactor, VkBlendFactor>>& blend = std::nullopt,
						bool color_only = false) {
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			stages[0].pName = vertex;
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = fragment;
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			VkPipelineInputAssemblyStateCreateInfo assembly{};
			assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
			VkPipelineViewportStateCreateInfo viewport{};
			viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			viewport.viewportCount = 1;
			viewport.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo raster{};
			raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			raster.polygonMode = VK_POLYGON_MODE_FILL;
			raster.cullMode = VK_CULL_MODE_NONE;
			raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			raster.lineWidth = 1.0F;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): zeroed vulkan structs are required
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineColorBlendAttachmentState color{};
			color.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			if (color_only) {
				color.colorWriteMask &= ~static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			}
			if (blend) {
				color.blendEnable = VK_TRUE;
				color.srcColorBlendFactor = blend->first;
				color.dstColorBlendFactor = blend->second;
				color.colorBlendOp = VK_BLEND_OP_ADD;
				color.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				color.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
				color.alphaBlendOp = VK_BLEND_OP_ADD;
			}
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blending.attachmentCount = 1;
			blending.pAttachments = &color;
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachmentFormats = &format;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating an occlusion pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}
	} // namespace

	struct SceneRenderer::Impl {
		Gpu* gpu = nullptr;
		VkCommandPool command_pool = VK_NULL_HANDLE;
		VkCommandBuffer command = VK_NULL_HANDLE;
		VmaImage depth;
		detail::UniqueHandle<VkImageView> depth_view;
		VmaBuffer globals_buffer;
		VmaBuffer plain_buffer;
		std::size_t plain_vertices = 0;
		VmaBuffer places_buffer;
		VmaBuffer joints_buffer;
		std::size_t joint_count = 0;
		VmaBuffer instances_buffer;
		VmaBuffer cover_reaches;
		VmaBuffer cover_kept;
		VmaBuffer cover_compacted;
		VmaBuffer cover_commands;
		VmaBuffer cover_tally;
		VmaBuffer cover_chunks;
		VmaBuffer cover_tuning;
		VmaImage cover_pyramid;
		std::vector<detail::UniqueHandle<VkImageView>> cover_level_views;
		detail::UniqueHandle<VkImageView> cover_all_view;
		std::vector<VmaBuffer> cover_level_numbers;
		detail::UniqueHandle<VkShaderModule> cover_shader;
		detail::UniqueHandle<VkDescriptorSetLayout> cover_first_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> cover_next_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> cover_lists_layout;
		detail::UniqueHandle<VkPipelineLayout> cover_first_pipeline_layout;
		detail::UniqueHandle<VkPipelineLayout> cover_next_pipeline_layout;
		detail::UniqueHandle<VkPipelineLayout> cover_lists_pipeline_layout;
		detail::UniqueHandle<VkPipeline> cover_first_pipeline;
		detail::UniqueHandle<VkPipeline> cover_next_pipeline;
		detail::UniqueHandle<VkPipeline> cover_test_pipeline;
		detail::UniqueHandle<VkPipeline> cover_count_pipeline;
		detail::UniqueHandle<VkPipeline> cover_gather_pipeline;
		detail::UniqueHandle<VkPipeline> cover_compact_pipeline;
		VkDescriptorSet cover_first_set = VK_NULL_HANDLE;
		VkDescriptorSet cover_lists_set = VK_NULL_HANDLE;
		std::vector<VkDescriptorSet> cover_next_sets;
		std::vector<std::uint32_t> cover_reach_words;
		std::uint32_t cover_instances = 0;
		std::uint32_t cover_batch_count = 0;
		std::uint32_t cover_small_count = 0;
		std::uint32_t cover_pyramid_levels = 0;
		bool cover_ready = false;
		bool cover_pyramid_started = false;
		bool cover_indirect = false;
		SceneDrawReadback draw;
		UploadedTexture decal_atlas;
		UploadedTexture environment;
		UploadedTexture split;
		UploadedTexture occlusion;
		UploadedTexture reflections;
		UploadedTexture lightmap;
		UploadedTexture probes;
		bool lightmap_reading = false;
		std::uint32_t lightmap_slot = UINT32_MAX;
		std::uint32_t lightmap_revision = 0;
		std::uint32_t lightmap_width = 0;
		std::uint32_t lightmap_height = 0;
		std::uint32_t lightmap_rebinds = 0;
		std::vector<std::array<float, 4>> lightmap_written;
		bool probes_reading = false;
		std::uint32_t probes_slot = UINT32_MAX;
		std::uint32_t probes_revision = 0;
		std::uint32_t probes_width = 0;
		std::uint32_t probes_height = 0;
		std::uint32_t probes_rebinds = 0;
		core::abi::ProbeGrid probe_grid{};
		std::unique_ptr<shadow::Maps> maps;
		detail::UniqueHandle<VkSampler> samplers[2];
		detail::UniqueHandle<VkSampler> decal_sampler;
		detail::UniqueHandle<VkSampler> environment_sampler;
		detail::UniqueHandle<VkSampler> split_sampler;
		detail::UniqueHandle<VkSampler> lightmap_sampler;
		detail::UniqueHandle<VkSampler> spark_sampler;
		VmaBuffer spark_instances;
		std::size_t spark_capacity = 0;
		SparkCloud spark_cloud;
		std::vector<std::optional<SparkPictureGroup>> spark_groups;
		std::filesystem::path spark_shader_path;
		detail::UniqueHandle<VkShaderModule> spark_shader;
		std::array<detail::UniqueHandle<VkPipeline>, 2> spark_pipelines;
		VmaBuffer line_vertices;
		std::size_t line_capacity = 0;
		std::vector<LineVertex> line_scratch;
		std::size_t line_tested = 0;
		detail::UniqueHandle<VkShaderModule> line_shader;
		detail::UniqueHandle<VkPipelineLayout> line_pipeline_layout;
		detail::UniqueHandle<VkPipeline> line_behind_pipeline;
		detail::UniqueHandle<VkPipeline> line_over_pipeline;
		detail::UniqueHandle<VkDescriptorSetLayout> frame_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> material_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> joints_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> spark_picture_layout;
		detail::UniqueHandle<VkPipelineLayout> pipeline_layout;
		detail::UniqueHandle<VkPipelineLayout> spark_pipeline_layout;
		detail::UniqueHandle<VkShaderModule> shader;
		detail::UniqueHandle<VkPipeline> opaque_pipeline;
		detail::UniqueHandle<VkPipeline> masked_pipeline;
		detail::UniqueHandle<VkPipeline> blended_pipeline;
		detail::UniqueHandle<VkPipeline> baked_pipeline;
		detail::UniqueHandle<VkPipeline> masked_baked_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_opaque_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_masked_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_blended_pipeline;
		detail::UniqueHandle<VkPipeline> probed_pipeline;
		detail::UniqueHandle<VkPipeline> masked_probed_pipeline;
		detail::UniqueHandle<VkPipeline> blended_probed_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_probed_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_masked_probed_pipeline;
		detail::UniqueHandle<VkPipeline> skinned_blended_probed_pipeline;
		detail::UniqueHandle<VkPipeline> prepass_opaque_pipeline;
		detail::UniqueHandle<VkPipeline> prepass_masked_pipeline;
		detail::UniqueHandle<VkPipeline> prepass_skinned_opaque_pipeline;
		detail::UniqueHandle<VkPipeline> prepass_skinned_masked_pipeline;
		VmaImage prepass_depth;
		detail::UniqueHandle<VkImageView> prepass_depth_view;
		VmaImage prepass_surfaces;
		detail::UniqueHandle<VkImageView> prepass_surfaces_view;
		VmaImage prepass_material;
		detail::UniqueHandle<VkImageView> prepass_material_view;
		detail::UniqueHandle<VkShaderModule> occlusion_shader;
		detail::UniqueHandle<VkDescriptorSetLayout> occlusion_numbers_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> occlusion_prepass_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> occlusion_raw_layout;
		detail::UniqueHandle<VkPipelineLayout> occlusion_estimate_layout;
		detail::UniqueHandle<VkPipelineLayout> occlusion_blur_layout;
		detail::UniqueHandle<VkPipeline> occlusion_estimate_pipeline;
		detail::UniqueHandle<VkPipeline> occlusion_blur_pipeline;
		VmaBuffer occlusion_tuning;
		VmaImage occlusion_raw;
		detail::UniqueHandle<VkImageView> occlusion_raw_view;
		VmaImage occlusion_done;
		detail::UniqueHandle<VkImageView> occlusion_done_view;
		VkDescriptorSet occlusion_numbers_set = VK_NULL_HANDLE;
		VkDescriptorSet occlusion_prepass_set = VK_NULL_HANDLE;
		VkDescriptorSet occlusion_raw_set = VK_NULL_HANDLE;
		detail::UniqueHandle<VkShaderModule> reflection_shader;
		detail::UniqueHandle<VkDescriptorSetLayout> reflection_numbers_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> reflection_mirror_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> reflection_prepass_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> reflection_source_layout;
		detail::UniqueHandle<VkPipelineLayout> reflection_trace_layout;
		detail::UniqueHandle<VkPipelineLayout> reflection_filter_layout;
		detail::UniqueHandle<VkPipeline> reflection_trace_pipeline;
		detail::UniqueHandle<VkPipeline> reflection_average_pipeline;
		detail::UniqueHandle<VkPipeline> reflection_upsample_pipeline;
		VmaBuffer reflection_tuning;
		VmaImage reflection_raw;
		detail::UniqueHandle<VkImageView> reflection_raw_view;
		VmaImage reflection_averaged;
		detail::UniqueHandle<VkImageView> reflection_averaged_view;
		VmaImage reflection_done;
		detail::UniqueHandle<VkImageView> reflection_done_view;
		VkDescriptorSet reflection_numbers_set = VK_NULL_HANDLE;
		VkDescriptorSet reflection_mirror_set = VK_NULL_HANDLE;
		VkDescriptorSet reflection_prepass_set = VK_NULL_HANDLE;
		VkDescriptorSet reflection_raw_set = VK_NULL_HANDLE;
		VkDescriptorSet reflection_averaged_set = VK_NULL_HANDLE;

		detail::UniqueHandle<VkShaderModule> haze_shader;
		detail::UniqueHandle<VkDescriptorSetLayout> haze_numbers_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> haze_air_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> haze_depth_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> haze_source_layout;
		detail::UniqueHandle<VkPipelineLayout> haze_march_layout;
		detail::UniqueHandle<VkPipelineLayout> haze_apply_layout;
		detail::UniqueHandle<VkPipelineLayout> haze_average_layout;
		detail::UniqueHandle<VkPipeline> haze_march_pipeline;
		detail::UniqueHandle<VkPipeline> haze_apply_pipeline;
		detail::UniqueHandle<VkPipeline> haze_average_pipeline;
		VmaBuffer haze_tuning;
		VmaImage haze_raw;
		detail::UniqueHandle<VkImageView> haze_raw_view;
		VmaImage haze_averaged;
		detail::UniqueHandle<VkImageView> haze_averaged_view;
		VkDescriptorSet haze_numbers_set = VK_NULL_HANDLE;
		VkDescriptorSet haze_air_set = VK_NULL_HANDLE;
		VkDescriptorSet haze_depth_set = VK_NULL_HANDLE;
		VkDescriptorSet haze_raw_set = VK_NULL_HANDLE;

		detail::UniqueHandle<VkShaderModule> focus_shader;
		detail::UniqueHandle<VkDescriptorSetLayout> focus_numbers_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> focus_texture_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> focus_depth_layout;
		detail::UniqueHandle<VkPipelineLayout> focus_across_layout;
		detail::UniqueHandle<VkPipelineLayout> focus_down_layout;
		detail::UniqueHandle<VkPipelineLayout> focus_over_layout;
		detail::UniqueHandle<VkPipeline> focus_across_pipeline;
		detail::UniqueHandle<VkPipeline> focus_down_pipeline;
		detail::UniqueHandle<VkPipeline> focus_over_pipeline;
		detail::UniqueHandle<VkSampler> focus_sampler;
		VmaBuffer focus_tuning;
		VmaImage focus_across;
		detail::UniqueHandle<VkImageView> focus_across_view;
		VmaImage focus_down;
		detail::UniqueHandle<VkImageView> focus_down_view;
		VkDescriptorSet focus_numbers_set = VK_NULL_HANDLE;
		VkDescriptorSet focus_picture_set = VK_NULL_HANDLE;
		VkDescriptorSet focus_depth_set = VK_NULL_HANDLE;
		VkDescriptorSet focus_across_set = VK_NULL_HANDLE;
		VkDescriptorSet focus_down_set = VK_NULL_HANDLE;
		SceneNumericBuffers numeric;
		detail::UniqueHandle<VkDescriptorPool> descriptor_pool;
		VkDescriptorSet frame_set = VK_NULL_HANDLE;
		VkDescriptorSet joints_set = VK_NULL_HANDLE;
		std::vector<GpuMesh> meshes;
		std::vector<std::optional<StrewHeld>> strew_held;
		std::vector<StrewRun> strew_picture;
		std::array<std::vector<StrewRun>, STREW_MAPS> strew_casts;
		StrewReadback strew_draw;
		std::vector<UploadedTexture> textures;
		std::vector<GpuMaterial> materials;
		std::vector<decal::Key> decal_keys;
		std::vector<std::array<std::uint32_t, 4>> decal_spots;
		std::pair<std::uint32_t, std::uint32_t> decal_size{decal::CELL, decal::CELL};
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		bool depth_started = false;
		bool prepass_created = false;
		bool prepass_started = false;
		bool occlusion_created = false;
		bool occlusion_started = false;
		bool occlusion_bound = false;
		std::uint32_t occlusion_width = 0;
		std::uint32_t occlusion_height = 0;
		bool reflection_created = false;
		bool reflection_started = false;
		bool reflection_bound = false;
		std::uint32_t reflection_width = 0;
		std::uint32_t reflection_height = 0;
		bool haze_created = false;
		bool haze_started = false;
		std::uint32_t haze_width = 0;
		std::uint32_t haze_height = 0;
		bool focus_created = false;
		bool focus_started = false;
		std::uint32_t focus_width = 0;
		std::uint32_t focus_height = 0;
		bool depth_shader_read = false;

		Impl() = default;
		Impl(const Impl&) = delete;
		Impl(Impl&&) = delete;
		Impl& operator=(const Impl&) = delete;
		Impl& operator=(Impl&&) = delete;

		~Impl() {
			if (gpu != nullptr && command_pool != VK_NULL_HANDLE) {
				vkDestroyCommandPool(gpu->device(), command_pool, nullptr);
			}
		}
	};

	namespace {
		/// the exact widening of one half-precision bit pattern into f32.
		[[nodiscard]] float half_into(std::uint16_t bits) {
			const auto sign = static_cast<float>((bits & 0x8000U) != 0U ? -1.0 : 1.0);
			const std::uint32_t exponent = (static_cast<std::uint32_t>(bits) >> 10U) & 0x1FU;
			const std::uint32_t mantissa = static_cast<std::uint32_t>(bits) & 0x03FFU;
			if (exponent == 0U) {
				return sign * std::ldexp(static_cast<float>(mantissa), -24);
			}
			if (exponent == 0x1FU) {
				if (mantissa == 0U) {
					return sign * INFINITY;
				}
				return std::bit_cast<float>(0x7F800000U | (mantissa << 13U) |
											((bits & 0x8000U) != 0U ? 0x80000000U : 0U));
			}
			return sign * std::ldexp(static_cast<float>(1024U + mantissa), static_cast<int>(exponent) - 25);
		}

		/// one tight copy of a shader-readable image, with its layout put back.
		[[nodiscard]] Result<std::vector<std::uint8_t>> copied_image(const SceneRenderer::Impl& impl, VkImage image,
																	 VkImageAspectFlags aspect, std::uint32_t width,
																	 std::uint32_t height, std::size_t bytes,
																	 const char* action) {
			const Gpu& gpu = *impl.gpu;
			VmaAllocator allocator = gpu.allocator();
			auto readback = vma_detail::buffer(allocator, nullptr, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, action);
			if (!readback) {
				return std::unexpected(readback.error());
			}
			if (const VkResult result = vkResetCommandBuffer(impl.command, 0); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("resetting the numeric copy", result));
			}
			VkCommandBufferBeginInfo begin{};
			begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
			begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
			if (const VkResult result = vkBeginCommandBuffer(impl.command, &begin); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("beginning the numeric copy", result));
			}
			vkutil::image_barrier(impl.command, image, aspect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
								  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
								  VK_ACCESS_2_TRANSFER_READ_BIT);
			VkBufferImageCopy copy{};
			copy.imageSubresource = {
				.aspectMask = aspect,
				.mipLevel = 0,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			copy.imageExtent = {.width = width, .height = height, .depth = 1};
			vkCmdCopyImageToBuffer(impl.command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback->get(), 1,
								   &copy);
			vkutil::image_barrier(impl.command, image, aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
								  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
								  VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
								  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			if (const VkResult result = vkEndCommandBuffer(impl.command); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("ending the numeric copy", result));
			}
			if (auto submitted =
					vkutil::submit_and_wait(gpu.graphics_queue(), impl.command, "submitting the numeric copy");
				!submitted) {
				return std::unexpected(submitted.error());
			}
			vmaInvalidateAllocation(allocator, readback->allocation(), 0, VK_WHOLE_SIZE);
			void* mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, readback->allocation(), &mapped);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the numeric copy", result));
			}
			std::vector<std::uint8_t> out(bytes);
			std::memcpy(out.data(), mapped, bytes);
			vmaUnmapMemory(allocator, readback->allocation());
			return out;
		}

		/// every decal atlas mip in one synchronous copy, tight rows exactly as the cpu plan writes them.
		[[nodiscard]] Result<DecalAtlasReadback> copied_decal_atlas(const SceneRenderer::Impl& impl) {
			const Gpu& gpu = *impl.gpu;
			VmaAllocator allocator = gpu.allocator();
			DecalAtlasReadback out{.width = impl.decal_size.first, .height = impl.decal_size.second, .levels = {}};
			std::size_t total = 0;
			for (std::uint32_t level = 0; level < decal::LEVELS; ++level) {
				const std::uint32_t width = std::max(1U, out.width >> level);
				const std::uint32_t height = std::max(1U, out.height >> level);
				const std::size_t bytes = static_cast<std::size_t>(width) * height * 4U;
				out.levels.emplace_back(bytes);
				total += bytes;
			}
			auto readback = vma_detail::buffer(allocator, nullptr, total, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
											   "creating the decal atlas readback");
			if (!readback) {
				return std::unexpected(readback.error());
			}
			if (const VkResult result = vkResetCommandBuffer(impl.command, 0); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("resetting the decal atlas readback", result));
			}
			VkCommandBufferBeginInfo begin{};
			begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
			begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
			if (const VkResult result = vkBeginCommandBuffer(impl.command, &begin); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("beginning the decal atlas readback", result));
			}
			vkutil::image_barrier(impl.command, impl.decal_atlas.image.get(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, decal::LEVELS, 1);
			std::size_t offset = 0;
			std::array<VkBufferImageCopy, decal::LEVELS> copies{};
			for (std::uint32_t level = 0; level < decal::LEVELS; ++level) {
				copies[level].bufferOffset = offset;
				copies[level].imageSubresource = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
					.mipLevel = level,
					.baseArrayLayer = 0,
					.layerCount = 1,
				};
				const std::uint32_t width = std::max(1U, out.width >> level);
				const std::uint32_t height = std::max(1U, out.height >> level);
				copies[level].imageExtent = {.width = width, .height = height, .depth = 1};
				offset += out.levels[level].size();
			}
			vkCmdCopyImageToBuffer(impl.command, impl.decal_atlas.image.get(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
								   readback->get(), decal::LEVELS, copies.data());
			vkutil::image_barrier(impl.command, impl.decal_atlas.image.get(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  decal::LEVELS, 1);
			if (const VkResult result = vkEndCommandBuffer(impl.command); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("ending the decal atlas readback", result));
			}
			if (auto submitted =
					vkutil::submit_and_wait(gpu.graphics_queue(), impl.command, "submitting the decal atlas readback");
				!submitted) {
				return std::unexpected(submitted.error());
			}
			vmaInvalidateAllocation(allocator, readback->allocation(), 0, VK_WHOLE_SIZE);
			void* mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, readback->allocation(), &mapped);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the decal atlas readback", result));
			}
			offset = 0;
			for (auto& level : out.levels) {
				std::memcpy(level.data(), static_cast<const std::uint8_t*>(mapped) + offset, level.size());
				offset += level.size();
			}
			vmaUnmapMemory(allocator, readback->allocation());
			return out;
		}

		[[nodiscard]] std::uint32_t little_u32(const std::uint8_t* bytes) {
			return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U) |
				   (static_cast<std::uint32_t>(bytes[2]) << 16U) | (static_cast<std::uint32_t>(bytes[3]) << 24U);
		}

		[[nodiscard]] std::uint16_t little_u16(const std::uint8_t* bytes) {
			return static_cast<std::uint16_t>(static_cast<std::uint32_t>(bytes[0]) |
											  (static_cast<std::uint32_t>(bytes[1]) << 8U));
		}

		/// the first words of one host-visible gpu-written buffer, after the synchronous frame.
		[[nodiscard]] Result<std::vector<std::uint32_t>> buffer_words(const SceneRenderer::Impl& impl,
																	  const VmaBuffer& buffer, std::uint32_t count,
																	  const char* action) {
			VmaAllocator allocator = impl.gpu->allocator();
			const std::size_t bytes = static_cast<std::size_t>(count) * 4U;
			vmaInvalidateAllocation(allocator, buffer.allocation(), 0, bytes);
			void* mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, buffer.allocation(), &mapped); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(action, result));
			}
			std::vector<std::uint32_t> out(count);
			std::memcpy(out.data(), mapped, bytes);
			vmaUnmapMemory(allocator, buffer.allocation());
			return out;
		}

		/// writes host bytes into one persistently mapped cover buffer.
		[[nodiscard]] Result<> write_host_buffer(VmaAllocator allocator, const VmaBuffer& buffer, const void* data,
												 std::size_t bytes, const char* action) {
			void* mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, buffer.allocation(), &mapped); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(action, result));
			}
			std::memcpy(mapped, data, bytes);
			vmaUnmapMemory(allocator, buffer.allocation());
			if (const VkResult result = vmaFlushAllocation(allocator, buffer.allocation(), 0, bytes);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(action, result));
			}
			return {};
		}

		/// builds the two particle pipelines on the first cloud, warning and drawing none when they do not build.
		inline void spark_ensure_pipelines(SceneRenderer::Impl& impl) {
			if (impl.spark_pipelines[0] && impl.spark_pipelines[1]) {
				return;
			}
			const auto complaint = [](const core::Error& error) {
				COLBY_WARN("no particles will be drawn", core::field("complaint", error.to_string()));
			};
			VkDevice device = impl.gpu->device();
			if (!impl.spark_shader) {
				auto loaded = shader::create_shader_module(device, impl.spark_shader_path);
				if (!loaded) {
					complaint(loaded.error());
					return;
				}
				impl.spark_shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *loaded);
			}
			if (!impl.spark_pipeline_layout) {
				const std::array layouts{impl.frame_layout.get(), impl.spark_picture_layout.get()};
				VkPipelineLayoutCreateInfo info{};
				info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
				info.setLayoutCount = static_cast<std::uint32_t>(layouts.size());
				info.pSetLayouts = layouts.data();
				VkPipelineLayout held = VK_NULL_HANDLE;
				if (const VkResult result = vkCreatePipelineLayout(device, &info, nullptr, &held);
					result != VK_SUCCESS) {
					complaint(detail::vk_error("creating the particle pipeline layout", result));
					return;
				}
				impl.spark_pipeline_layout =
					vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held);
			}
			auto additive = spark_pipeline(device, impl.spark_pipeline_layout.get(), impl.spark_shader.get(), true);
			if (!additive) {
				complaint(additive.error());
				return;
			}
			auto alpha = spark_pipeline(device, impl.spark_pipeline_layout.get(), impl.spark_shader.get(), false);
			if (!alpha) {
				complaint(alpha.error());
				return;
			}
			impl.spark_pipelines[0] = std::move(*additive);
			impl.spark_pipelines[1] = std::move(*alpha);
		}

		/// makes one particle picture descriptor set, or remakes it when its texture upload moved.
		[[nodiscard]] inline Result<> spark_bind_picture(SceneRenderer::Impl& impl, std::uint32_t slot) {
			if (slot >= impl.textures.size() || !impl.textures[slot].view) {
				return {};
			}
			if (impl.spark_groups.size() <= slot) {
				impl.spark_groups.resize(static_cast<std::size_t>(slot) + 1U);
			}
			const std::uint32_t revision = impl.textures[slot].revision;
			auto& group = impl.spark_groups[slot];
			if (group && group->revision == revision) {
				return {};
			}
			auto sets = vkutil::descriptor_sets(impl.gpu->device(), impl.descriptor_pool.get(),
												{impl.spark_picture_layout.get()}, "allocating a particle picture set");
			if (!sets) {
				return std::unexpected(sets.error());
			}
			VkDescriptorSet set = (*sets)[0];
			vkutil::write_image_descriptor(impl.gpu->device(), set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.textures[slot].view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(impl.gpu->device(), set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
										   impl.spark_sampler.get());
			if (group && group->set != VK_NULL_HANDLE) {
				VkDescriptorSet old = group->set;
				vkFreeDescriptorSets(impl.gpu->device(), impl.descriptor_pool.get(), 1, &old);
			}
			group = SparkPictureGroup{.set = set, .revision = revision};
			return {};
		}

		inline void line_push(std::vector<LineVertex>& scratch, const Vec3& position, const Vec3& color) {
			scratch.push_back(LineVertex{
				.position = {position.x, position.y, position.z},
				.color = {color.x, color.y, color.z},
			});
		}

		inline void line_push_line(std::vector<LineVertex>& scratch, const core::abi::debug::Line& line) {
			line_push(scratch, line.from, line.color);
			line_push(scratch, line.to, line.color);
		}

		/// rust Lines::upload: ordinary lines first in table order, then the always-on-top ones.
		[[nodiscard]] inline Result<> line_upload(SceneRenderer::Impl& impl, const SceneDescription& scene) {
			impl.line_scratch.clear();
			impl.line_tested = 0;
			for (const core::abi::debug::Line& line : scene.debug.lines()) {
				if (!line.on_top) {
					line_push_line(impl.line_scratch, line);
				}
			}
			impl.line_tested = impl.line_scratch.size();
			for (const core::abi::debug::Line& line : scene.debug.lines()) {
				if (line.on_top) {
					line_push_line(impl.line_scratch, line);
				}
			}
			if (impl.line_scratch.empty()) {
				return {};
			}

			const std::size_t wanted = impl.line_scratch.size();
			if (wanted > impl.line_capacity) {
				const std::size_t capacity = line_capacity_for(wanted);
				auto buffer = vma_detail::buffer(impl.gpu->allocator(), nullptr, capacity * sizeof(LineVertex),
												 static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) |
													 static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT),
												 "growing the debug lines buffer");
				if (!buffer) {
					return std::unexpected(buffer.error());
				}
				impl.line_vertices = std::move(*buffer);
				impl.line_capacity = capacity;
			}
			if (auto written =
					write_host_buffer(impl.gpu->allocator(), impl.line_vertices, impl.line_scratch.data(),
									  impl.line_scratch.size() * sizeof(LineVertex), "writing the debug line vertices");
				!written) {
				return std::unexpected(written.error());
			}
			return {};
		}

		/// rust Sparks::upload: lay the cloud out, grow the buffer only upward, write it, and bind used pictures.
		[[nodiscard]] inline Result<> spark_upload(SceneRenderer::Impl& impl, const SceneDescription& scene) {
			spark_lay_out(scene, impl.textures.size(), impl.spark_cloud);
			if (impl.spark_cloud.sorted.empty()) {
				return {};
			}

			spark_ensure_pipelines(impl);
			const std::size_t wanted = impl.spark_cloud.sorted.size();
			if (wanted > impl.spark_capacity) {
				const std::size_t capacity = std::bit_ceil(wanted);
				auto buffer = vma_detail::buffer(impl.gpu->allocator(), nullptr, capacity * sizeof(SparkInstance),
												 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "growing the particles buffer");
				if (!buffer) {
					return std::unexpected(buffer.error());
				}
				impl.spark_instances = std::move(*buffer);
				impl.spark_capacity = capacity;
			}
			if (auto written = write_host_buffer(
					impl.gpu->allocator(), impl.spark_instances, impl.spark_cloud.sorted.data(),
					impl.spark_cloud.sorted.size() * sizeof(SparkInstance), "writing the particle instances");
				!written) {
				return std::unexpected(written.error());
			}

			std::vector<std::uint32_t> pictures;
			pictures.reserve(impl.spark_cloud.runs.size());
			for (const SparkRun& run : impl.spark_cloud.runs) {
				pictures.push_back(run.texture);
			}
			for (const std::uint32_t picture : pictures) {
				if (auto bound = spark_bind_picture(impl, picture); !bound) {
					return std::unexpected(bound.error());
				}
			}
			return {};
		}

	} // namespace

	core::Result<std::unique_ptr<SceneRenderer>> SceneRenderer::create( // NOLINT(readability-function-size)
		Gpu& gpu, const std::filesystem::path& shader_path, const std::filesystem::path& shadow_shader_path,
		const std::filesystem::path& occlusion_shader_path, const std::filesystem::path& reflection_shader_path,
		const std::filesystem::path& haze_shader_path, const std::filesystem::path& focus_shader_path,
		const std::filesystem::path& cover_shader_path, std::uint32_t width, std::uint32_t height) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		impl->width = width;
		impl->height = height;
		VkDevice device = gpu.device();
		VmaAllocator allocator = gpu.allocator();

		VkCommandPoolCreateInfo pool{};
		pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		pool.queueFamilyIndex = gpu.graphics_family();
		if (const VkResult result = vkCreateCommandPool(device, &pool, nullptr, &impl->command_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the scene command pool", result));
		}
		VkCommandBufferAllocateInfo allocate{};
		allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocate.commandPool = impl->command_pool;
		allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocate.commandBufferCount = 1;
		if (const VkResult result = vkAllocateCommandBuffers(device, &allocate, &impl->command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("allocating the scene command buffer", result));
		}

		COLBY_SCENE_TAKE(impl->depth,
						 vma_detail::image(allocator, width, height, VK_FORMAT_D32_SFLOAT,
										   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) |
											   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT),
										   "creating the scene depth"));
		COLBY_SCENE_TAKE(impl->depth_view,
						 vma_detail::view(device, impl->depth.get(), VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT));
		const std::array<std::uint8_t, 7904> empty_globals{};
		COLBY_SCENE_TAKE(impl->globals_buffer,
						 vma_detail::buffer(allocator, empty_globals.data(), empty_globals.size(),
											VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "creating the scene globals"));
		const std::array<std::uint8_t, 16> zero_place{};
		COLBY_SCENE_TAKE(impl->places_buffer,
						 vma_detail::buffer(allocator, zero_place.data(),
											core::abi::MAX_ENTITIES * LIGHTMAP_PLACE_BYTES,
											VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "creating the lightmap places table"));
		COLBY_SCENE_TAKE(impl->joints_buffer,
						 vma_detail::buffer(allocator, nullptr, JOINT_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
											"creating the joints buffer"));

		constexpr std::size_t COVER_THINGS = core::abi::MAX_ENTITIES;
		COLBY_SCENE_TAKE(impl->instances_buffer,
						 vma_detail::buffer(allocator, nullptr, COVER_THINGS * COVER_PLACEMENT_BYTES,
											static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) |
												static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
											"creating the scene placements buffer"));
		constexpr auto cover_readback = static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
		COLBY_SCENE_TAKE(
			impl->cover_reaches,
			vma_detail::buffer(allocator, nullptr, COVER_THINGS * sizeof(CoverReach),
							   static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) | cover_readback,
							   "creating the cover reaches"));
		COLBY_SCENE_TAKE(
			impl->cover_kept,
			vma_detail::buffer(allocator, nullptr, COVER_THINGS * 4U,
							   static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) | cover_readback,
							   "creating the cover kept words"));
		COLBY_SCENE_TAKE(impl->cover_compacted,
						 vma_detail::buffer(allocator, nullptr, COVER_THINGS * COVER_PLACEMENT_BYTES,
											static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) |
												static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT),
											"creating the compacted cover placements"));
		COLBY_SCENE_TAKE(impl->cover_commands,
						 vma_detail::buffer(allocator, nullptr, COVER_THINGS * COVER_COMMAND_SIZE,
											static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) |
												static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) |
												cover_readback,
											"creating the cover indirect commands"));
		COLBY_SCENE_TAKE(
			impl->cover_tally,
			vma_detail::buffer(allocator, nullptr, 8,
							   static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) | cover_readback,
							   "creating the cover tally"));
		COLBY_SCENE_TAKE(impl->cover_chunks,
						 vma_detail::buffer(allocator, nullptr, (COVER_THINGS / COVER_CHUNK) * 8U,
											VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "creating the cover chunks"));
		COLBY_SCENE_TAKE(impl->cover_tuning,
						 vma_detail::buffer(allocator, nullptr, sizeof(CoverTuning), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
											"creating the cover tuning"));

		const std::vector<std::uint8_t> zeros8(8, 0);
		const std::vector<std::uint8_t> zeros4(4, 0);
		const std::vector<std::uint8_t> occlusion_bytes{0x00, 0x3C, 0x00, 0x00};
		const decal::AtlasImage initial_decals = empty_decal_atlas();
		COLBY_SCENE_TAKE(impl->decal_atlas,
						 uploaded_decal_atlas(gpu, initial_decals, "creating the empty decal atlas"));
		COLBY_SCENE_TAKE(impl->environment,
						 stand_in(gpu, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, std::vector<std::uint8_t>(48, 0),
								  "creating the environment stand-in", 6, VK_IMAGE_VIEW_TYPE_CUBE));
		COLBY_SCENE_TAKE(impl->split, stand_in(gpu, BRDF_SIDE, BRDF_SIDE, VK_FORMAT_R16G16_SFLOAT, brdf_table(),
											   "creating the split-sum table"));
		COLBY_SCENE_TAKE(impl->occlusion, stand_in(gpu, 1, 1, VK_FORMAT_R16G16_SFLOAT, occlusion_bytes,
												   "creating the occlusion stand-in"));
		COLBY_SCENE_TAKE(impl->reflections, stand_in(gpu, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, zeros8,
													 "creating the reflections stand-in"));
		COLBY_SCENE_TAKE(impl->lightmap,
						 stand_in(gpu, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, zeros8, "creating the lightmap stand-in"));
		COLBY_SCENE_TAKE(impl->probes,
						 stand_in(gpu, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, zeros8, "creating the probes stand-in"));
		COLBY_SCENE_TAKE(impl->samplers[0], make_sampler(device, VK_SAMPLER_ADDRESS_MODE_REPEAT, true, false));
		COLBY_SCENE_TAKE(impl->samplers[1], make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, true, false));
		COLBY_SCENE_TAKE(impl->decal_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false));
		COLBY_SCENE_TAKE(impl->environment_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false));
		COLBY_SCENE_TAKE(impl->split_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false));
		COLBY_SCENE_TAKE(impl->lightmap_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false, true));

		const VkShaderStageFlags fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
		const VkShaderStageFlags both = static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT) |
										static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT);
		COLBY_SCENE_TAKE(impl->frame_layout,
						 vkutil::descriptor_layout(
							 device,
							 {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, both),
							  vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(3, VK_DESCRIPTOR_TYPE_SAMPLER, fragment),
							  vkutil::binding(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(5, VK_DESCRIPTOR_TYPE_SAMPLER, fragment),
							  vkutil::binding(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(7, VK_DESCRIPTOR_TYPE_SAMPLER, fragment),
							  vkutil::binding(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
							  vkutil::binding(11, VK_DESCRIPTOR_TYPE_SAMPLER, fragment),
							  vkutil::binding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
							  vkutil::binding(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment)},
							 "creating the frame descriptor layout"));
		COLBY_SCENE_TAKE(impl->line_vertices,
						 vma_detail::buffer(allocator, nullptr, LINE_INITIAL_CAPACITY * sizeof(LineVertex),
											static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) |
												static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT),
											"creating the debug lines buffer"));
		impl->line_capacity = LINE_INITIAL_CAPACITY;
		auto loaded_lines = shader::create_shader_module(device, cover_shader_path.parent_path() / "lines.spv");
		if (!loaded_lines) {
			return std::unexpected(loaded_lines.error());
		}
		impl->line_shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *loaded_lines);
		VkPipelineLayoutCreateInfo line_layout{};
		line_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		line_layout.setLayoutCount = 1;
		const std::array<VkDescriptorSetLayout, 1> line_frame_layouts{impl->frame_layout.get()};
		line_layout.pSetLayouts = line_frame_layouts.data();
		VkPipelineLayout held_line_layout = VK_NULL_HANDLE;
		if (const VkResult result = vkCreatePipelineLayout(device, &line_layout, nullptr, &held_line_layout);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the debug lines pipeline layout", result));
		}
		impl->line_pipeline_layout =
			vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held_line_layout);
		COLBY_SCENE_TAKE(impl->line_behind_pipeline,
						 line_pipeline(device, impl->line_shader.get(), impl->line_pipeline_layout.get(), true));
		COLBY_SCENE_TAKE(impl->line_over_pipeline,
						 line_pipeline(device, impl->line_shader.get(), impl->line_pipeline_layout.get(), false));

		COLBY_SCENE_TAKE(impl->material_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
													vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, fragment),
													vkutil::binding(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
													vkutil::binding(10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, both),
													vkutil::binding(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
													vkutil::binding(12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
													vkutil::binding(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment)},
												   "creating the material descriptor layout"));
		COLBY_SCENE_TAKE(impl->joints_layout,
						 vkutil::descriptor_layout(
							 device,
							 {vkutil::binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)},
							 "creating the joints descriptor layout"));
		COLBY_SCENE_TAKE(impl->spark_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false));
		COLBY_SCENE_TAKE(impl->spark_instances,
						 vma_detail::buffer(allocator, nullptr, SPARK_INITIAL_CAPACITY * sizeof(SparkInstance),
											VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating the particles buffer"));
		impl->spark_capacity = SPARK_INITIAL_CAPACITY;
		impl->spark_shader_path = cover_shader_path.parent_path() / "sparks.spv";
		COLBY_SCENE_TAKE(impl->spark_picture_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment),
													vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, fragment)},
												   "creating the particle picture layout"));
		auto shadow_maps =
			shadow::Maps::create(gpu, impl->joints_layout.get(), impl->material_layout.get(), shadow_shader_path);
		if (!shadow_maps) {
			return std::unexpected(shadow_maps.error());
		}
		impl->maps = std::move(*shadow_maps);
		const std::array layouts{
			impl->frame_layout.get(),
			impl->material_layout.get(),
			impl->maps->sample_layout(),
			impl->joints_layout.get(),
		};
		VkPipelineLayoutCreateInfo pipeline_layout{};
		pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipeline_layout.setLayoutCount = static_cast<std::uint32_t>(layouts.size());
		pipeline_layout.pSetLayouts = layouts.data();
		VkPipelineLayout held_layout = VK_NULL_HANDLE;
		if (const VkResult result = vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &held_layout);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the scene pipeline layout", result));
		}
		impl->pipeline_layout = vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held_layout);
		auto loaded = shader::create_shader_module(device, shader_path);
		if (!loaded) {
			return std::unexpected(loaded.error());
		}
		impl->shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *loaded);
		COLBY_SCENE_TAKE(impl->opaque_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_main",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->masked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_masked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->skinned_opaque_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_main",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true));
		COLBY_SCENE_TAKE(impl->skinned_masked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_masked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true));
		COLBY_SCENE_TAKE(impl->blended_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_blended",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, false, true));
		COLBY_SCENE_TAKE(impl->skinned_blended_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_blended",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true, true));
		COLBY_SCENE_TAKE(impl->baked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_baked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->masked_baked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_masked_baked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->masked_probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_masked_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT));
		COLBY_SCENE_TAKE(impl->blended_probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_blended_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, false, true));
		COLBY_SCENE_TAKE(impl->skinned_probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true));
		COLBY_SCENE_TAKE(impl->skinned_masked_probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_masked_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true));
		COLBY_SCENE_TAKE(impl->skinned_blended_probed_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_blended_probed",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, true, true));
		COLBY_SCENE_TAKE(impl->prepass_opaque_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_prepass",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 2));
		COLBY_SCENE_TAKE(impl->prepass_masked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_prepass_masked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 2));
		COLBY_SCENE_TAKE(impl->prepass_skinned_opaque_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_prepass",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 2, true));
		COLBY_SCENE_TAKE(impl->prepass_skinned_masked_pipeline,
						 mesh_pipeline(device, impl->pipeline_layout.get(), *loaded, "fragment_prepass_masked",
									   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, 2, true));

		COLBY_SCENE_TAKE(impl->occlusion_numbers_layout,
						 vkutil::descriptor_layout(
							 device,
							 {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)},
							 "creating the occlusion numbers layout"));
		COLBY_SCENE_TAKE(impl->occlusion_prepass_layout,
						 vkutil::descriptor_layout(
							 device,
							 {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
							  vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT)},
							 "creating the occlusion prepass layout"));
		COLBY_SCENE_TAKE(impl->occlusion_raw_layout,
						 vkutil::descriptor_layout(
							 device,
							 {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT)},
							 "creating the occlusion raw layout"));
		const auto occlusion_layout = [device](const std::vector<VkDescriptorSetLayout>& layouts, const char* action) {
			VkPipelineLayoutCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
			info.setLayoutCount = static_cast<std::uint32_t>(layouts.size());
			info.pSetLayouts = layouts.data();
			VkPipelineLayout held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreatePipelineLayout(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return core::Result<detail::UniqueHandle<VkPipelineLayout>>(
					std::unexpected(detail::vk_error(action, result)));
			}
			return core::Result<detail::UniqueHandle<VkPipelineLayout>>(
				vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held));
		};
		COLBY_SCENE_TAKE(impl->occlusion_estimate_layout,
						 occlusion_layout({impl->occlusion_numbers_layout.get(), impl->occlusion_prepass_layout.get()},
										  "creating the occlusion estimate layout"));
		COLBY_SCENE_TAKE(impl->occlusion_blur_layout,
						 occlusion_layout({impl->occlusion_numbers_layout.get(), impl->occlusion_prepass_layout.get(),
										   impl->occlusion_raw_layout.get()},
										  "creating the occlusion blur layout"));
		auto occlusion_loaded = shader::create_shader_module(device, occlusion_shader_path);
		if (!occlusion_loaded) {
			return std::unexpected(occlusion_loaded.error());
		}
		impl->occlusion_shader =
			vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *occlusion_loaded);
		COLBY_SCENE_TAKE(
			impl->occlusion_estimate_pipeline,
			screen_pipeline(device, impl->occlusion_estimate_layout.get(), *occlusion_loaded, "fragment_estimate"));
		COLBY_SCENE_TAKE(impl->occlusion_blur_pipeline, screen_pipeline(device, impl->occlusion_blur_layout.get(),
																		*occlusion_loaded, "fragment_blur"));
		const std::array<std::uint8_t, 80> empty_tuning{};
		COLBY_SCENE_TAKE(impl->occlusion_tuning,
						 vma_detail::buffer(allocator, empty_tuning.data(), empty_tuning.size(),
											VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "creating the occlusion tuning"));

		const VkShaderStageFlags fragment_only = VK_SHADER_STAGE_FRAGMENT_BIT;
		COLBY_SCENE_TAKE(
			impl->reflection_numbers_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, fragment_only)},
									  "creating the reflection numbers layout"));
		COLBY_SCENE_TAKE(
			impl->reflection_mirror_layout,
			vkutil::descriptor_layout(device,
									  {vkutil::binding(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, fragment_only),
									   vkutil::binding(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only),
									   vkutil::binding(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only),
									   vkutil::binding(6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the reflection mirror layout"));
		COLBY_SCENE_TAKE(
			impl->reflection_prepass_layout,
			vkutil::descriptor_layout(device,
									  {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only),
									   vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the reflection prepass layout"));
		COLBY_SCENE_TAKE(
			impl->reflection_source_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the reflection source layout"));
		COLBY_SCENE_TAKE(impl->reflection_trace_layout,
						 occlusion_layout({impl->frame_layout.get(), impl->reflection_mirror_layout.get(),
										   impl->maps->sample_layout()},
										  "creating the reflection trace layout"));
		COLBY_SCENE_TAKE(impl->reflection_filter_layout,
						 occlusion_layout({impl->reflection_numbers_layout.get(), impl->reflection_prepass_layout.get(),
										   impl->reflection_source_layout.get()},
										  "creating the reflection filter layout"));
		auto reflection_loaded = shader::create_shader_module(device, reflection_shader_path);
		if (!reflection_loaded) {
			return std::unexpected(reflection_loaded.error());
		}
		impl->reflection_shader =
			vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *reflection_loaded);
		COLBY_SCENE_TAKE(impl->reflection_trace_pipeline,
						 screen_pipeline(device, impl->reflection_trace_layout.get(), *loaded, "fragment_reflections",
										 VK_FORMAT_R16G16B16A16_SFLOAT, "vertex_sky"));
		COLBY_SCENE_TAKE(impl->reflection_average_pipeline,
						 screen_pipeline(device, impl->reflection_filter_layout.get(), *reflection_loaded,
										 "fragment_average", VK_FORMAT_R16G16B16A16_SFLOAT));
		COLBY_SCENE_TAKE(impl->reflection_upsample_pipeline,
						 screen_pipeline(device, impl->reflection_filter_layout.get(), *reflection_loaded,
										 "fragment_upsample", VK_FORMAT_R16G16B16A16_SFLOAT));
		const std::array<std::uint8_t, 96> empty_reflection_tuning{};
		COLBY_SCENE_TAKE(impl->reflection_tuning,
						 vma_detail::buffer(allocator, empty_reflection_tuning.data(), empty_reflection_tuning.size(),
											VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "creating the reflection tuning"));

		COLBY_SCENE_TAKE(
			impl->haze_numbers_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, fragment_only)},
									  "creating the haze numbers layout"));
		COLBY_SCENE_TAKE(
			impl->haze_air_layout,
			vkutil::descriptor_layout(device,
									  {vkutil::binding(7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, fragment_only),
									   vkutil::binding(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only),
									   vkutil::binding(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the haze air layout"));
		COLBY_SCENE_TAKE(
			impl->haze_depth_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the haze depth layout"));
		COLBY_SCENE_TAKE(
			impl->haze_source_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the haze source layout"));
		COLBY_SCENE_TAKE(
			impl->haze_march_layout,
			occlusion_layout({impl->frame_layout.get(), impl->haze_air_layout.get(), impl->maps->sample_layout()},
							 "creating the haze march layout"));
		COLBY_SCENE_TAKE(impl->haze_apply_layout,
						 occlusion_layout({impl->frame_layout.get(), impl->haze_air_layout.get()},
										  "creating the haze apply layout"));
		COLBY_SCENE_TAKE(impl->haze_average_layout,
						 occlusion_layout({impl->haze_numbers_layout.get(), impl->haze_depth_layout.get(),
										   impl->haze_source_layout.get()},
										  "creating the haze average layout"));
		auto haze_loaded = shader::create_shader_module(device, haze_shader_path);
		if (!haze_loaded) {
			return std::unexpected(haze_loaded.error());
		}
		impl->haze_shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *haze_loaded);
		COLBY_SCENE_TAKE(impl->haze_march_pipeline,
						 screen_pipeline(device, impl->haze_march_layout.get(), *loaded, "fragment_haze",
										 VK_FORMAT_R16G16B16A16_SFLOAT, "vertex_sky"));
		COLBY_SCENE_TAKE(impl->haze_apply_pipeline,
						 screen_pipeline(device, impl->haze_apply_layout.get(), *loaded, "fragment_haze_apply",
										 VK_FORMAT_R16G16B16A16_SFLOAT, "vertex_sky",
										 std::make_pair(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA),
										 true));
		COLBY_SCENE_TAKE(impl->haze_average_pipeline,
						 screen_pipeline(device, impl->haze_average_layout.get(), *haze_loaded, "fragment_average",
										 VK_FORMAT_R16G16B16A16_SFLOAT));
		const std::array<std::uint8_t, 48> empty_haze_tuning{};
		COLBY_SCENE_TAKE(impl->haze_tuning,
						 vma_detail::buffer(allocator, empty_haze_tuning.data(), empty_haze_tuning.size(),
											VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "creating the haze tuning"));

		COLBY_SCENE_TAKE(
			impl->focus_numbers_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, fragment_only)},
									  "creating the focus numbers layout"));
		COLBY_SCENE_TAKE(impl->focus_texture_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only),
													vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, fragment_only)},
												   "creating the focus texture layout"));
		COLBY_SCENE_TAKE(
			impl->focus_depth_layout,
			vkutil::descriptor_layout(device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fragment_only)},
									  "creating the focus depth layout"));
		COLBY_SCENE_TAKE(impl->focus_across_layout,
						 occlusion_layout({impl->focus_numbers_layout.get(), impl->focus_texture_layout.get(),
										   impl->focus_depth_layout.get()},
										  "creating the focus across layout"));
		COLBY_SCENE_TAKE(impl->focus_down_layout,
						 occlusion_layout({impl->focus_numbers_layout.get(), impl->focus_texture_layout.get()},
										  "creating the focus down layout"));
		COLBY_SCENE_TAKE(impl->focus_over_layout,
						 occlusion_layout({impl->focus_numbers_layout.get(), impl->focus_texture_layout.get(),
										   impl->focus_depth_layout.get()},
										  "creating the focus over layout"));
		auto focus_loaded = shader::create_shader_module(device, focus_shader_path);
		if (!focus_loaded) {
			return std::unexpected(focus_loaded.error());
		}
		impl->focus_shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *focus_loaded);
		COLBY_SCENE_TAKE(impl->focus_across_pipeline,
						 screen_pipeline(device, impl->focus_across_layout.get(), *focus_loaded, "fragment_across",
										 VK_FORMAT_R16G16B16A16_SFLOAT));
		COLBY_SCENE_TAKE(impl->focus_down_pipeline,
						 screen_pipeline(device, impl->focus_down_layout.get(), *focus_loaded, "fragment_down",
										 VK_FORMAT_R16G16B16A16_SFLOAT));
		COLBY_SCENE_TAKE(impl->focus_over_pipeline,
						 screen_pipeline(device, impl->focus_over_layout.get(), *focus_loaded, "fragment_over",
										 VK_FORMAT_R16G16B16A16_SFLOAT, "vertex_screen",
										 std::make_pair(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA),
										 true));
		COLBY_SCENE_TAKE(impl->focus_sampler,
						 make_sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false, false));
		const std::array<std::uint8_t, 48> empty_focus_tuning{};
		COLBY_SCENE_TAKE(impl->focus_tuning,
						 vma_detail::buffer(allocator, empty_focus_tuning.data(), empty_focus_tuning.size(),
											VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, "creating the focus tuning"));

		const VkShaderStageFlags compute = VK_SHADER_STAGE_COMPUTE_BIT;
		COLBY_SCENE_TAKE(impl->cover_first_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, compute),
													vkutil::binding(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, compute),
													vkutil::binding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, compute)},
												   "creating the cover first layout"));
		COLBY_SCENE_TAKE(impl->cover_next_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, compute),
													vkutil::binding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, compute),
													vkutil::binding(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, compute),
													vkutil::binding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, compute)},
												   "creating the cover next layout"));
		COLBY_SCENE_TAKE(impl->cover_lists_layout,
						 vkutil::descriptor_layout(device,
												   {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, compute),
													vkutil::binding(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, compute),
													vkutil::binding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute),
													vkutil::binding(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, compute)},
												   "creating the cover lists layout"));
		COLBY_SCENE_TAKE(
			impl->cover_first_pipeline_layout,
			occlusion_layout({impl->cover_first_layout.get()}, "creating the cover first pipeline layout"));
		COLBY_SCENE_TAKE(impl->cover_next_pipeline_layout,
						 occlusion_layout({impl->cover_next_layout.get()}, "creating the cover next pipeline layout"));
		COLBY_SCENE_TAKE(
			impl->cover_lists_pipeline_layout,
			occlusion_layout({impl->cover_lists_layout.get()}, "creating the cover lists pipeline layout"));
		auto cover_loaded = shader::create_shader_module(device, cover_shader_path);
		if (!cover_loaded) {
			return std::unexpected(cover_loaded.error());
		}
		impl->cover_shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *cover_loaded);
		COLBY_SCENE_TAKE(impl->cover_first_pipeline, compute_pipeline(device, impl->cover_first_pipeline_layout.get(),
																	  *cover_loaded, "pyramid_first"));
		COLBY_SCENE_TAKE(impl->cover_next_pipeline, compute_pipeline(device, impl->cover_next_pipeline_layout.get(),
																	 *cover_loaded, "pyramid_next"));
		COLBY_SCENE_TAKE(impl->cover_test_pipeline,
						 compute_pipeline(device, impl->cover_lists_pipeline_layout.get(), *cover_loaded, "test"));
		COLBY_SCENE_TAKE(impl->cover_count_pipeline,
						 compute_pipeline(device, impl->cover_lists_pipeline_layout.get(), *cover_loaded, "count"));
		COLBY_SCENE_TAKE(impl->cover_gather_pipeline,
						 compute_pipeline(device, impl->cover_lists_pipeline_layout.get(), *cover_loaded, "gather"));
		COLBY_SCENE_TAKE(impl->cover_compact_pipeline,
						 compute_pipeline(device, impl->cover_lists_pipeline_layout.get(), *cover_loaded, "compact"));

		const auto power_two = [](std::uint32_t value) {
			std::uint32_t out = 1;
			while (out < value) {
				out <<= 1U;
			}
			return out;
		};
		const std::uint32_t pyramid_width = power_two(std::max(1U, (width + 1U) / 2U));
		const std::uint32_t pyramid_height = power_two(std::max(1U, (height + 1U) / 2U));
		const std::uint32_t pyramid_side = std::max(pyramid_width, pyramid_height);
		impl->cover_pyramid_levels = pyramid_side == 0 ? 1 : 32U - std::countl_zero(pyramid_side);
		(void)cover_levels_over(width, height);
		COLBY_SCENE_TAKE(impl->cover_pyramid,
						 vma_detail::image(allocator, pyramid_width, pyramid_height, VK_FORMAT_R32_SFLOAT,
										   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) |
											   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
											   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
										   "creating the cover pyramid", impl->cover_pyramid_levels));
		for (std::uint32_t level = 0; level < impl->cover_pyramid_levels; ++level) {
			auto view = mip_view(device, impl->cover_pyramid.get(), VK_FORMAT_R32_SFLOAT, level);
			if (!view) {
				return std::unexpected(view.error());
			}
			impl->cover_level_views.push_back(std::move(*view));
		}
		COLBY_SCENE_TAKE(impl->cover_all_view, vma_detail::view(device, impl->cover_pyramid.get(), VK_FORMAT_R32_SFLOAT,
																VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D,
																impl->cover_pyramid_levels));
		for (std::uint32_t level = 1; level < impl->cover_pyramid_levels; ++level) {
			const CoverLevel number{.index = level, .spare = {0, 0, 0}};
			auto held = vma_detail::buffer(allocator, &number, sizeof(number), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
										   "creating a cover level number");
			if (!held) {
				return std::unexpected(held.error());
			}
			impl->cover_level_numbers.push_back(std::move(*held));
		}

		const std::array pool_sizes{
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 192},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 256},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1024},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 64},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 512},
		};
		VkDescriptorPoolCreateInfo pool_info{};
		pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
		pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
		pool_info.maxSets = 512;
		pool_info.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
		pool_info.pPoolSizes = pool_sizes.data();
		VkDescriptorPool held_pool = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateDescriptorPool(device, &pool_info, nullptr, &held_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the scene descriptor pool", result));
		}
		impl->descriptor_pool = vkutil::device_handle<VkDescriptorPool, vkDestroyDescriptorPool>(device, held_pool);
		const std::vector<VkDescriptorSetLayout> set_layouts{
			impl->frame_layout.get(),
			impl->joints_layout.get(),
			impl->occlusion_numbers_layout.get(),
			impl->reflection_numbers_layout.get(),
			impl->haze_numbers_layout.get(),
			impl->haze_depth_layout.get(),
			impl->focus_numbers_layout.get(),
			impl->focus_depth_layout.get(),
		};
		auto sets = vkutil::descriptor_sets(device, impl->descriptor_pool.get(), set_layouts,
											"allocating the scene frame sets");
		if (!sets) {
			return std::unexpected(sets.error());
		}
		impl->frame_set = (*sets)[0];
		impl->joints_set = (*sets)[1];
		impl->occlusion_numbers_set = (*sets)[2];
		impl->reflection_numbers_set = (*sets)[3];
		impl->haze_numbers_set = (*sets)[4];
		impl->haze_depth_set = (*sets)[5];
		impl->focus_numbers_set = (*sets)[6];
		impl->focus_depth_set = (*sets)[7];
		vkutil::write_buffer_descriptor(device, impl->frame_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->globals_buffer.get(), sizeof(Globals));
		vkutil::write_image_descriptor(device, impl->frame_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->decal_atlas.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->decal_atlas.second_view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 3, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->decal_sampler.get());
		vkutil::write_image_descriptor(device, impl->frame_set, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->environment.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 5, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->environment_sampler.get());
		vkutil::write_image_descriptor(device, impl->frame_set, 6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->split.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 7, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->split_sampler.get());
		vkutil::write_image_descriptor(device, impl->frame_set, 8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->occlusion.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->reflections.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->lightmap.view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->frame_set, 11, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->lightmap_sampler.get());
		vkutil::write_buffer_descriptor(device, impl->frame_set, 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->places_buffer.get(), core::abi::MAX_ENTITIES * LIGHTMAP_PLACE_BYTES);
		vkutil::write_image_descriptor(device, impl->frame_set, 13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->probes.view.get(), VK_NULL_HANDLE);
		vkutil::write_buffer_descriptor(device, impl->joints_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->joints_buffer.get(), JOINT_BYTES);
		vkutil::write_buffer_descriptor(device, impl->occlusion_numbers_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->occlusion_tuning.get(), 80);
		vkutil::write_buffer_descriptor(device, impl->reflection_numbers_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->reflection_tuning.get(), 96);
		vkutil::write_buffer_descriptor(device, impl->haze_numbers_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->haze_tuning.get(), sizeof(HazeTuning));
		vkutil::write_image_descriptor(device, impl->haze_depth_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->depth_view.get(), VK_NULL_HANDLE);
		vkutil::write_buffer_descriptor(device, impl->focus_numbers_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->focus_tuning.get(), sizeof(FocusTuning));
		vkutil::write_image_descriptor(device, impl->focus_depth_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->depth_view.get(), VK_NULL_HANDLE);

		std::vector<VkDescriptorSetLayout> cover_layouts{
			impl->cover_first_layout.get(),
			impl->cover_lists_layout.get(),
		};
		for (std::uint32_t level = 1; level < impl->cover_pyramid_levels; ++level) {
			cover_layouts.push_back(impl->cover_next_layout.get());
		}
		auto cover_sets =
			vkutil::descriptor_sets(device, impl->descriptor_pool.get(), cover_layouts, "allocating the cover sets");
		if (!cover_sets) {
			return std::unexpected(cover_sets.error());
		}
		impl->cover_first_set = (*cover_sets)[0];
		impl->cover_lists_set = (*cover_sets)[1];
		for (std::size_t index = 2; index < cover_sets->size(); ++index) {
			impl->cover_next_sets.push_back((*cover_sets)[index]);
		}
		vkutil::write_buffer_descriptor(device, impl->cover_first_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->cover_tuning.get(), sizeof(CoverTuning));
		vkutil::write_image_descriptor(device, impl->cover_first_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
									   impl->cover_level_views[0].get(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL);
		for (std::uint32_t level = 1; level < impl->cover_pyramid_levels; ++level) {
			VkDescriptorSet set = impl->cover_next_sets[level - 1U];
			vkutil::write_buffer_descriptor(device, set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, impl->cover_tuning.get(),
											sizeof(CoverTuning));
			vkutil::write_buffer_descriptor(device, set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
											impl->cover_level_numbers[level - 1U].get(), sizeof(CoverLevel));
			vkutil::write_image_descriptor(device, set, 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl->cover_level_views[level - 1U].get(), VK_NULL_HANDLE,
										   VK_IMAGE_LAYOUT_GENERAL);
			vkutil::write_image_descriptor(device, set, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
										   impl->cover_level_views[level].get(), VK_NULL_HANDLE,
										   VK_IMAGE_LAYOUT_GENERAL);
		}
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->cover_tuning.get(), sizeof(CoverTuning));
		vkutil::write_image_descriptor(device, impl->cover_lists_set, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->cover_all_view.get(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_reaches.get(), core::abi::MAX_ENTITIES * sizeof(CoverReach));
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_kept.get(), core::abi::MAX_ENTITIES * 4U);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->instances_buffer.get(), core::abi::MAX_ENTITIES * COVER_PLACEMENT_BYTES);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_compacted.get(), core::abi::MAX_ENTITIES * COVER_PLACEMENT_BYTES);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_commands.get(), core::abi::MAX_ENTITIES * COVER_COMMAND_SIZE);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_tally.get(), 8);
		vkutil::write_buffer_descriptor(device, impl->cover_lists_set, 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
										impl->cover_chunks.get(), (core::abi::MAX_ENTITIES / COVER_CHUNK) * 8U);
		impl->cover_ready = true;
		// NOLINTNEXTLINE(clang-analyzer-core.StackAddressEscape)
		return std::unique_ptr<SceneRenderer>(new SceneRenderer(std::move(impl)));
	}

	SceneRenderer::SceneRenderer(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }
	SceneRenderer::~SceneRenderer() = default;

	// NOLINTNEXTLINE(readability-function-size): the rust pass order is intentionally one frame procedure
	core::Result<> SceneRenderer::render(const SceneDescription& scene, PostChain& post) {
		Impl& impl = *impl_;
		const Gpu& gpu = *impl.gpu;
		VkDevice device = gpu.device();
		VmaAllocator allocator = gpu.allocator();

		// meshes: append or replace exactly when a registry revision moves.
		if (impl.meshes.size() < scene.meshes.size()) {
			impl.meshes.resize(scene.meshes.size());
		}
		for (std::size_t slot = 0; slot < scene.meshes.size(); ++slot) {
			const auto* entry = scene.meshes.get(MeshId(static_cast<std::uint32_t>(slot)));
			if (entry == nullptr || impl.meshes[slot].revision == entry->revision()) {
				continue;
			}
			const MeshData& data = entry->value();
			GpuMesh uploaded;
			std::vector<std::uint32_t> indices = data.indices;
			for (const core::abi::Level& level : data.levels) {
				const auto first = static_cast<std::uint32_t>(std::min<std::size_t>(indices.size(), UINT32_MAX));
				indices.insert(indices.end(), level.indices.begin(), level.indices.end());
				const auto end = static_cast<std::uint32_t>(std::min<std::size_t>(indices.size(), UINT32_MAX));
				uploaded.levels.push_back(LevelRun{.first = first, .count = end - first, .error = level.error});
				uploaded.errors.push_back(level.error);
			}
			COLBY_SCENE_TAKE(uploaded.vertices,
							 data_buffer(allocator, data.vertices.data(),
										 data.vertices.size() * sizeof(data.vertices[0]),
										 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating a mesh vertex buffer"));
			COLBY_SCENE_TAKE(uploaded.indices,
							 data_buffer(allocator, indices.data(), indices.size() * sizeof(indices[0]),
										 VK_BUFFER_USAGE_INDEX_BUFFER_BIT, "creating a mesh index buffer"));
			if (data.is_skinned()) {
				COLBY_SCENE_TAKE(uploaded.skin,
								 data_buffer(allocator, data.skin.data(), data.skin.size() * sizeof(data.skin[0]),
											 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating a mesh skin buffer"));
				uploaded.bones = bone_boxes(data);
			}
			if (!data.paint.empty()) {
				COLBY_SCENE_TAKE(uploaded.paint,
								 data_buffer(allocator, data.paint.data(), data.paint.size() * sizeof(data.paint[0]),
											 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating a mesh paint buffer"));
			} else if (data.vertices.size() > impl.plain_vertices) {
				const std::vector<PaintVertex> plain(data.vertices.size(), PaintVertex::PLAIN);
				COLBY_SCENE_TAKE(impl.plain_buffer,
								 data_buffer(allocator, plain.data(), plain.size() * sizeof(plain[0]),
											 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating the plain paint buffer"));
				impl.plain_vertices = data.vertices.size();
			}
			uploaded.vertex_count = static_cast<std::uint32_t>(data.vertices.size());
			uploaded.index_count = static_cast<std::uint32_t>(data.indices.size());
			uploaded.revision = entry->revision();
			const auto [low, high] = data.bounds();
			uploaded.bounds_center = (low + high) * 0.5F;
			uploaded.bounds_half = (high - low) * 0.5F;
			impl.meshes[slot] = std::move(uploaded);
		}

		// pictures: flat entries upload level by level; cube entries sample as white,
		// exactly as the rust scene does before the environment handles them.
		if (impl.textures.size() < scene.textures.size()) {
			impl.textures.resize(scene.textures.size());
		}
		for (std::size_t slot = 0; slot < scene.textures.size(); ++slot) {
			const auto* entry = scene.textures.get(TextureId(static_cast<std::uint32_t>(slot)));
			if (entry == nullptr || impl.textures[slot].revision == entry->revision()) {
				continue;
			}
			const TextureData flat = entry->value().is_cube() ? TextureData::white() : entry->value();
			auto uploaded = uploaded_flat(gpu, flat, "uploading a material texture");
			if (!uploaded) {
				return std::unexpected(uploaded.error());
			}
			uploaded->revision = entry->revision();
			impl.textures[slot] = std::move(*uploaded);
		}

		// the world's flat lightmap picture, exactly rust sync_lightmap: a cube, a
		// missing upload or the switch off all bind the one black texel and hand no places.
		{
			std::optional<std::tuple<std::uint32_t, std::uint32_t, VkImageView, std::uint32_t, std::uint32_t>> picture;
			if (scene.lightmap_enabled && scene.lightmap.is_some()) {
				if (const auto* entry = scene.textures.get(scene.lightmap)) {
					const std::uint32_t slot = scene.lightmap.index();
					if (!entry->value().is_cube() && slot < impl.textures.size() && impl.textures[slot].view) {
						picture = std::tuple(slot, entry->revision(), impl.textures[slot].view.get(),
											 entry->value().width, entry->value().height);
					}
				}
			}
			const std::uint32_t wanted_slot = picture ? std::get<0>(*picture) : UINT32_MAX;
			const std::uint32_t wanted_revision = picture ? std::get<1>(*picture) : 0U;
			impl.lightmap_width = picture ? std::get<3>(*picture) : 0U;
			impl.lightmap_height = picture ? std::get<4>(*picture) : 0U;
			if (wanted_slot != impl.lightmap_slot || wanted_revision != impl.lightmap_revision ||
				impl.lightmap_reading != picture.has_value()) {
				vkutil::write_image_descriptor(device, impl.frame_set, 10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
											   picture ? std::get<2>(*picture) : impl.lightmap.view.get(),
											   VK_NULL_HANDLE);
				impl.lightmap_slot = wanted_slot;
				impl.lightmap_revision = wanted_revision;
				impl.lightmap_reading = picture.has_value();
				impl.lightmap_rebinds += 1;
			}
		}

		// the world's probes, exactly rust sync_probes: both bake switches on, a
		// named flat picture whose upload is current, and the exact size its grid says.
		{
			std::optional<std::tuple<std::uint32_t, std::uint32_t, VkImageView, std::uint32_t, std::uint32_t>> picture;
			const auto expected_size = scene.probes.grid.picture();
			if (scene.lightmap_enabled && scene.probes_enabled && scene.probes.is_some() && expected_size) {
				if (const auto* entry = scene.textures.get(scene.probes.picture)) {
					const std::uint32_t slot = scene.probes.picture.index();
					if (!entry->value().is_cube() && slot < impl.textures.size() && impl.textures[slot].view &&
						impl.textures[slot].revision == entry->revision() &&
						(*expected_size)[0] == entry->value().width && (*expected_size)[1] == entry->value().height) {
						picture = std::tuple(slot, entry->revision(), impl.textures[slot].view.get(),
											 entry->value().width, entry->value().height);
					}
				}
			}
			const std::uint32_t wanted_slot = picture ? std::get<0>(*picture) : UINT32_MAX;
			const std::uint32_t wanted_revision = picture ? std::get<1>(*picture) : 0U;
			impl.probe_grid = picture ? scene.probes.grid : core::abi::ProbeGrid{};
			impl.probes_width = picture ? std::get<3>(*picture) : 0U;
			impl.probes_height = picture ? std::get<4>(*picture) : 0U;
			if (wanted_slot != impl.probes_slot || wanted_revision != impl.probes_revision ||
				impl.probes_reading != picture.has_value()) {
				vkutil::write_image_descriptor(device, impl.frame_set, 13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
											   picture ? std::get<2>(*picture) : impl.probes.view.get(),
											   VK_NULL_HANDLE);
				impl.probes_slot = wanted_slot;
				impl.probes_revision = wanted_revision;
				impl.probes_reading = picture.has_value();
				impl.probes_rebinds += 1;
			}
		}

		// material bind groups: rebuilt when the material or any picture it names moves.
		if (impl.materials.size() < scene.materials.size()) {
			impl.materials.resize(scene.materials.size());
		}
		for (std::size_t slot = 0; slot < scene.materials.size(); ++slot) {
			const auto* entry = scene.materials.entry(MaterialId(static_cast<std::uint32_t>(slot)));
			if (entry == nullptr) {
				continue;
			}
			const Material& material = entry->value();
			const std::array texture_ids{
				material.albedo, material.normal, material.finish, material.occlusion, material.glow,
			};
			std::array<BoundTexture, 5> pictures{};
			for (std::size_t picture = 0; picture < pictures.size(); ++picture) {
				pictures[picture].slot = texture_ids[picture].index();
				if (const auto* texture = scene.textures.get(texture_ids[picture])) {
					pictures[picture].revision = texture->revision();
				}
			}
			if (impl.materials[slot].set != VK_NULL_HANDLE && impl.materials[slot].revision == entry->revision() &&
				impl.materials[slot].pictures == pictures) {
				continue;
			}
			auto sets = vkutil::descriptor_sets(device, impl.descriptor_pool.get(), {impl.material_layout.get()},
												"allocating a material descriptor set");
			if (!sets) {
				return std::unexpected(sets.error());
			}
			GpuMaterial uploaded;
			uploaded.set = (*sets)[0];
			uploaded.revision = entry->revision();
			uploaded.pictures = pictures;
			const float sine = std::sin(material.uv_rotation);
			const float cosine = std::cos(material.uv_rotation);
			const Vec3 glow = material.emissive * material.emissive_strength;
			std::uint32_t flags = 0;
			flags |= material.unlit ? FINISH_UNLIT : 0;
			flags |= material.occlusion_uv2 ? FINISH_OCCLUSION_UV2 : 0;
			flags |= material.glow_uv2 ? FINISH_GLOW_UV2 : 0;
			const Finish finish{
				.glow = {glow.x, glow.y, glow.z, material.occlusion_strength},
				.turn = {cosine, sine, -sine, cosine},
				.shift = {material.uv_offset.x, material.uv_offset.y, 0.0F, 0.0F},
				.flags = {flags, 0, 0, 0},
			};
			COLBY_SCENE_TAKE(uploaded.numbers,
							 vma_detail::buffer(allocator, &finish, sizeof(finish), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
												"creating a material uniform"));
			const auto view_of = [&](std::size_t picture, std::uint32_t fallback) -> VkImageView {
				const std::uint32_t wanted = pictures[picture].slot;
				if (wanted < impl.textures.size() && impl.textures[wanted].view) {
					return impl.textures[wanted].view.get();
				}
				if (fallback < impl.textures.size() && impl.textures[fallback].view) {
					return impl.textures[fallback].view.get();
				}
				return impl.textures[0].view.get();
			};
			const std::array fallbacks{0U, 2U, 0U, 0U, 0U};
			vkutil::write_image_descriptor(device, uploaded.set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   view_of(0, fallbacks[0]), VK_NULL_HANDLE);
			const std::size_t sampler_index =
				std::min<std::size_t>(static_cast<std::size_t>(material.wrap == Wrap::Clamp), 1);
			vkutil::write_image_descriptor(device, uploaded.set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
										   impl.samplers[sampler_index].get());
			vkutil::write_image_descriptor(device, uploaded.set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   view_of(1, fallbacks[1]), VK_NULL_HANDLE);
			vkutil::write_buffer_descriptor(device, uploaded.set, 10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
											uploaded.numbers.get(), sizeof(Finish));
			vkutil::write_image_descriptor(device, uploaded.set, 11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   view_of(2, fallbacks[2]), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, uploaded.set, 12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   view_of(3, fallbacks[3]), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, uploaded.set, 13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   view_of(4, fallbacks[4]), VK_NULL_HANDLE);
			if (impl.materials[slot].set != VK_NULL_HANDLE) {
				vkFreeDescriptorSets(device, impl.descriptor_pool.get(), 1, &impl.materials[slot].set);
			}
			impl.materials[slot] = std::move(uploaded);
		}

		// debug lines upload after materials and before particles, exactly rust sync_tables.
		if (auto uploaded_lines = line_upload(impl, scene); !uploaded_lines) {
			return std::unexpected(uploaded_lines.error());
		}
		if (auto uploaded_sparks = spark_upload(impl, scene); !uploaded_sparks) {
			return std::unexpected(uploaded_sparks.error());
		}

		// strewing buffers: persistent per entity slot, rebuilt only when every
		// bit of layout, ground transform, material and tint says they must be.
		for (std::size_t slot = 0; slot < impl.strew_held.size(); ++slot) {
			const auto& held = impl.strew_held[slot];
			const auto* layout = scene.strewn.get(slot);
			if (held && (layout == nullptr || held->entity != layout->entity)) {
				impl.strew_held[slot].reset();
			}
		}
		if (scene.strew_enabled) {
			for (const auto& [slot, layout] : scene.strewn.iter()) {
				if (!scene_entity_alive(scene, layout->entity)) {
					continue;
				}
				const SceneEntity& entity = scene.entities[layout->entity.slot()];
				const Material* held_material = scene.materials.get(entity.renderable.material);
				const Material surface = held_material == nullptr ? Material::DEFAULT : *held_material;
				if (!scene_shown(scene, layout->entity)) {
					continue;
				}
				const core::abi::EntityId parent = scene_parent(scene, layout->entity);
				const auto ground_transform = scene_render_transform(scene, parent);
				if (!ground_transform) {
					continue;
				}

				const std::size_t mesh_slot = entity.renderable.mesh.slot();
				const std::size_t material_slot =
					scene.materials.size() == 0 ?
						0U :
						std::min(entity.renderable.material.slot(), scene.materials.size() - 1U);
				StrewBuilt built;
				built.revision = layout->revision;
				built.digest = {
					static_cast<std::uint32_t>(layout->laid.digest & UINT32_MAX),
					static_cast<std::uint32_t>(layout->laid.digest >> 32U),
				};
				built.mesh = mesh_slot > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(mesh_slot);
				built.material = material_slot > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(material_slot);
				built.flags = (surface.blend == Blend::Mask ? STREW_MASKED : 0U) | (surface.unlit ? STREW_UNLIT : 0U) |
							  (!entity.takes_decals ? STREW_UNPAINTED : 0U);
				built.ground = columns(ground_transform->matrix());
				const Vec3 tint = entity.renderable.color * surface.base_color;
				built.tint = {tint.x, tint.y, tint.z, surface.opacity};
				built.surface = {surface.metallic, surface.roughness, surface.uv_scale.x, surface.uv_scale.y};
				const bool boned = mesh_slot < impl.meshes.size() && impl.meshes[mesh_slot].skinned();
				std::optional<StrewRefusal> refused;
				if (boned) {
					refused = StrewRefusal::Boned;
				} else if (surface.blend == Blend::Alpha) {
					refused = StrewRefusal::Blended;
				}

				if (slot >= impl.strew_held.size()) {
					impl.strew_held.resize(slot + 1U);
				}
				const StrewHeld* had = impl.strew_held[slot] ? &*impl.strew_held[slot] : nullptr;
				if (refused && (had == nullptr || had->refused != refused)) {
					COLBY_WARN(*refused == StrewRefusal::Boned ?
								   "a strewing whose mesh has bones draws nothing: every copy would be bent by the one "
								   "pose the entity names" :
								   "a strewing whose material is blended draws nothing: the blended half of a frame is "
								   "sorted one entity at a time",
							   core::field("entity", slot));
				}
				if (had != nullptr && had->entity == layout->entity && had->built.same(built) &&
					had->refused == refused) {
					continue;
				}

				const std::size_t copies = refused ? 0U : layout->laid.pieces.size();
				const bool reuse = had != nullptr && had->room >= copies;
				const std::size_t room = reuse ? had->room : std::max<std::size_t>(copies, 1U);
				VmaBuffer buffer;
				if (reuse) {
					buffer = std::move(impl.strew_held[slot]->buffer);
				} else {
					const std::size_t bytes = room * sizeof(Placement);
					auto created = vma_detail::buffer(allocator, nullptr, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
													  "creating a strewn placements buffer");
					if (!created) {
						return std::unexpected(created.error());
					}
					buffer = std::move(*created);
				}

				if (!refused && !layout->laid.pieces.empty()) {
					std::vector<Placement> building;
					building.reserve(copies);
					for (const core::abi::Piece& piece : layout->laid.pieces) {
						const core::abi::Transform placed =
							ground_transform->then(piece.transform(layout->key.local.scale));
						std::array<float, 4> shaded = built.tint;
						shaded[0] *= piece.shade;
						shaded[1] *= piece.shade;
						shaded[2] *= piece.shade;
						building.push_back(
							placement_strewn(placed, shaded, built.surface, (built.flags & STREW_UNPAINTED) != 0));
					}
					if (auto written =
							write_host_buffer(allocator, buffer, building.data(), building.size() * sizeof(Placement),
											  "writing a strewn placements buffer");
						!written) {
						return std::unexpected(written.error());
					}
				}

				impl.strew_held[slot] = StrewHeld{
					.entity = layout->entity,
					.built = built,
					.buffer = std::move(buffer),
					.count = copies,
					.room = room,
					.refused = refused,
				};
			}
		}

		// the frame uniform, taken from the same camera the culling uses.
		Globals globals;
		const float aspect = static_cast<float>(impl.width) / static_cast<float>(impl.height);
		const Mat4 projection = scene.camera.view_projection(aspect);
		const auto view_projection = columns(projection);
		const auto inverse_view_projection = columns(core::detail::glam_mat4_inverse(projection));
		std::ranges::copy(view_projection, globals.view_projection.data());
		std::ranges::copy(inverse_view_projection, globals.inverse_view_projection);
		globals.light[0] = scene.light.x;
		globals.light[1] = scene.light.y;
		globals.light[2] = scene.light.z;
		globals.ambient[0] = scene.ambient.x;
		globals.ambient[1] = scene.ambient.y;
		globals.ambient[2] = scene.ambient.z;
		globals.eye[0] = scene.camera.position.x;
		globals.eye[1] = scene.camera.position.y;
		globals.eye[2] = scene.camera.position.z;
		globals.eye[3] = 1.0F;
		const Vec3 forward =
			core::detail::glam_normalize_or(scene.camera.target - scene.camera.position, Vec3(0.0F, 0.0F, -1.0F));
		globals.forward[0] = forward.x;
		globals.forward[1] = forward.y;
		globals.forward[2] = forward.z;
		globals.probe_grid[0] = impl.probe_grid.from.x;
		globals.probe_grid[1] = impl.probe_grid.from.y;
		globals.probe_grid[2] = impl.probe_grid.from.z;
		globals.probe_grid[3] = impl.probe_grid.step;
		globals.probe_counts[0] = impl.probe_grid.counts[0];
		globals.probe_counts[1] = impl.probe_grid.counts[1];
		globals.probe_counts[2] = impl.probe_grid.counts[2];

		// the lamp array, nearest first, and the local tiles handed out in that
		// order. the uniforms always hold finite dark lamps and identity views:
		// rust resets them even in a frame whose atlas has no room.
		for (Lamp& lamp : globals.lamps) {
			lamp.direction[2] = -1.0F;
			lamp.direction[3] = 1.0F;
		}
		const shadow::Tile empty_local = shadow::Tile::local(0);
		const auto identity_columns = columns(Mat4(1.0F));
		for (std::size_t tile = 0; tile < LOCAL_TILES; ++tile) {
			std::ranges::copy(empty_local.bounds, globals.lamp_tiles[tile].bounds);
			std::ranges::copy(empty_local.place, globals.lamp_tiles[tile].place);
			std::ranges::copy(identity_columns, globals.lamp_views[tile]);
		}

		const Frustum view = frustum_of(projection);
		std::array<Frustum, CASCADES> cascade_volumes{};
		std::array<Frustum, LOCAL_TILES> lamp_volumes{};
		std::vector<Shining> shining;
		shining.reserve(scene.entities.size());
		for (const SceneEntity& entity : scene.entities) {
			const Light& light = entity.light;
			if (!light.is_lit() || entity.hidden) {
				continue;
			}
			const core::abi::Transform& at = entity.transform;
			if (!frustum_holds_ball(view, at.position, light.range)) {
				continue;
			}
			shining.push_back(Shining{
				.near = core::detail::glam_length(at.position - scene.camera.position) - light.range,
				.lamp = lamp_of(light, at),
				.light = light,
				.at = at,
			});
		}
		std::ranges::stable_sort(shining,
								 [](const Shining& one, const Shining& two) { return total_less(one.near, two.near); });
		if (shining.size() > MAX_LAMPS) {
			shining.resize(MAX_LAMPS);
		}
		for (std::size_t index = 0; index < shining.size(); ++index) {
			globals.lamps[index] = shining[index].lamp;
		}
		globals.counts[0] = static_cast<std::uint32_t>(shining.size());

		std::uint32_t lamp_maps = 0;
		if (scene.shadows) {
			shadow::Slots slots = shadow::Slots::with_room(LOCAL_TILES);
			for (std::size_t index = 0; index < shining.size(); ++index) {
				const Shining& lit = shining[index];
				std::uint32_t wanted = 0;
				if (lit.light.kind == LightKind::Point) {
					wanted = 6;
				} else if (lit.light.kind == LightKind::Spot) {
					wanted = 1;
				} else {
					continue;
				}
				if (!lit.light.shadow) {
					continue;
				}
				const std::optional<std::uint32_t> first = slots.take(wanted);
				if (!first) {
					continue;
				}
				const float spread =
					wanted == 6 ? shadow::point_spread() : shadow::cone_spread(lit.light.cone().second);
				globals.lamps[index].shadow[0] = static_cast<float>(*first);
				globals.lamps[index].shadow[1] = static_cast<float>(wanted);
				globals.lamps[index].shadow[2] = spread;
				globals.lamps[index].shadow[3] = 0.0F;

				for (std::uint32_t face = 0; face < wanted; ++face) {
					const Mat4 matrix =
						wanted == 6 ?
							shadow::faces(lit.at.position, lit.light.range)[face] :
							shadow::cone(lit.at.position,
										 core::detail::glam_quat_mul_vec3(lit.at.rotation, Vec3(0.0F, 0.0F, -1.0F)),
										 lit.light.range, lit.light.cone().second);
					const std::uint32_t tile = *first + face;
					if (tile >= LOCAL_TILES) {
						continue;
					}
					const shadow::Tile local = shadow::Tile::local(tile);
					std::ranges::copy(local.bounds, globals.lamp_tiles[tile].bounds);
					std::ranges::copy(local.place, globals.lamp_tiles[tile].place);
					const auto matrix_columns = columns(matrix);
					std::ranges::copy(matrix_columns, globals.lamp_views[tile]);
					lamp_volumes[tile] = frustum_of(matrix);
				}
			}
			lamp_maps = slots.used();
			for (std::uint32_t tile = 0; tile < std::min(lamp_maps, LOCAL_TILES); ++tile) {
				const Mat4 matrix = matrix_from_columns(globals.lamp_views[tile]);
				if (auto uploaded = impl.maps->upload_local(tile, matrix); !uploaded) {
					return std::unexpected(uploaded.error());
				}
			}
		}

		if (scene.shadows) {
			const shadow::Cascades cascades = shadow::fit(scene.camera, aspect, scene.light, 50.0F);
			if (auto uploaded = impl.maps->upload(cascades); !uploaded) {
				return std::unexpected(uploaded.error());
			}
			for (std::size_t slice = 0; slice < shadow::CASCADES; ++slice) {
				const auto cascade_columns = columns(cascades.matrices[slice]);
				std::ranges::copy(cascade_columns, globals.light_view_projection[slice]);
				globals.splits[slice] = cascades.splits[slice];
				globals.cascade_texels[slice] = cascades.texels[slice];
				cascade_volumes[slice] = frustum_of(cascades.matrices[slice]);
			}
			const auto tiles = shadow::cascade_tiles();
			for (std::size_t slice = 0; slice < shadow::CASCADES; ++slice) {
				std::ranges::copy(tiles[slice].bounds, globals.cascade_tiles[slice].bounds);
				std::ranges::copy(tiles[slice].place, globals.cascade_tiles[slice].place);
			}
			globals.shadow[0] = 1.0F / static_cast<float>(shadow::RESOLUTION);
			globals.shadow[2] = 1.0F;
		}
		// the decal atlas is rebuilt only when the world's picture set changes,
		// never because the camera moved. the frame's boxes are then chosen by
		// distance and repacked in paint order, exactly as rust's decal pass does.
		std::vector<decal::Key> wanted;
		for (const SceneEntity& entity : scene.entities) {
			if (!entity.decal.paints()) {
				continue;
			}
			const Material* held = scene.materials.get(entity.renderable.material);
			const Material material = held == nullptr ? Material::DEFAULT : *held;
			for (const std::optional<TextureId>& picture : decal::thrown(material)) {
				if (!picture) {
					continue;
				}
				if (const auto key = decal::key(scene.textures, *picture)) {
					wanted.push_back(*key);
				}
			}
		}
		std::ranges::sort(wanted);
		const auto [unique_first, unique_last] = std::ranges::unique(wanted);
		wanted.erase(unique_first, unique_last);
		if (wanted != impl.decal_keys) {
			decal::AtlasImage atlas = empty_decal_atlas();
			bool fits = false;
			if (auto planned = decal::laid_out(scene.textures, wanted)) {
				atlas = std::move(*planned);
				fits = true;
			}
			auto uploaded = uploaded_decal_atlas(gpu, atlas, "uploading the decal atlas");
			if (!uploaded) {
				return std::unexpected(uploaded.error());
			}
			// write before replacing the owner: the old views stay alive until no
			// descriptor can still name them.
			vkutil::write_image_descriptor(device, impl.frame_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   uploaded->view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.frame_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   uploaded->second_view.get(), VK_NULL_HANDLE);
			impl.decal_atlas = std::move(*uploaded);
			impl.decal_keys = wanted;
			impl.decal_spots = fits ? atlas.spots : std::vector<std::array<std::uint32_t, 4>>{};
			impl.decal_size = atlas.size;
		}

		std::vector<decal::Chosen> painted;
		for (std::size_t index = 0; index < scene.entities.size(); ++index) {
			const SceneEntity& entity = scene.entities[index];
			if (!entity.decal.paints() || entity.hidden) {
				continue;
			}
			const auto reach = decal::reach(entity.transform);
			if (!reach || !frustum_holds_ball(view, entity.transform.position, *reach)) {
				continue;
			}
			const Material* held = scene.materials.get(entity.renderable.material);
			painted.push_back(decal::Chosen{
				.entity = index,
				.decal = entity.decal,
				.at = entity.transform,
				.material = held == nullptr ? Material::DEFAULT : *held,
				.tint = entity.renderable.color,
				.distance = core::detail::glam_length(entity.transform.position - scene.camera.position) - *reach,
			});
		}
		std::ranges::stable_sort(painted, [](const decal::Chosen& one, const decal::Chosen& two) {
			return total_less(one.distance, two.distance);
		});
		const std::size_t decal_room = std::min<std::size_t>(decal::room(scene.decal_budget), decal::MAX_DECALS);
		if (painted.size() > decal_room) {
			painted.resize(decal_room);
		}
		std::ranges::stable_sort(painted, [](const decal::Chosen& one, const decal::Chosen& two) {
			return std::pair(one.decal.order, one.entity) < std::pair(two.decal.order, two.entity);
		});
		const auto atlas_rect = [&](const std::optional<TextureId>& picture) -> std::optional<std::array<float, 4>> {
			if (!picture) {
				return decal::NO_PICTURE;
			}
			const auto key = decal::key(scene.textures, *picture);
			if (!key) {
				return std::nullopt;
			}
			const auto at = std::ranges::lower_bound(impl.decal_keys, *key);
			if (at == impl.decal_keys.end() || *at != *key) {
				return std::nullopt;
			}
			const std::size_t index = static_cast<std::size_t>(at - impl.decal_keys.begin());
			if (index >= impl.decal_spots.size()) {
				return std::nullopt;
			}
			return decal::inset(impl.decal_spots[index], impl.decal_size);
		};
		std::uint32_t decal_count = 0;
		for (const decal::Chosen& chosen : painted) {
			const auto thrown = chosen.pictures();
			const auto color = atlas_rect(thrown[0]);
			const auto normal = atlas_rect(thrown[1]);
			if (!color || !normal || decal_count >= decal::MAX_DECALS) {
				continue;
			}
			if (auto paint = decal::Paint::of(chosen, *color, *normal)) {
				globals.decals[decal_count].rows[0][0] = paint->rows[0][0];
				globals.decals[decal_count].rows[0][1] = paint->rows[0][1];
				globals.decals[decal_count].rows[0][2] = paint->rows[0][2];
				globals.decals[decal_count].rows[0][3] = paint->rows[0][3];
				globals.decals[decal_count].rows[1][0] = paint->rows[1][0];
				globals.decals[decal_count].rows[1][1] = paint->rows[1][1];
				globals.decals[decal_count].rows[1][2] = paint->rows[1][2];
				globals.decals[decal_count].rows[1][3] = paint->rows[1][3];
				globals.decals[decal_count].rows[2][0] = paint->rows[2][0];
				globals.decals[decal_count].rows[2][1] = paint->rows[2][1];
				globals.decals[decal_count].rows[2][2] = paint->rows[2][2];
				globals.decals[decal_count].rows[2][3] = paint->rows[2][3];
				std::ranges::copy(paint->color, globals.decals[decal_count].color);
				std::ranges::copy(paint->normal, globals.decals[decal_count].normal);
				std::ranges::copy(paint->tint, globals.decals[decal_count].tint);
				std::ranges::copy(paint->surface, globals.decals[decal_count].surface);
				++decal_count;
			}
		}
		// Paint::NOTHING's box is deliberately nowhere a point can be.
		for (std::uint32_t index = decal_count; index < decal::MAX_DECALS; ++index) {
			for (auto& row : globals.decals[index].rows) {
				row[2] = 0.0F;
				row[3] = 2.0F;
			}
		}
		globals.counts[1] = decal_count;

		globals.fog[0] = 0.55F;
		globals.fog[1] = 0.60F;
		globals.fog[2] = 0.68F;
		void* mapped = nullptr;
		if (const VkResult result = vmaMapMemory(allocator, impl.globals_buffer.allocation(), &mapped);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("mapping the scene globals", result));
		}
		std::memcpy(mapped, &globals, sizeof(globals));
		vmaUnmapMemory(allocator, impl.globals_buffer.allocation());

		// gather every pose once before either list asks for it.
		const core::abi::Poses* poses = scene.poses;
		const core::abi::Skeletons* skeletons = scene.skeletons;
		if (poses == nullptr && scene.pose_tables) {
			poses = &scene.pose_storage;
			skeletons = &scene.skeleton_storage;
		}
		JointsFrame joints;
		joints.begin(poses == nullptr ? 0 : poses->slots());
		const auto held_strength = [](float asked) {
			if (std::isnan(asked)) {
				return 1.0F;
			}
			return std::clamp(asked, 0.0F, 1.0F);
		};
		const float occlusion_strength = held_strength(scene.occlusion_strength);
		const float reflection_strength = held_strength(scene.reflection_strength);
		const bool occluding = scene.occlusion && occlusion_strength > 0.0F;
		const bool reflecting = scene.reflections && reflection_strength > 0.0F;
		const bool preparing = occluding || reflecting;
		const bool cover_asking = scene.cover && preparing && impl.cover_ready;
		const std::optional<float> cover_small_under =
			cover_asking && scene.cover_size > 0.0F && std::isfinite(scene.cover_size) ?
				std::optional(scene.cover_size) :
				std::nullopt;
		const detail_lod::Eye detail_eye = detail_lod::Eye::create(
			scene.camera.position, scene.camera.projection(aspect), impl.height, scene.detail_threshold);
		const auto level_for = [&](const GpuMesh& mesh, const Placed& placed, const core::abi::Transform& transform) {
			const float size = core::detail::glam_max_element(core::detail::glam_abs(transform.scale));
			return detail_lod::level_byte(detail_eye.level(detail_box(placed), size, mesh.errors));
		};

		// the patch-level strewing draw lists. first/count are indices inside the
		// per-strewing buffer, never inside the frame's entity placement buffer.
		impl.strew_picture.clear();
		for (auto& runs : impl.strew_casts) {
			runs.clear();
		}
		impl.strew_draw = {};
		for (const auto& [slot, layout] : scene.strewn.iter()) {
			impl.strew_draw.pieces += static_cast<std::uint32_t>(layout->laid.pieces.size());
			impl.strew_draw.patches += static_cast<std::uint32_t>(layout->laid.patches.size());
		}
		if (scene.strew_enabled) {
			for (const auto& [slot, layout] : scene.strewn.iter()) {
				if (!scene_shown(scene, layout->entity) || slot >= impl.strew_held.size() || !impl.strew_held[slot]) {
					continue;
				}
				const StrewHeld& drawing = *impl.strew_held[slot];
				if (drawing.count == 0) {
					continue;
				}
				const std::size_t mesh_slot = drawing.built.mesh;
				if (mesh_slot == 0 || mesh_slot >= scene.meshes.size() || mesh_slot >= impl.meshes.size()) {
					continue;
				}
				const GpuMesh& mesh = impl.meshes[mesh_slot];
				if (mesh.index_count == 0) {
					continue;
				}
				const core::abi::Strewing rule = layout->key.rule.sane();
				const Mat4 ground = matrix_from_columns(drawing.built.ground.data());
				const float stretch = strew_stretch(ground);
				for (const core::abi::Patch& patch : layout->laid.patches) {
					const Vec3 low(patch.low[0], patch.low[1], patch.low[2]);
					const Vec3 high(patch.high[0], patch.high[1], patch.high[2]);
					const Vec3 center = (low + high) * 0.5F;
					const Vec3 half = (high - low) * 0.5F;
					const Placed placed = placed_of(center, half, ground);
					const detail_lod::PlacedBox boxed = detail_box(placed);
					const std::uint32_t count =
						strew_thinned(patch, placed, scene.camera.position, rule.reach, rule.fade);
					if (count == 0) {
						continue;
					}
					const std::uint8_t level =
						detail_lod::level_byte(detail_eye.level(boxed, patch.largest * stretch, mesh.errors));
					const StrewRun run{
						.slot = slot,
						.mesh = mesh_slot,
						.level = level,
						.material = drawing.built.material,
						.masked = drawing.built.masked(),
						.probed = drawing.built.lit() && impl.probes_reading && probes_cover(impl.probe_grid, placed),
						.first = patch.first,
						.count = count,
					};
					if (frustum_holds(view, placed)) {
						strew_push(impl.strew_picture, run);
					}
					if (!rule.throws_shadows()) {
						continue;
					}
					for (std::uint32_t map = 0; map < STREW_MAPS; ++map) {
						bool sees = false;
						if (map < shadow::CASCADES) {
							sees = scene.shadows && frustum_holds(cascade_volumes[map], placed);
						} else {
							const std::uint32_t tile = map - shadow::CASCADES;
							sees = scene.shadows && tile < lamp_maps && tile < LOCAL_TILES &&
								   frustum_holds(lamp_volumes[tile], placed);
						}
						if (sees) {
							strew_push(impl.strew_casts[map], run);
						}
					}
				}
			}
		}
		impl.strew_draw.drawn = static_cast<std::uint32_t>(impl.strew_picture.size());
		impl.strew_draw.cast = 0;
		for (const StrewRun& run : impl.strew_picture) {
			impl.strew_draw.runs.push_back(StrewRunReadback{
				.slot = static_cast<std::uint32_t>(run.slot),
				.mesh = static_cast<std::uint32_t>(run.mesh),
				.material = static_cast<std::uint32_t>(run.material),
				.first = run.first,
				.count = run.count,
				.level = run.level,
				.masked = run.masked,
				.probed = run.probed,
			});
		}
		for (std::uint32_t map = 0; map < STREW_MAPS; ++map) {
			impl.strew_draw.cast += static_cast<std::uint32_t>(impl.strew_casts[map].size());
			for (const StrewRun& run : impl.strew_casts[map]) {
				impl.strew_draw.shadow_runs.push_back(StrewRunReadback{
					.slot = static_cast<std::uint32_t>(run.slot),
					.map = map,
					.mesh = static_cast<std::uint32_t>(run.mesh),
					.material = static_cast<std::uint32_t>(run.material),
					.first = run.first,
					.count = run.count,
					.level = run.level,
					.masked = run.masked,
					.probed = run.probed,
				});
			}
		}
		for (std::size_t slot = 0; slot < impl.strew_held.size(); ++slot) {
			if (!impl.strew_held[slot]) {
				continue;
			}
			const StrewHeld& held = *impl.strew_held[slot];
			std::uint32_t refusal_code = 0;
			if (held.refused) {
				refusal_code = *held.refused == StrewRefusal::Blended ? 1U : 2U;
			}
			impl.strew_draw.buffers.push_back(StrewBufferReadback{
				.slot = static_cast<std::uint32_t>(slot),
				.copies = static_cast<std::uint32_t>(held.count),
				.room = static_cast<std::uint32_t>(held.room),
				.revision = held.built.revision,
				.digest_low = held.built.digest[0],
				.digest_high = held.built.digest[1],
				.refused = refusal_code,
			});
		}

		// cull, flatten and batch in the sorted-key order of the rust scene.
		impl.lightmap_written.clear();
		std::vector<Placement> staged;
		std::vector<Placed> staged_boxes;
		std::vector<Ordered> order;
		for (std::size_t index = 0; index < scene.entities.size(); ++index) {
			const SceneEntity& entity = scene.entities[index];
			if (!scene_drawn_shown(scene, index) || entity.strewing.does_strew()) {
				continue;
			}
			const std::size_t mesh_slot = entity.renderable.mesh.slot();
			if (mesh_slot == 0 || mesh_slot >= scene.meshes.size() || mesh_slot >= impl.meshes.size()) {
				continue;
			}
			const GpuMesh& mesh = impl.meshes[mesh_slot];
			if (mesh.index_count == 0) {
				continue;
			}
			std::size_t material_slot = entity.renderable.material.slot();
			if (scene.materials.size() != 0) {
				material_slot = std::min(material_slot, scene.materials.size() - 1);
			}
			if (material_slot >= impl.materials.size() || impl.materials[material_slot].set == VK_NULL_HANDLE) {
				continue;
			}
			const core::abi::Transform drawn_transform = scene_drawn_transform(scene, index);
			const Mat4 model = drawn_transform.matrix();
			const auto joint_run = joints.take(poses, skeletons, entity.renderable.pose, scene.pose_interpolation);
			Placed placed = placed_of(mesh.bounds_center, mesh.bounds_half, model);
			if (mesh.skinned() && joint_run[1] != 0) {
				if (const auto posed = posed_bounds(mesh.bones, joints.run(joint_run))) {
					placed = placed_of(posed->center, posed->half, model);
				}
			}
			if (!frustum_holds(view, placed)) {
				continue;
			}
			const Material* material = scene.materials.get(entity.renderable.material);
			const Material surface = material == nullptr ? Material::DEFAULT : *material;
			const auto at = static_cast<std::uint32_t>(staged.size());
			const Vec3 normal = normal_scale(drawn_transform.scale);
			const Vec3 tint = entity.renderable.color * surface.base_color;
			Placement placement;
			const auto model_columns = columns(model);
			std::ranges::copy(model_columns, placement.model);
			placement.tint[0] = tint.x;
			placement.tint[1] = tint.y;
			placement.tint[2] = tint.z;
			placement.tint[3] = surface.opacity;
			placement.surface[0] = surface.metallic;
			placement.surface[1] = surface.roughness;
			placement.surface[2] = surface.uv_scale.x;
			placement.surface[3] = surface.uv_scale.y;
			placement.normal_scale[0] = normal.x;
			placement.normal_scale[1] = normal.y;
			placement.normal_scale[2] = normal.z;
			placement.skin[0] = joint_run[0];
			placement.skin[1] = joint_run[1];
			placement.skin[2] = entity.takes_decals ? 0U : 1U;
			std::uint32_t ambient = AMBIENT_SKY;
			if (surface.blend != Blend::Alpha && !mesh.skinned()) {
				if (const auto place = lightmap_place_of(entity.baking, impl.lightmap_width, impl.lightmap_height);
					place && impl.lightmap_written.size() < core::abi::MAX_ENTITIES) {
					const auto place_index = static_cast<std::uint32_t>(impl.lightmap_written.size());
					impl.lightmap_written.push_back(*place);
					placement.skin[3] = place_index;
					ambient = AMBIENT_LIGHTMAP;
				}
			}
			if (ambient != AMBIENT_LIGHTMAP && !surface.unlit && impl.probes_reading &&
				probes_cover(impl.probe_grid, placed)) {
				ambient = AMBIENT_PROBES;
			}
			staged.push_back(placement);
			staged_boxes.push_back(placed);
			const auto level = static_cast<std::uint32_t>(level_for(mesh, placed, drawn_transform));
			const bool alpha = surface.blend == Blend::Alpha;
			const float towards = core::detail::glam_dot(placed.center - scene.camera.position, forward);
			order.push_back(Ordered{
				.pass = static_cast<std::uint8_t>(alpha ? 1U : 0U),
				.depth = alpha ? -grain(towards) : 0,
				.mesh = static_cast<std::uint32_t>(mesh_slot),
				.level = static_cast<std::uint8_t>(level),
				.material = static_cast<std::uint32_t>(material_slot),
				.ambient = ambient,
				.small = !alpha && !entity.covers && cover_small_under.has_value() &&
						 detail_eye.under(detail_box(placed), *cover_small_under),
				.entity = index,
				.blend = surface.blend,
				.at = at,
			});
		}
		if (!std::ranges::any_of(order, [](const Ordered& entry) { return entry.pass == 0 && !entry.small; })) {
			for (Ordered& entry : order) {
				entry.small = false;
			}
		}
		std::ranges::sort(order, [](const Ordered& one, const Ordered& two) {
			return std::tuple(one.pass, one.depth, one.mesh, one.level, one.material, one.ambient, one.small,
							  one.entity) < std::tuple(two.pass, two.depth, two.mesh, two.level, two.material,
													   two.ambient, two.small, two.entity);
		});
		std::vector<Placement> shadow_staged;
		std::vector<Ordered> shadow_order;
		for (std::size_t index = 0; index < scene.entities.size(); ++index) {
			const SceneEntity& entity = scene.entities[index];
			if (entity.hidden) {
				continue;
			}
			const std::size_t mesh_slot = entity.renderable.mesh.slot();
			if (mesh_slot == 0 || mesh_slot >= scene.meshes.size() || mesh_slot >= impl.meshes.size()) {
				continue;
			}
			std::size_t material_slot = entity.renderable.material.slot();
			if (scene.materials.size() != 0) {
				material_slot = std::min(material_slot, scene.materials.size() - 1);
			}
			if (material_slot >= impl.materials.size() || impl.materials[material_slot].set == VK_NULL_HANDLE) {
				continue;
			}
			const Material* material = scene.materials.get(entity.renderable.material);
			const Material surface = material == nullptr ? Material::DEFAULT : *material;
			if (surface.blend == Blend::Alpha) {
				continue;
			}
			const GpuMesh& mesh = impl.meshes[mesh_slot];
			if (mesh.index_count == 0) {
				continue;
			}
			const core::abi::Transform caster_transform = scene_drawn_transform(scene, index);
			const Mat4 model = caster_transform.matrix();
			const auto joint_run = joints.take(poses, skeletons, entity.renderable.pose, scene.pose_interpolation);
			Placed caster_box = placed_of(mesh.bounds_center, mesh.bounds_half, model);
			if (mesh.skinned() && joint_run[1] != 0) {
				if (const auto posed = posed_bounds(mesh.bones, joints.run(joint_run))) {
					caster_box = placed_of(posed->center, posed->half, model);
				}
			}
			const auto caster_level = static_cast<std::uint32_t>(level_for(mesh, caster_box, caster_transform));
			const Vec3 normal = normal_scale(caster_transform.scale);
			const Vec3 tint = entity.renderable.color * surface.base_color;
			Placement placement;
			const auto model_columns = columns(model);
			std::ranges::copy(model_columns, placement.model);
			placement.tint[0] = tint.x;
			placement.tint[1] = tint.y;
			placement.tint[2] = tint.z;
			placement.tint[3] = surface.opacity;
			placement.surface[0] = surface.metallic;
			placement.surface[1] = surface.roughness;
			placement.surface[2] = surface.uv_scale.x;
			placement.surface[3] = surface.uv_scale.y;
			placement.normal_scale[0] = normal.x;
			placement.normal_scale[1] = normal.y;
			placement.normal_scale[2] = normal.z;
			placement.skin[0] = joint_run[0];
			placement.skin[1] = joint_run[1];
			placement.skin[2] = entity.takes_decals ? 0U : 1U;
			const auto at = static_cast<std::uint32_t>(shadow_staged.size());
			shadow_staged.push_back(placement);
			shadow_order.push_back(Ordered{
				.pass = 0,
				.depth = 0,
				.mesh = static_cast<std::uint32_t>(mesh_slot),
				.level = static_cast<std::uint8_t>(caster_level),
				.material = static_cast<std::uint32_t>(material_slot),
				.ambient = 0,
				.small = false,
				.entity = index,
				.blend = surface.blend,
				.at = at,
			});
		}
		std::ranges::sort(shadow_order, [](const Ordered& one, const Ordered& two) {
			return std::tuple(one.mesh, one.level, one.material, one.ambient, one.small, one.entity) <
				   std::tuple(two.mesh, two.level, two.material, two.ambient, two.small, two.entity);
		});
		std::vector<Placement> shadow_placements;
		std::vector<Batch> shadow_batches;
		for (const Ordered& entry : shadow_order) {
			const auto first = static_cast<std::uint32_t>(shadow_placements.size());
			shadow_placements.push_back(shadow_staged[entry.at]);
			if (!shadow_batches.empty() && shadow_batches.back().mesh == entry.mesh &&
				shadow_batches.back().material == entry.material &&
				shadow_batches.back().level == static_cast<std::uint8_t>(entry.level)) {
				shadow_batches.back().count += 1;
			} else {
				shadow_batches.push_back(Batch{
					.mesh = entry.mesh,
					.material = entry.material,
					.first = first,
					.count = 1,
					.level = static_cast<std::uint8_t>(entry.level),
					.blend = entry.blend,
					.small = entry.small,
				});
			}
		}

		std::vector<Placement> placements;
		std::vector<Batch> batches;
		std::vector<Batch> blended;
		impl.draw = {};
		std::vector<CoverReach> reaches;
		for (const Ordered& entry : order) {
			if (entry.at >= staged.size()) {
				continue;
			}
			std::vector<Batch>& list = entry.blend == Blend::Alpha ? blended : batches;
			const auto first = static_cast<std::uint32_t>(placements.size());
			placements.push_back(staged[entry.at]);
			if (!list.empty() && list.back().mesh == entry.mesh && list.back().material == entry.material &&
				list.back().level == static_cast<std::uint8_t>(entry.level) && list.back().ambient == entry.ambient &&
				list.back().small == entry.small) {
				list.back().count += 1;
			} else {
				list.push_back(Batch{
					.mesh = entry.mesh,
					.material = entry.material,
					.first = first,
					.count = 1,
					.level = static_cast<std::uint8_t>(entry.level),
					.blend = entry.blend,
					.ambient = entry.ambient,
					.small = entry.small,
				});
			}
			const GpuMesh& reach_mesh = impl.meshes[entry.mesh];
			std::uint32_t index_count = reach_mesh.index_count;
			if (entry.level > 0 && static_cast<std::size_t>(entry.level - 1) < reach_mesh.levels.size()) {
				index_count = reach_mesh.levels[entry.level - 1].count;
			}
			const Placed& box = staged_boxes[entry.at];
			CoverReach reach{};
			reach.center[0] = box.center.x;
			reach.center[1] = box.center.y;
			reach.center[2] = box.center.z;
			reach.batch = static_cast<std::uint32_t>(entry.blend == Blend::Alpha ? batches.size() + list.size() - 1U :
																				   list.size() - 1U);
			reach.x[0] = box.edges[0].x;
			reach.x[1] = box.edges[0].y;
			reach.x[2] = box.edges[0].z;
			reach.first = list.back().first;
			reach.y[0] = box.edges[1].x;
			reach.y[1] = box.edges[1].y;
			reach.y[2] = box.edges[1].z;
			reach.triangles = index_count / 3U;
			reach.z[0] = box.edges[2].x;
			reach.z[1] = box.edges[2].y;
			reach.z[2] = box.edges[2].z;
			reaches.push_back(reach);
		}

		std::vector<std::uint32_t> command_words;
		for (const std::vector<Batch>* list : {&batches, &blended}) {
			for (const Batch& batch : *list) {
				const GpuMesh& mesh = impl.meshes[batch.mesh];
				std::uint32_t first_index = 0;
				std::uint32_t index_count = mesh.index_count;
				if (batch.level > 0 && static_cast<std::size_t>(batch.level - 1) < mesh.levels.size()) {
					const LevelRun& run = mesh.levels[batch.level - 1];
					first_index = run.first;
					index_count = run.count;
				}
				command_words.insert(command_words.end(), {index_count, 0U, first_index, 0U, 0U});
			}
		}

		const auto readback_of = [&](const std::vector<Batch>& list) {
			std::vector<SceneBatchReadback> out;
			out.reserve(list.size());
			for (const Batch& batch : list) {
				SceneBatchReadback held{
					.mesh = static_cast<std::uint32_t>(batch.mesh),
					.material = static_cast<std::uint32_t>(batch.material),
					.first = batch.first,
					.count = batch.count,
					.first_index = 0,
					.index_count = 0,
					.level = batch.level,
					.blend = batch.blend,
					.skinned = false,
					.small = batch.small,
					.ambient = batch.ambient,
				};
				if (batch.mesh < impl.meshes.size()) {
					const GpuMesh& mesh = impl.meshes[batch.mesh];
					held.index_count = mesh.index_count;
					held.skinned = mesh.skinned();
					if (batch.level > 0 && static_cast<std::size_t>(batch.level - 1) < mesh.levels.size()) {
						const LevelRun& run = mesh.levels[batch.level - 1];
						held.first_index = run.first;
						held.index_count = run.count;
					}
				}
				out.push_back(held);
			}
			return out;
		};
		impl.draw.solid = readback_of(batches);
		impl.draw.blended = readback_of(blended);
		impl.draw.shadow = readback_of(shadow_batches);

		VmaBuffer instances;
		if (!placements.empty()) {
			auto created = vma_detail::buffer(allocator, placements.data(), placements.size() * sizeof(Placement),
											  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating the placement buffer");
			if (!created) {
				return std::unexpected(created.error());
			}
			instances = std::move(*created);
			if (auto written =
					write_host_buffer(allocator, impl.instances_buffer, placements.data(),
									  placements.size() * sizeof(Placement), "writing the placements buffer");
				!written) {
				return std::unexpected(written.error());
			}
		}

		VmaBuffer shadow_instances;
		if (scene.shadows && !shadow_placements.empty()) {
			auto created =
				vma_detail::buffer(allocator, shadow_placements.data(), shadow_placements.size() * sizeof(Placement),
								   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating the shadow placement buffer");
			if (!created) {
				return std::unexpected(created.error());
			}
			shadow_instances = std::move(*created);
		}

		const bool cover_asked = cover_asking && preparing && !reaches.empty();
		impl.cover_instances = cover_asked ? static_cast<std::uint32_t>(reaches.size()) : 0;
		impl.cover_batch_count = cover_asked ? static_cast<std::uint32_t>(batches.size() + blended.size()) : 0;
		impl.cover_small_count =
			static_cast<std::uint32_t>(std::ranges::count_if(order, [](const Ordered& entry) { return entry.small; }));
		impl.cover_reach_words.clear();
		impl.cover_indirect = false;
		if (cover_asked) {
			if (auto written = write_host_buffer(allocator, impl.cover_reaches, reaches.data(),
												 reaches.size() * sizeof(CoverReach), "writing the cover reaches");
				!written) {
				return std::unexpected(written.error());
			}
			if (!command_words.empty()) {
				if (auto written = write_host_buffer(allocator, impl.cover_commands, command_words.data(),
													 command_words.size() * 4U, "writing the cover commands");
					!written) {
					return std::unexpected(written.error());
				}
			}
			const std::array<std::uint32_t, 2> zero_tally{};
			if (auto written =
					write_host_buffer(allocator, impl.cover_tally, zero_tally.data(), 8U, "zeroing the cover tally");
				!written) {
				return std::unexpected(written.error());
			}
			for (const CoverReach& reach : reaches) {
				const auto* words = reinterpret_cast<const std::uint32_t*>(&reach);
				impl.cover_reach_words.insert(impl.cover_reach_words.end(), words, words + 16U);
			}
			CoverTuning tuning{};
			std::ranges::copy(view_projection, tuning.view_projection.data());
			tuning.rect[2] = static_cast<float>(impl.width);
			tuning.rect[3] = static_cast<float>(impl.height);
			tuning.counts[0] = impl.cover_instances;
			tuning.counts[1] = cover_levels_over(impl.width, impl.height);
			if (auto written = write_host_buffer(allocator, impl.cover_tuning, &tuning, sizeof(tuning),
												 "writing the cover tuning");
				!written) {
				return std::unexpected(written.error());
			}
		}

		if (!impl.lightmap_written.empty()) {
			if (auto written = write_host_buffer(allocator, impl.places_buffer, impl.lightmap_written.data(),
												 impl.lightmap_written.size() * LIGHTMAP_PLACE_BYTES,
												 "writing the lightmap places");
				!written) {
				return std::unexpected(written.error());
			}
		}

		impl.joint_count = joints.gathered().size();
		if (!joints.gathered().empty()) {
			void* joint_mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, impl.joints_buffer.allocation(), &joint_mapped);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the joints buffer", result));
			}
			auto* out = static_cast<float*>(joint_mapped);
			for (const Mat4& matrix : joints.gathered()) {
				for (int column = 0; column < 4; ++column) {
					for (int row = 0; row < 4; ++row) {
						*out = matrix[column][row];
						++out;
					}
				}
			}
			vmaUnmapMemory(allocator, impl.joints_buffer.allocation());
		}

		if (preparing && !impl.prepass_created) {
			const VkImageUsageFlags color_usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
												  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
												  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
			const VkImageUsageFlags depth_usage =
				static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) |
				static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
				static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
			COLBY_SCENE_TAKE(impl.prepass_depth,
							 vma_detail::image(allocator, impl.width, impl.height, VK_FORMAT_D32_SFLOAT, depth_usage,
											   "creating the prepass depth"));
			COLBY_SCENE_TAKE(
				impl.prepass_depth_view,
				vma_detail::view(device, impl.prepass_depth.get(), VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT));
			COLBY_SCENE_TAKE(impl.prepass_surfaces,
							 vma_detail::image(allocator, impl.width, impl.height, VK_FORMAT_R16G16B16A16_SFLOAT,
											   color_usage, "creating the prepass surfaces"));
			COLBY_SCENE_TAKE(impl.prepass_surfaces_view,
							 vma_detail::view(device, impl.prepass_surfaces.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.prepass_material,
							 vma_detail::image(allocator, impl.width, impl.height, VK_FORMAT_R16G16B16A16_SFLOAT,
											   color_usage, "creating the prepass material"));
			COLBY_SCENE_TAKE(impl.prepass_material_view,
							 vma_detail::view(device, impl.prepass_material.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			vkutil::write_image_descriptor(device, impl.cover_first_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_depth_view.get(), VK_NULL_HANDLE,
										   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			impl.prepass_created = true;
			impl.prepass_started = false;
		}

		if (occluding && !impl.occlusion_created) {
			impl.occlusion_width = (impl.width + 1U) / 2U;
			impl.occlusion_height = (impl.height + 1U) / 2U;
			const VkImageUsageFlags usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
											static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
											static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
			COLBY_SCENE_TAKE(impl.occlusion_raw,
							 vma_detail::image(allocator, impl.occlusion_width, impl.occlusion_height,
											   VK_FORMAT_R32G32_SFLOAT, usage, "creating the raw occlusion"));
			COLBY_SCENE_TAKE(
				impl.occlusion_raw_view,
				vma_detail::view(device, impl.occlusion_raw.get(), VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.occlusion_done,
							 vma_detail::image(allocator, impl.occlusion_width, impl.occlusion_height,
											   VK_FORMAT_R32G32_SFLOAT, usage, "creating the occlusion"));
			COLBY_SCENE_TAKE(impl.occlusion_done_view,
							 vma_detail::view(device, impl.occlusion_done.get(), VK_FORMAT_R32G32_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			auto occlusion_sets =
				vkutil::descriptor_sets(device, impl.descriptor_pool.get(),
										{impl.occlusion_prepass_layout.get(), impl.occlusion_raw_layout.get()},
										"allocating the occlusion sets");
			if (!occlusion_sets) {
				return std::unexpected(occlusion_sets.error());
			}
			impl.occlusion_prepass_set = (*occlusion_sets)[0];
			impl.occlusion_raw_set = (*occlusion_sets)[1];
			vkutil::write_image_descriptor(device, impl.occlusion_prepass_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_depth_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.occlusion_prepass_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_surfaces_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.occlusion_raw_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.occlusion_raw_view.get(), VK_NULL_HANDLE);
			impl.occlusion_created = true;
			impl.occlusion_started = false;
		}
		if (reflecting && !impl.reflection_created) {
			impl.reflection_width = (impl.width + 1U) / 2U;
			impl.reflection_height = (impl.height + 1U) / 2U;
			const VkImageUsageFlags usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
											static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
											static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
			COLBY_SCENE_TAKE(impl.reflection_raw,
							 vma_detail::image(allocator, impl.reflection_width, impl.reflection_height,
											   VK_FORMAT_R16G16B16A16_SFLOAT, usage, "creating the raw reflection"));
			COLBY_SCENE_TAKE(impl.reflection_raw_view,
							 vma_detail::view(device, impl.reflection_raw.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.reflection_averaged,
							 vma_detail::image(allocator, impl.reflection_width, impl.reflection_height,
											   VK_FORMAT_R16G16B16A16_SFLOAT, usage,
											   "creating the averaged reflection"));
			COLBY_SCENE_TAKE(impl.reflection_averaged_view,
							 vma_detail::view(device, impl.reflection_averaged.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.reflection_done,
							 vma_detail::image(allocator, impl.width, impl.height, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
											   "creating the reflection"));
			COLBY_SCENE_TAKE(impl.reflection_done_view,
							 vma_detail::view(device, impl.reflection_done.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			auto reflection_sets = vkutil::descriptor_sets(device, impl.descriptor_pool.get(),
														   {
															   impl.reflection_mirror_layout.get(),
															   impl.reflection_prepass_layout.get(),
															   impl.reflection_source_layout.get(),
															   impl.reflection_source_layout.get(),
														   },
														   "allocating the reflection sets");
			if (!reflection_sets) {
				return std::unexpected(reflection_sets.error());
			}
			impl.reflection_mirror_set = (*reflection_sets)[0];
			impl.reflection_prepass_set = (*reflection_sets)[1];
			impl.reflection_raw_set = (*reflection_sets)[2];
			impl.reflection_averaged_set = (*reflection_sets)[3];
			vkutil::write_buffer_descriptor(device, impl.reflection_mirror_set, 3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
											impl.reflection_tuning.get(), sizeof(ReflectionTuning));
			vkutil::write_image_descriptor(device, impl.reflection_mirror_set, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_depth_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_mirror_set, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_surfaces_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_mirror_set, 6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_material_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_prepass_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_depth_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_prepass_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.prepass_surfaces_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_raw_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.reflection_raw_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.reflection_averaged_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.reflection_averaged_view.get(), VK_NULL_HANDLE);
			impl.reflection_created = true;
			impl.reflection_started = false;
		}

		if (reflecting) {
			const Mat4 view_matrix = scene.camera.view();
			const Mat4 projection_matrix = scene.camera.projection(aspect);
			ReflectionTuning tuning;
			const Vec4 view_x = row_of(view_matrix, 0);
			const Vec4 view_y = row_of(view_matrix, 1);
			const Vec4 view_z = row_of(view_matrix, 2);
			tuning.view_x[0] = view_x.x;
			tuning.view_x[1] = view_x.y;
			tuning.view_x[2] = view_x.z;
			tuning.view_x[3] = view_x.w;
			tuning.view_y[0] = view_y.x;
			tuning.view_y[1] = view_y.y;
			tuning.view_y[2] = view_y.z;
			tuning.view_y[3] = view_y.w;
			tuning.view_z[0] = view_z.x;
			tuning.view_z[1] = view_z.y;
			tuning.view_z[2] = view_z.z;
			tuning.view_z[3] = view_z.w;
			tuning.lens[0] = projection_matrix[0][0];
			tuning.lens[1] = projection_matrix[1][1];
			tuning.lens[2] = projection_matrix[2][2];
			tuning.lens[3] = projection_matrix[3][2];
			tuning.size[0] = static_cast<float>(impl.width);
			tuning.size[1] = static_cast<float>(impl.height);
			tuning.size[2] = 0.0F;
			tuning.size[3] = reflection_strength;
			tuning.rect[0] = 0.0F;
			tuning.rect[1] = 0.0F;
			tuning.rect[2] = static_cast<float>(impl.width);
			tuning.rect[3] = static_cast<float>(impl.height);
			void* tuning_mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, impl.reflection_tuning.allocation(), &tuning_mapped);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the reflection tuning", result));
			}
			std::memcpy(tuning_mapped, &tuning, sizeof(tuning));
			vmaUnmapMemory(allocator, impl.reflection_tuning.allocation());
			if (!impl.reflection_bound) {
				vkutil::write_image_descriptor(device, impl.frame_set, 9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
											   impl.reflection_done_view.get(), VK_NULL_HANDLE);
				impl.reflection_bound = true;
			}
		} else if (impl.reflection_bound) {
			vkutil::write_image_descriptor(device, impl.frame_set, 9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.reflections.view.get(), VK_NULL_HANDLE);
			impl.reflection_bound = false;
		}

		if (occluding) {
			const float strength = occlusion_strength;
			const Mat4 view_matrix = scene.camera.view();
			const Mat4 projection_matrix = scene.camera.projection(aspect);
			OcclusionTuning tuning;
			const Vec4 view_x = row_of(view_matrix, 0);
			const Vec4 view_y = row_of(view_matrix, 1);
			const Vec4 view_z = row_of(view_matrix, 2);
			tuning.view_x[0] = view_x.x;
			tuning.view_x[1] = view_x.y;
			tuning.view_x[2] = view_x.z;
			tuning.view_x[3] = view_x.w;
			tuning.view_y[0] = view_y.x;
			tuning.view_y[1] = view_y.y;
			tuning.view_y[2] = view_y.z;
			tuning.view_y[3] = view_y.w;
			tuning.view_z[0] = view_z.x;
			tuning.view_z[1] = view_z.y;
			tuning.view_z[2] = view_z.z;
			tuning.view_z[3] = view_z.w;
			tuning.lens[0] = projection_matrix[0][0];
			tuning.lens[1] = projection_matrix[1][1];
			tuning.lens[2] = projection_matrix[2][2];
			tuning.lens[3] = projection_matrix[3][2];
			tuning.size[0] = static_cast<float>(impl.width);
			tuning.size[1] = static_cast<float>(impl.height);
			tuning.size[2] = OCCLUSION_RADIUS;
			tuning.size[3] = strength;
			void* tuning_mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, impl.occlusion_tuning.allocation(), &tuning_mapped);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the occlusion tuning", result));
			}
			std::memcpy(tuning_mapped, &tuning, sizeof(tuning));
			vmaUnmapMemory(allocator, impl.occlusion_tuning.allocation());
			if (!impl.occlusion_bound) {
				vkutil::write_image_descriptor(device, impl.frame_set, 8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
											   impl.occlusion_done_view.get(), VK_NULL_HANDLE);
				impl.occlusion_bound = true;
			}
		} else if (impl.occlusion_bound) {
			vkutil::write_image_descriptor(device, impl.frame_set, 8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.occlusion.view.get(), VK_NULL_HANDLE);
			impl.occlusion_bound = false;
		}

		const bool hazing = scene.haze > 0.0F;
		const bool focusing = scene.camera.is_focusing() && std::isfinite(scene.camera.focus) &&
							  std::isfinite(scene.camera.focus_range) && std::isfinite(scene.camera.blur);
		const Mat4 lens_matrix = scene.camera.projection(aspect);
		const VkImageUsageFlags effect_usage = static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
											   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
											   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
		if (hazing && !impl.haze_created) {
			impl.haze_width = std::max(1U, (impl.width + 1U) / 2U);
			impl.haze_height = std::max(1U, (impl.height + 1U) / 2U);
			COLBY_SCENE_TAKE(impl.haze_raw,
							 vma_detail::image(allocator, impl.haze_width, impl.haze_height,
											   VK_FORMAT_R16G16B16A16_SFLOAT, effect_usage, "creating the raw haze"));
			COLBY_SCENE_TAKE(impl.haze_raw_view,
							 vma_detail::view(device, impl.haze_raw.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.haze_averaged, vma_detail::image(allocator, impl.haze_width, impl.haze_height,
																   VK_FORMAT_R16G16B16A16_SFLOAT, effect_usage,
																   "creating the averaged haze"));
			COLBY_SCENE_TAKE(impl.haze_averaged_view,
							 vma_detail::view(device, impl.haze_averaged.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			auto sets = vkutil::descriptor_sets(device, impl.descriptor_pool.get(),
												{impl.haze_air_layout.get(), impl.haze_source_layout.get()},
												"allocating the haze sets");
			if (!sets) {
				return std::unexpected(sets.error());
			}
			impl.haze_air_set = (*sets)[0];
			impl.haze_raw_set = (*sets)[1];
			vkutil::write_buffer_descriptor(device, impl.haze_air_set, 7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
											impl.haze_tuning.get(), sizeof(HazeTuning));
			vkutil::write_image_descriptor(device, impl.haze_air_set, 8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.depth_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.haze_air_set, 9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.haze_averaged_view.get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl.haze_raw_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl.haze_raw_view.get(), VK_NULL_HANDLE);
			impl.haze_created = true;
		}
		if (hazing) {
			HazeTuning tuning;
			tuning.medium[0] = scene.haze;
			tuning.medium[1] = HAZE_REACH;
			tuning.medium[2] = lens_matrix[2][2];
			tuning.medium[3] = lens_matrix[3][2];
			tuning.size[0] = static_cast<float>(impl.width);
			tuning.size[1] = static_cast<float>(impl.height);
			tuning.rect[2] = static_cast<float>(impl.width);
			tuning.rect[3] = static_cast<float>(impl.height);
			void* mapped_tuning = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, impl.haze_tuning.allocation(), &mapped_tuning);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the haze tuning", result));
			}
			std::memcpy(mapped_tuning, &tuning, sizeof(tuning));
			vmaUnmapMemory(allocator, impl.haze_tuning.allocation());
		}
		if (focusing && !impl.focus_created) {
			impl.focus_width = std::max(1U, impl.width / 2U);
			impl.focus_height = std::max(1U, impl.height / 2U);
			COLBY_SCENE_TAKE(impl.focus_across, vma_detail::image(allocator, impl.focus_width, impl.focus_height,
																  VK_FORMAT_R16G16B16A16_SFLOAT, effect_usage,
																  "creating the across focus"));
			COLBY_SCENE_TAKE(impl.focus_across_view,
							 vma_detail::view(device, impl.focus_across.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_SCENE_TAKE(impl.focus_down,
							 vma_detail::image(allocator, impl.focus_width, impl.focus_height,
											   VK_FORMAT_R16G16B16A16_SFLOAT, effect_usage, "creating the down focus"));
			COLBY_SCENE_TAKE(impl.focus_down_view,
							 vma_detail::view(device, impl.focus_down.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
											  VK_IMAGE_ASPECT_COLOR_BIT));
			auto sets = vkutil::descriptor_sets(
				device, impl.descriptor_pool.get(),
				{impl.focus_texture_layout.get(), impl.focus_texture_layout.get(), impl.focus_texture_layout.get()},
				"allocating the focus sets");
			if (!sets) {
				return std::unexpected(sets.error());
			}
			impl.focus_picture_set = (*sets)[0];
			impl.focus_across_set = (*sets)[1];
			impl.focus_down_set = (*sets)[2];
			for (auto [set, view] : {
					 std::pair(impl.focus_picture_set, post.target_view()),
					 std::pair(impl.focus_across_set, impl.focus_across_view.get()),
					 std::pair(impl.focus_down_set, impl.focus_down_view.get()),
				 }) {
				vkutil::write_image_descriptor(device, set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, view, VK_NULL_HANDLE);
				vkutil::write_image_descriptor(device, set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
											   impl.focus_sampler.get());
			}
			impl.focus_created = true;
		}
		if (focusing) {
			FocusTuning tuning;
			tuning.lens[0] = scene.camera.focus;
			tuning.lens[1] = std::max(scene.camera.focus_range, FOCUS_MIN_RANGE);
			tuning.lens[2] = std::min(scene.camera.blur, FOCUS_MAX_BLUR);
			tuning.range[0] = lens_matrix[2][2];
			tuning.range[1] = lens_matrix[3][2];
			tuning.texel[0] = 1.0F / static_cast<float>(impl.focus_width);
			tuning.texel[1] = 1.0F / static_cast<float>(impl.focus_height);
			void* mapped_tuning = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, impl.focus_tuning.allocation(), &mapped_tuning);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the focus tuning", result));
			}
			std::memcpy(mapped_tuning, &tuning, sizeof(tuning));
			vmaUnmapMemory(allocator, impl.focus_tuning.allocation());
		}

		if (const VkResult result = vkResetCommandBuffer(impl.command, 0); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("resetting the scene command buffer", result));
		}
		VkCommandBufferBeginInfo begin{};
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (const VkResult result = vkBeginCommandBuffer(impl.command, &begin); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("beginning the scene pass", result));
		}

		// copies for the stand-ins and every newly uploaded picture, before the pass samples them.
		const std::array<UploadedTexture*, 7> standins{
			&impl.decal_atlas, &impl.environment, &impl.split,	&impl.occlusion,
			&impl.reflections, &impl.lightmap,	  &impl.probes,
		};
		std::vector<UploadedTexture*> pending(standins.begin(), standins.end());
		for (UploadedTexture& texture : impl.textures) {
			pending.push_back(&texture);
		}
		for (UploadedTexture* texture : pending) {
			if (!texture->pending) {
				continue;
			}
			vkutil::image_barrier(impl.command, texture->image.get(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
								  VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
								  VK_ACCESS_2_TRANSFER_WRITE_BIT, texture->levels, texture->layers);
			vkCmdCopyBufferToImage(impl.command, texture->staging.get(), texture->image.get(),
								   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
								   static_cast<std::uint32_t>(texture->copies.size()), texture->copies.data());
			vkutil::image_barrier(impl.command, texture->image.get(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  texture->levels, texture->layers);
			texture->pending = false;
		}

		/// one joined list of copies, each out of its strewing's own vertex
		/// buffer. kind 0 is the color pass, kind 1 the depth prepass and kind 2
		/// a shadow map (with `local` choosing the lamp pipelines).
		const auto draw_strewn = [&](const std::vector<StrewRun>& runs, std::uint32_t kind, bool local) {
			VkPipeline bound_pipeline = VK_NULL_HANDLE;
			std::size_t bound_slot = SIZE_MAX;
			for (const StrewRun& run : runs) {
				if (run.mesh >= impl.meshes.size() || run.material >= impl.materials.size() ||
					run.slot >= impl.strew_held.size() || !impl.strew_held[run.slot]) {
					continue;
				}
				const GpuMesh& mesh = impl.meshes[run.mesh];
				const GpuMaterial& material = impl.materials[run.material];
				VkPipeline pipeline = VK_NULL_HANDLE;
				if (kind == 0) {
					if (run.probed) {
						pipeline = run.masked ? impl.masked_probed_pipeline.get() : impl.probed_pipeline.get();
					} else {
						pipeline = run.masked ? impl.masked_pipeline.get() : impl.opaque_pipeline.get();
					}
				} else if (kind == 1) {
					pipeline = run.masked ? impl.prepass_masked_pipeline.get() : impl.prepass_opaque_pipeline.get();
				} else {
					pipeline = impl.maps->casting(local, run.masked, false);
				}
				if (pipeline == VK_NULL_HANDLE) {
					continue;
				}
				if (pipeline != bound_pipeline) {
					vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
					bound_pipeline = pipeline;
				}
				VkPipelineLayout layout = kind == 2 ? impl.maps->pipeline_layout() : impl.pipeline_layout.get();
				const std::uint32_t material_group = kind == 2 ? 2U : 1U;
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, material_group, 1,
										&material.set, 0, nullptr);
				const VkDeviceSize zero = 0;
				VkBuffer vertices = mesh.vertices.get();
				vkCmdBindVertexBuffers(impl.command, 0, 1, &vertices, &zero);
				if (bound_slot != run.slot) {
					VkBuffer copies = impl.strew_held[run.slot]->buffer.get();
					vkCmdBindVertexBuffers(impl.command, 1, 1, &copies, &zero);
					bound_slot = run.slot;
				}
				VkBuffer paint = mesh.paint.get() != VK_NULL_HANDLE ? mesh.paint.get() : impl.plain_buffer.get();
				vkCmdBindVertexBuffers(impl.command, 2, 1, &paint, &zero);
				vkCmdBindIndexBuffer(impl.command, mesh.indices.get(), 0, VK_INDEX_TYPE_UINT32);
				std::uint32_t first_index = 0;
				std::uint32_t index_count = mesh.index_count;
				if (run.level > 0 && static_cast<std::size_t>(run.level - 1) < mesh.levels.size()) {
					const LevelRun& level_run = mesh.levels[run.level - 1];
					first_index = level_run.first;
					index_count = level_run.count;
				}
				vkCmdDrawIndexed(impl.command, index_count, run.count, first_index, 0, run.first);
			}
		};

		if (scene.shadows) {
			impl.maps->record_depth_transition(impl.command);

			// one map's caster list, with the matrix slot already bound by its
			// caller. `local` picks the unbiased lamp pipelines rather than the
			// biased cascade ones.
			const auto draw_casters = [&](bool local) {
				VkPipeline bound_shadow = VK_NULL_HANDLE;
				if (shadow_instances.get() == VK_NULL_HANDLE) {
					return;
				}
				VkBuffer instance_buffer = shadow_instances.get();
				const VkDeviceSize instance_offset = 0;
				vkCmdBindVertexBuffers(impl.command, 1, 1, &instance_buffer, &instance_offset);
				for (const Batch& batch : shadow_batches) {
					if (batch.mesh >= impl.meshes.size() || batch.material >= impl.materials.size()) {
						continue;
					}
					const GpuMesh& mesh = impl.meshes[batch.mesh];
					const GpuMaterial& material = impl.materials[batch.material];
					VkPipeline pipeline = impl.maps->casting(local, batch.blend == Blend::Mask, mesh.skinned());
					if (pipeline == VK_NULL_HANDLE) {
						continue;
					}
					if (pipeline != bound_shadow) {
						vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
						bound_shadow = pipeline;
					}
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.maps->pipeline_layout(),
											2, 1, &material.set, 0, nullptr);
					const std::array vertex_buffers{
						mesh.vertices.get(),
						shadow_instances.get(),
						mesh.paint.get() != VK_NULL_HANDLE ? mesh.paint.get() : impl.plain_buffer.get(),
						mesh.skin.get(),
					};
					const std::array<VkDeviceSize, 4> offsets{0, 0, 0, 0};
					vkCmdBindVertexBuffers(impl.command, 0, 1, vertex_buffers.data(), offsets.data());
					vkCmdBindVertexBuffers(impl.command, 2, 1, &vertex_buffers[2], &offsets[2]);
					if (mesh.skinned()) {
						vkCmdBindVertexBuffers(impl.command, 3, 1, &vertex_buffers[3], &offsets[3]);
					}
					vkCmdBindIndexBuffer(impl.command, mesh.indices.get(), 0, VK_INDEX_TYPE_UINT32);
					std::uint32_t first_index = 0;
					std::uint32_t index_count = mesh.index_count;
					if (batch.level > 0 && static_cast<std::size_t>(batch.level - 1) < mesh.levels.size()) {
						const LevelRun& run = mesh.levels[batch.level - 1];
						first_index = run.first;
						index_count = run.count;
					}
					vkCmdDrawIndexed(impl.command, index_count, batch.count, first_index, 0, batch.first);
				}
			};

			for (std::uint32_t cascade = 0; cascade < shadow::CASCADES; ++cascade) {
				VkRenderingAttachmentInfo shadow_depth{};
				shadow_depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				shadow_depth.imageView = impl.maps->layer(cascade);
				shadow_depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
				shadow_depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
				shadow_depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				shadow_depth.clearValue.depthStencil.depth = 1.0F;
				VkRenderingInfo shadow_pass{};
				shadow_pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
				shadow_pass.renderArea = {
					.offset = {.x = 0, .y = 0},
					.extent = {.width = shadow::RESOLUTION, .height = shadow::RESOLUTION},
				};
				shadow_pass.layerCount = 1;
				shadow_pass.colorAttachmentCount = 0;
				shadow_pass.pDepthAttachment = &shadow_depth;
				vkCmdBeginRendering(impl.command, &shadow_pass);
				vkutil::full_viewport(impl.command, shadow::RESOLUTION, shadow::RESOLUTION);
				VkDescriptorSet matrix_set = impl.maps->slot(cascade);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.maps->pipeline_layout(), 0,
										1, &matrix_set, 0, nullptr);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.maps->pipeline_layout(), 1,
										1, &impl.joints_set, 0, nullptr);
				draw_casters(false);
				draw_strewn(impl.strew_casts[cascade], 2, false);
				vkCmdEndRendering(impl.command);
			}

			// every lamp map is one pass over the atlas's fifth layer: cleared
			// once, then cut to one tile at a time by the viewport and scissor.
			if (lamp_maps > 0) {
				VkRenderingAttachmentInfo lamp_depth{};
				lamp_depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				lamp_depth.imageView = impl.maps->layer(shadow::CASCADES);
				lamp_depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
				lamp_depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
				lamp_depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				lamp_depth.clearValue.depthStencil.depth = 1.0F;
				VkRenderingInfo lamp_pass{};
				lamp_pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
				lamp_pass.renderArea = {
					.offset = {.x = 0, .y = 0},
					.extent = {.width = shadow::RESOLUTION, .height = shadow::RESOLUTION},
				};
				lamp_pass.layerCount = 1;
				lamp_pass.colorAttachmentCount = 0;
				lamp_pass.pDepthAttachment = &lamp_depth;
				vkCmdBeginRendering(impl.command, &lamp_pass);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.maps->pipeline_layout(), 1,
										1, &impl.joints_set, 0, nullptr);
				for (std::uint32_t tile = 0; tile < std::min(lamp_maps, LOCAL_TILES); ++tile) {
					const auto [x, y, side] = shadow::Tile::local(tile).viewport();
					const VkViewport viewport{
						.x = static_cast<float>(x),
						.y = static_cast<float>(y + side),
						.width = static_cast<float>(side),
						.height = -static_cast<float>(side),
						.minDepth = 0.0F,
						.maxDepth = 1.0F,
					};
					const VkRect2D scissor{
						.offset = {.x = static_cast<std::int32_t>(x), .y = static_cast<std::int32_t>(y)},
						.extent = {.width = side, .height = side},
					};
					vkCmdSetViewport(impl.command, 0, 1, &viewport);
					vkCmdSetScissor(impl.command, 0, 1, &scissor);
					VkDescriptorSet matrix_set = impl.maps->slot(shadow::CASCADES + tile);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.maps->pipeline_layout(),
											0, 1, &matrix_set, 0, nullptr);
					draw_casters(true);
					draw_strewn(impl.strew_casts[shadow::CASCADES + tile], 2, true);
				}
				vkCmdEndRendering(impl.command);
			}
			impl.maps->record_sample_transition(impl.command);
		}
		const auto main_pipeline_of = [&](const Batch& batch, const GpuMesh& mesh) {
			if (batch.ambient == AMBIENT_PROBES) {
				if (mesh.skinned()) {
					if (batch.blend == Blend::Alpha) {
						return impl.skinned_blended_probed_pipeline.get();
					}
					return batch.blend == Blend::Mask ? impl.skinned_masked_probed_pipeline.get() :
														impl.skinned_probed_pipeline.get();
				}
				if (batch.blend == Blend::Alpha) {
					return impl.blended_probed_pipeline.get();
				}
				return batch.blend == Blend::Mask ? impl.masked_probed_pipeline.get() : impl.probed_pipeline.get();
			}
			if (mesh.skinned()) {
				if (batch.blend == Blend::Alpha) {
					return impl.skinned_blended_pipeline.get();
				}
				return batch.blend == Blend::Mask ? impl.skinned_masked_pipeline.get() :
													impl.skinned_opaque_pipeline.get();
			}
			if (batch.blend == Blend::Alpha) {
				return impl.blended_pipeline.get();
			}
			if (batch.ambient == AMBIENT_LIGHTMAP) {
				return batch.blend == Blend::Mask ? impl.masked_baked_pipeline.get() : impl.baked_pipeline.get();
			}
			return batch.blend == Blend::Mask ? impl.masked_pipeline.get() : impl.opaque_pipeline.get();
		};
		const auto prepass_pipeline_of = [&](const Batch& batch, const GpuMesh& mesh) {
			if (mesh.skinned()) {
				return batch.blend == Blend::Mask ? impl.prepass_skinned_masked_pipeline.get() :
													impl.prepass_skinned_opaque_pipeline.get();
			}
			return batch.blend == Blend::Mask ? impl.prepass_masked_pipeline.get() : impl.prepass_opaque_pipeline.get();
		};
		/// one batch list through its own placements or through the cover pass's compacted run.
		const auto draw_batch_list = [&](const std::vector<Batch>& list, int small_only, bool indirect,
										 std::size_t command_offset, auto&& pipeline_of) {
			VkPipeline bound_pipeline = VK_NULL_HANDLE;
			for (std::size_t index = 0; index < list.size(); ++index) {
				const Batch& batch = list[index];
				if ((small_only == 0 && batch.small) || (small_only == 1 && !batch.small) ||
					batch.mesh >= impl.meshes.size() || batch.material >= impl.materials.size()) {
					continue;
				}
				const GpuMesh& mesh = impl.meshes[batch.mesh];
				const GpuMaterial& material = impl.materials[batch.material];
				VkPipeline pipeline = pipeline_of(batch, mesh);
				if (pipeline == VK_NULL_HANDLE) {
					continue;
				}
				if (pipeline != bound_pipeline) {
					vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
					bound_pipeline = pipeline;
				}
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 1, 1,
										&material.set, 0, nullptr);
				const VkDeviceSize zero = 0;
				VkBuffer vertices = mesh.vertices.get();
				vkCmdBindVertexBuffers(impl.command, 0, 1, &vertices, &zero);
				VkBuffer instance_buffer = indirect ? impl.cover_compacted.get() : instances.get();
				const VkDeviceSize instance_offset = indirect ? batch.first * sizeof(Placement) : 0;
				vkCmdBindVertexBuffers(impl.command, 1, 1, &instance_buffer, &instance_offset);
				VkBuffer paint = mesh.paint.get() != VK_NULL_HANDLE ? mesh.paint.get() : impl.plain_buffer.get();
				vkCmdBindVertexBuffers(impl.command, 2, 1, &paint, &zero);
				if (mesh.skinned()) {
					VkBuffer skin = mesh.skin.get();
					vkCmdBindVertexBuffers(impl.command, 3, 1, &skin, &zero);
				}
				vkCmdBindIndexBuffer(impl.command, mesh.indices.get(), 0, VK_INDEX_TYPE_UINT32);
				if (indirect) {
					const VkDeviceSize command_at = (command_offset + index) * COVER_COMMAND_SIZE;
					vkCmdDrawIndexedIndirect(impl.command, impl.cover_commands.get(), command_at, 1,
											 COVER_COMMAND_SIZE);
					continue;
				}
				std::uint32_t first_index = 0;
				std::uint32_t index_count = mesh.index_count;
				if (batch.level > 0 && static_cast<std::size_t>(batch.level - 1) < mesh.levels.size()) {
					const LevelRun& run = mesh.levels[batch.level - 1];
					first_index = run.first;
					index_count = run.count;
				}
				vkCmdDrawIndexed(impl.command, index_count, batch.count, first_index, 0, batch.first);
			}
		};

		if (preparing) {
			const VkImageLayout before =
				impl.prepass_started ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
			const VkPipelineStageFlags2 before_stage =
				impl.prepass_started ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			const VkAccessFlags2 before_access = impl.prepass_started ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
			for (VkImage image : {impl.prepass_surfaces.get(), impl.prepass_material.get()}) {
				vkutil::image_barrier(impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, before,
									  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, before_stage, before_access,
									  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
									  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			}
			vkutil::image_barrier(impl.command, impl.prepass_depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT, before,
								  VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, before_stage, before_access,
								  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
								  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
			const bool split_small = cover_asked && impl.cover_small_count != 0;
			const auto begin_prepass = [&](VkAttachmentLoadOp load) {
				std::array<VkRenderingAttachmentInfo, 2> prepass_colors{};
				for (std::size_t color_index = 0; color_index < prepass_colors.size(); ++color_index) {
					prepass_colors[color_index].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
					prepass_colors[color_index].imageView =
						color_index == 0 ? impl.prepass_surfaces_view.get() : impl.prepass_material_view.get();
					prepass_colors[color_index].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
					prepass_colors[color_index].loadOp = load;
					prepass_colors[color_index].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				}
				VkRenderingAttachmentInfo prepass_depth{};
				prepass_depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				prepass_depth.imageView = impl.prepass_depth_view.get();
				prepass_depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
				prepass_depth.loadOp = load;
				prepass_depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				prepass_depth.clearValue.depthStencil.depth = 1.0F;
				VkRenderingInfo prepass_pass{};
				prepass_pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
				prepass_pass.renderArea = {
					.offset = {.x = 0, .y = 0},
					.extent = {.width = impl.width, .height = impl.height},
				};
				prepass_pass.layerCount = 1;
				prepass_pass.colorAttachmentCount = static_cast<std::uint32_t>(prepass_colors.size());
				prepass_pass.pColorAttachments = prepass_colors.data();
				prepass_pass.pDepthAttachment = &prepass_depth;
				vkCmdBeginRendering(impl.command, &prepass_pass);
				vkutil::full_viewport(impl.command, impl.width, impl.height);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 0, 1,
										&impl.frame_set, 0, nullptr);
				VkDescriptorSet shadows = impl.maps->sample_set();
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 2, 1,
										&shadows, 0, nullptr);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 3, 1,
										&impl.joints_set, 0, nullptr);
			};

			begin_prepass(VK_ATTACHMENT_LOAD_OP_CLEAR);
			draw_batch_list(batches, 0, false, 0, prepass_pipeline_of);
			draw_strewn(impl.strew_picture, 1, false);
			vkCmdEndRendering(impl.command);

			if (cover_asked) {
				vkutil::image_barrier(
					impl.command, impl.prepass_depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT,
					VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
				if (!impl.cover_pyramid_started) {
					vkutil::image_barrier(impl.command, impl.cover_pyramid.get(), VK_IMAGE_ASPECT_COLOR_BIT,
										  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
										  VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
										  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
										  impl.cover_pyramid_levels, 1);
					impl.cover_pyramid_started = true;
				}
				const auto dispatch_rows = [](std::uint32_t count, std::uint32_t row) {
					return (count + row - 1U) / row;
				};
				const auto shader_write_to_read = [&] {
					memory_barrier(impl.command, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
								   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
				};
				const std::uint32_t levels = cover_levels_over(impl.width, impl.height);
				auto [across, down] = cover_level_size(0, impl.width, impl.height);
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_first_pipeline.get());
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE,
										impl.cover_first_pipeline_layout.get(), 0, 1, &impl.cover_first_set, 0,
										nullptr);
				vkCmdDispatch(impl.command, dispatch_rows(across, COVER_TILE), dispatch_rows(down, COVER_TILE), 1);
				shader_write_to_read();
				for (std::uint32_t level = 1; level < levels; ++level) {
					std::tie(across, down) = cover_level_size(level, impl.width, impl.height);
					vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_next_pipeline.get());
					VkDescriptorSet next_set = impl.cover_next_sets[level - 1U];
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE,
											impl.cover_next_pipeline_layout.get(), 0, 1, &next_set, 0, nullptr);
					vkCmdDispatch(impl.command, dispatch_rows(across, COVER_TILE), dispatch_rows(down, COVER_TILE), 1);
					shader_write_to_read();
				}
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_test_pipeline.get());
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE,
										impl.cover_lists_pipeline_layout.get(), 0, 1, &impl.cover_lists_set, 0,
										nullptr);
				vkCmdDispatch(impl.command, dispatch_rows(impl.cover_instances, COVER_ROW), 1, 1);
				shader_write_to_read();
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_count_pipeline.get());
				const std::uint32_t chunk_dispatches =
					dispatch_rows(dispatch_rows(impl.cover_instances, COVER_CHUNK), COVER_ROW);
				vkCmdDispatch(impl.command, chunk_dispatches, 1, 1);
				shader_write_to_read();
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_gather_pipeline.get());
				vkCmdDispatch(impl.command, chunk_dispatches, 1, 1);
				shader_write_to_read();
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cover_compact_pipeline.get());
				vkCmdDispatch(impl.command, dispatch_rows(impl.cover_instances, COVER_ROW), 1, 1);
				memory_barrier(impl.command, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
							   static_cast<VkPipelineStageFlags2>(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) |
								   static_cast<VkPipelineStageFlags2>(VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT),
							   static_cast<VkAccessFlags2>(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) |
								   static_cast<VkAccessFlags2>(VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT));
				impl.cover_indirect = true;

				if (split_small) {
					vkutil::image_barrier(
						impl.command, impl.prepass_depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT,
						VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
						VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
						VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
					begin_prepass(VK_ATTACHMENT_LOAD_OP_LOAD);
					draw_batch_list(batches, 1, true, 0, prepass_pipeline_of);
					vkCmdEndRendering(impl.command);
				}
			}

			for (VkImage image : {impl.prepass_surfaces.get(), impl.prepass_material.get()}) {
				vkutil::image_barrier(
					impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
			const bool depth_already_shader = cover_asked && !split_small;
			vkutil::image_barrier(impl.command, impl.prepass_depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT,
								  !depth_already_shader ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL :
														  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  !depth_already_shader ? VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT :
														  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
								  !depth_already_shader ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT :
														  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			impl.prepass_started = true;
		}
		if (occluding) {
			const VkImageLayout before =
				impl.occlusion_started ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
			const VkPipelineStageFlags2 before_stage =
				impl.occlusion_started ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			const VkAccessFlags2 before_access = impl.occlusion_started ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
			const auto color_pass = [&](VkImage image, VkImageView view, VkPipeline pipeline, VkPipelineLayout layout,
										bool blur) {
				vkutil::image_barrier(impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, before,
									  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, before_stage, before_access,
									  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
									  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
				VkRenderingAttachmentInfo target{};
				target.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				target.imageView = view;
				target.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
				target.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
				target.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				target.clearValue.color.float32[0] = 1.0F;
				VkRenderingInfo pass{};
				pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
				pass.renderArea = {
					.offset = {.x = 0, .y = 0},
					.extent = {.width = impl.occlusion_width, .height = impl.occlusion_height},
				};
				pass.layerCount = 1;
				pass.colorAttachmentCount = 1;
				pass.pColorAttachments = &target;
				vkCmdBeginRendering(impl.command, &pass);
				vkutil::full_viewport(impl.command, impl.occlusion_width, impl.occlusion_height);
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
										&impl.occlusion_numbers_set, 0, nullptr);
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
										&impl.occlusion_prepass_set, 0, nullptr);
				if (blur) {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1,
											&impl.occlusion_raw_set, 0, nullptr);
				}
				vkCmdDraw(impl.command, 3, 1, 0, 0);
				vkCmdEndRendering(impl.command);
				vkutil::image_barrier(
					impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			};
			color_pass(impl.occlusion_raw.get(), impl.occlusion_raw_view.get(), impl.occlusion_estimate_pipeline.get(),
					   impl.occlusion_estimate_layout.get(), false);
			color_pass(impl.occlusion_done.get(), impl.occlusion_done_view.get(), impl.occlusion_blur_pipeline.get(),
					   impl.occlusion_blur_layout.get(), true);
			impl.occlusion_started = true;
		}

		if (reflecting) {
			impl.maps->record_sample_transition(impl.command);
			const VkImageLayout before =
				impl.reflection_started ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
			const VkPipelineStageFlags2 before_stage =
				impl.reflection_started ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			const VkAccessFlags2 before_access = impl.reflection_started ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
			const auto reflection_pass = [&](VkImage image, VkImageView view, std::uint32_t pass_width,
											 std::uint32_t pass_height, VkPipeline pipeline, VkPipelineLayout layout,
											 int source_kind) {
				vkutil::image_barrier(impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, before,
									  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, before_stage, before_access,
									  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
									  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
				VkRenderingAttachmentInfo target{};
				target.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				target.imageView = view;
				target.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
				target.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
				target.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				VkRenderingInfo pass{};
				pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
				pass.renderArea = {
					.offset = {.x = 0, .y = 0},
					.extent = {.width = pass_width, .height = pass_height},
				};
				pass.layerCount = 1;
				pass.colorAttachmentCount = 1;
				pass.pColorAttachments = &target;
				vkCmdBeginRendering(impl.command, &pass);
				vkutil::full_viewport(impl.command, pass_width, pass_height);
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
				if (source_kind == 0) {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
											&impl.frame_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
											&impl.reflection_mirror_set, 0, nullptr);
					VkDescriptorSet shadow_set = impl.maps->sample_set();
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &shadow_set, 0,
											nullptr);
				} else {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
											&impl.reflection_numbers_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
											&impl.reflection_prepass_set, 0, nullptr);
					VkDescriptorSet source = source_kind == 1 ? impl.reflection_raw_set : impl.reflection_averaged_set;
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &source, 0,
											nullptr);
				}
				vkCmdDraw(impl.command, 3, 1, 0, 0);
				vkCmdEndRendering(impl.command);
				vkutil::image_barrier(
					impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			};
			reflection_pass(impl.reflection_raw.get(), impl.reflection_raw_view.get(), impl.reflection_width,
							impl.reflection_height, impl.reflection_trace_pipeline.get(),
							impl.reflection_trace_layout.get(), 0);
			reflection_pass(impl.reflection_averaged.get(), impl.reflection_averaged_view.get(), impl.reflection_width,
							impl.reflection_height, impl.reflection_average_pipeline.get(),
							impl.reflection_filter_layout.get(), 1);
			reflection_pass(impl.reflection_done.get(), impl.reflection_done_view.get(), impl.width, impl.height,
							impl.reflection_upsample_pipeline.get(), impl.reflection_filter_layout.get(), 2);
			impl.reflection_started = true;
		}

		impl.maps->record_sample_transition(impl.command);

		post.prepare_target(impl.command);
		if (!impl.depth_started || impl.depth_shader_read) {
			const bool first = !impl.depth_started;
			vkutil::image_barrier(impl.command, impl.depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT,
								  first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
								  first ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
								  first ? 0 : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
								  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
			impl.depth_started = true;
			impl.depth_shader_read = false;
		}

		VkRenderingAttachmentInfo color{};
		color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		color.imageView = post.target_view();
		color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		color.clearValue.color.float32[0] = std::clamp(scene.clear.x, 0.0F, 1.0F);
		color.clearValue.color.float32[1] = std::clamp(scene.clear.y, 0.0F, 1.0F);
		color.clearValue.color.float32[2] = std::clamp(scene.clear.z, 0.0F, 1.0F);
		color.clearValue.color.float32[3] = 1.0F;
		VkRenderingAttachmentInfo depth{};
		depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		depth.imageView = impl.depth_view.get();
		depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		depth.clearValue.depthStencil.depth = 1.0F;
		VkRenderingInfo rendering{};
		rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		rendering.renderArea = {
			.offset = {.x = 0, .y = 0},
			.extent = {.width = impl.width, .height = impl.height},
		};
		rendering.layerCount = 1;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachments = &color;
		rendering.pDepthAttachment = &depth;
		vkCmdBeginRendering(impl.command, &rendering);
		vkutil::full_viewport(impl.command, impl.width, impl.height);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 0, 1,
								&impl.frame_set, 0, nullptr);
		VkDescriptorSet shadow_set = impl.maps->sample_set();
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 2, 1,
								&shadow_set, 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 3, 1,
								&impl.joints_set, 0, nullptr);
		if (instances.get() != VK_NULL_HANDLE) {
			const VkDeviceSize zero = 0;
			VkBuffer instance_buffer = instances.get();
			vkCmdBindVertexBuffers(impl.command, 1, 1, &instance_buffer, &zero);
		}
		draw_batch_list(batches, -1, impl.cover_indirect, 0, main_pipeline_of);
		draw_strewn(impl.strew_picture, 0, false);
		if (instances.get() != VK_NULL_HANDLE) {
			const VkDeviceSize zero = 0;
			VkBuffer instance_buffer = instances.get();
			vkCmdBindVertexBuffers(impl.command, 1, 1, &instance_buffer, &zero);
		}
		if (!impl.line_scratch.empty()) {
			const VkDeviceSize zero = 0;
			VkBuffer vertices = impl.line_vertices.get();
			vkCmdBindVertexBuffers(impl.command, 0, 1, &vertices, &zero);
			const auto tested = static_cast<std::uint32_t>(impl.line_tested);
			const auto total = static_cast<std::uint32_t>(impl.line_scratch.size());
			if (tested != 0) {
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.line_behind_pipeline.get());
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.line_pipeline_layout.get(),
										0, 1, &impl.frame_set, 0, nullptr);
				vkCmdDraw(impl.command, tested, 1, 0, 0);
			}
			if (total != tested) {
				vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.line_over_pipeline.get());
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.line_pipeline_layout.get(),
										0, 1, &impl.frame_set, 0, nullptr);
				vkCmdDraw(impl.command, total - tested, 1, tested, 0);
			}
		}
		draw_batch_list(blended, -1, impl.cover_indirect, batches.size(), main_pipeline_of);
		if (!impl.spark_cloud.runs.empty() && impl.spark_pipelines[0] && impl.spark_pipelines[1]) {
			vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.spark_pipeline_layout.get(), 0,
									1, &impl.frame_set, 0, nullptr);
			const VkDeviceSize zero = 0;
			VkBuffer spark_buffer = impl.spark_instances.get();
			vkCmdBindVertexBuffers(impl.command, 0, 1, &spark_buffer, &zero);
			int bound_spark_pipeline = -1;
			for (const SparkRun& run : impl.spark_cloud.runs) {
				if (run.texture >= impl.spark_groups.size() || !impl.spark_groups[run.texture]) {
					continue;
				}
				const int pipeline_index = run.blend == core::abi::SparkBlend::Alpha ? 1 : 0;
				if (bound_spark_pipeline != pipeline_index) {
					vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
									  impl.spark_pipelines[pipeline_index].get());
					bound_spark_pipeline = pipeline_index;
				}
				VkDescriptorSet picture_set = impl.spark_groups[run.texture]->set;
				vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.spark_pipeline_layout.get(),
										1, 1, &picture_set, 0, nullptr);
				vkCmdDraw(impl.command, 4, run.count, 0, run.first);
			}
		}
		vkCmdEndRendering(impl.command);

		if (hazing || focusing) {
			vkutil::image_barrier(impl.command, impl.depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT,
								  VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
								  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			impl.depth_shader_read = true;
		}
		const auto effect_pass = [&](VkImage image, VkImageView view, std::uint32_t pass_width,
									 std::uint32_t pass_height, VkPipeline pipeline, VkImageLayout before,
									 VkAttachmentLoadOp load, auto&& bind) {
			const bool sampled = before == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			if (before != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
				vkutil::image_barrier(
					impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, before, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					sampled ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
					sampled ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			}
			VkRenderingAttachmentInfo target{};
			target.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
			target.imageView = view;
			target.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			target.loadOp = load;
			target.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			VkRenderingInfo pass{};
			pass.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
			pass.renderArea = {.offset = {.x = 0, .y = 0}, .extent = {.width = pass_width, .height = pass_height}};
			pass.layerCount = 1;
			pass.colorAttachmentCount = 1;
			pass.pColorAttachments = &target;
			vkCmdBeginRendering(impl.command, &pass);
			vkutil::full_viewport(impl.command, pass_width, pass_height);
			vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
			bind();
			vkCmdDraw(impl.command, 3, 1, 0, 0);
			vkCmdEndRendering(impl.command);
			if (image != post.target_image()) {
				vkutil::image_barrier(
					impl.command, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
		};
		if (hazing) {
			const VkImageLayout held =
				impl.haze_started ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
			if (!impl.haze_started) {
				vkutil::image_barrier(impl.command, impl.haze_averaged.get(), VK_IMAGE_ASPECT_COLOR_BIT,
									  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
									  VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
									  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
			effect_pass(impl.haze_raw.get(), impl.haze_raw_view.get(), impl.haze_width, impl.haze_height,
						impl.haze_march_pipeline.get(), held, VK_ATTACHMENT_LOAD_OP_CLEAR, [&] {
							vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
													impl.haze_march_layout.get(), 0, 1, &impl.frame_set, 0, nullptr);
							vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
													impl.haze_march_layout.get(), 1, 1, &impl.haze_air_set, 0, nullptr);
							VkDescriptorSet shadows = impl.maps->sample_set();
							vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
													impl.haze_march_layout.get(), 2, 1, &shadows, 0, nullptr);
						});
			effect_pass(
				impl.haze_averaged.get(), impl.haze_averaged_view.get(), impl.haze_width, impl.haze_height,
				impl.haze_average_pipeline.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ATTACHMENT_LOAD_OP_CLEAR,
				[&] {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.haze_average_layout.get(), 0, 1, &impl.haze_numbers_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.haze_average_layout.get(), 1, 1, &impl.haze_depth_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.haze_average_layout.get(), 2, 1, &impl.haze_raw_set, 0, nullptr);
				});
			effect_pass(post.target_image(), post.target_view(), impl.width, impl.height,
						impl.haze_apply_pipeline.get(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
						VK_ATTACHMENT_LOAD_OP_LOAD, [&] {
							vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
													impl.haze_apply_layout.get(), 0, 1, &impl.frame_set, 0, nullptr);
							vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
													impl.haze_apply_layout.get(), 1, 1, &impl.haze_air_set, 0, nullptr);
						});
			impl.haze_started = true;
		}
		if (focusing) {
			vkutil::image_barrier(impl.command, post.target_image(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
								  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
								  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			const VkImageLayout held =
				impl.focus_started ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
			effect_pass(
				impl.focus_across.get(), impl.focus_across_view.get(), impl.focus_width, impl.focus_height,
				impl.focus_across_pipeline.get(), held, VK_ATTACHMENT_LOAD_OP_CLEAR, [&] {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.focus_across_layout.get(), 0, 1, &impl.focus_numbers_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.focus_across_layout.get(), 1, 1, &impl.focus_picture_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS,
											impl.focus_across_layout.get(), 2, 1, &impl.focus_depth_set, 0, nullptr);
				});
			effect_pass(
				impl.focus_down.get(), impl.focus_down_view.get(), impl.focus_width, impl.focus_height,
				impl.focus_down_pipeline.get(), held, VK_ATTACHMENT_LOAD_OP_CLEAR, [&] {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.focus_down_layout.get(),
											0, 1, &impl.focus_numbers_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.focus_down_layout.get(),
											1, 1, &impl.focus_across_set, 0, nullptr);
				});
			vkutil::image_barrier(impl.command, post.target_image(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
								  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
								  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			effect_pass(
				post.target_image(), post.target_view(), impl.width, impl.height, impl.focus_over_pipeline.get(),
				VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_ATTACHMENT_LOAD_OP_LOAD, [&] {
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.focus_over_layout.get(),
											0, 1, &impl.focus_numbers_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.focus_over_layout.get(),
											1, 1, &impl.focus_down_set, 0, nullptr);
					vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.focus_over_layout.get(),
											2, 1, &impl.focus_depth_set, 0, nullptr);
				});
			impl.focus_started = true;
		}

		if (const VkResult result = vkEndCommandBuffer(impl.command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("ending the scene pass", result));
		}
		if (auto submitted = vkutil::submit_and_wait(gpu.graphics_queue(), impl.command, "submitting the scene pass");
			!submitted) {
			return std::unexpected(submitted.error());
		}
		return {};
	}

	core::Result<DecalAtlasReadback> SceneRenderer::decal_atlas_readback() const {
		return copied_decal_atlas(*impl_);
	}

	SceneDrawReadback SceneRenderer::draw_readback() const {
		return impl_->draw;
	}

	core::Result<CoverReadback> SceneRenderer::cover_readback() const {
		const Impl& impl = *impl_;
		CoverReadback out{};
		out.ran = impl.cover_indirect;
		out.small = impl.cover_small_count;
		out.batches = impl.cover_batch_count;
		out.pyramid_levels = cover_levels_over(impl.width, impl.height);
		if (!out.ran) {
			return out;
		}
		auto tally = buffer_words(impl, impl.cover_tally, 2, "reading the cover tally");
		if (!tally) {
			return std::unexpected(tally.error());
		}
		out.instances = (*tally)[0];
		out.triangles = (*tally)[1];
		auto kept = buffer_words(impl, impl.cover_kept, impl.cover_instances, "reading the cover kept words");
		if (!kept) {
			return std::unexpected(kept.error());
		}
		out.kept = std::move(*kept);
		auto commands =
			buffer_words(impl, impl.cover_commands, impl.cover_batch_count * 5U, "reading the cover commands");
		if (!commands) {
			return std::unexpected(commands.error());
		}
		out.commands = std::move(*commands);
		auto reaches = buffer_words(impl, impl.cover_reaches, impl.cover_instances * 16U, "reading the cover reaches");
		if (!reaches) {
			return std::unexpected(reaches.error());
		}
		out.reaches = std::move(*reaches);
		return out;
	}

	StrewReadback SceneRenderer::strew_readback() const {
		return impl_->strew_draw;
	}

	core::Result<SparkReadback> SceneRenderer::sparks_readback() const {
		const Impl& impl = *impl_;
		SparkReadback out{};
		out.run_count = static_cast<std::uint32_t>(impl.spark_cloud.runs.size());
		out.instance_count = static_cast<std::uint32_t>(impl.spark_cloud.sorted.size());
		out.capacity = static_cast<std::uint32_t>(std::min<std::size_t>(impl.spark_capacity, UINT32_MAX));
		out.pipelines = impl.spark_pipelines[0] && impl.spark_pipelines[1] ? 2U : 0U;
		out.runs.reserve(impl.spark_cloud.runs.size());
		for (const SparkRun& run : impl.spark_cloud.runs) {
			out.runs.push_back(SparkRunReadback{
				.blend = run.blend == core::abi::SparkBlend::Alpha ? 1U : 0U,
				.texture = TextureId(run.texture),
				.first = run.first,
				.count = run.count,
			});
		}
		if (out.instance_count == 0) {
			return out;
		}
		auto words =
			buffer_words(impl, impl.spark_instances, out.instance_count * 8U, "reading the particle instances");
		if (!words) {
			return std::unexpected(words.error());
		}
		out.instance_words.reserve(out.instance_count);
		for (std::uint32_t index = 0; index < out.instance_count; ++index) {
			std::array<std::uint32_t, 8> instance{};
			for (std::uint32_t word = 0; word < 8U; ++word) {
				instance[word] = (*words)[(index * 8U) + word];
			}
			out.instance_words.push_back(instance);
		}
		return out;
	}

	core::Result<LinesReadback> SceneRenderer::lines_readback() const {
		const Impl& impl = *impl_;
		LinesReadback out{};
		out.tested_vertices = static_cast<std::uint32_t>(impl.line_tested);
		out.total_vertices = static_cast<std::uint32_t>(impl.line_scratch.size());
		out.capacity = static_cast<std::uint32_t>(std::min<std::size_t>(impl.line_capacity, UINT32_MAX));
		if (out.total_vertices == 0) {
			return out;
		}
		auto words = buffer_words(impl, impl.line_vertices, out.total_vertices * 6U, "reading the debug line vertices");
		if (!words) {
			return std::unexpected(words.error());
		}
		out.vertex_words.reserve(out.total_vertices);
		for (std::uint32_t index = 0; index < out.total_vertices; ++index) {
			std::array<std::uint32_t, 6> vertex{};
			for (std::uint32_t word = 0; word < 6U; ++word) {
				vertex[word] = (*words)[(index * 6U) + word];
			}
			out.vertex_words.push_back(vertex);
		}
		return out;
	}

	core::Result<LightmapReadback> SceneRenderer::lightmap_readback() const {
		const Impl& impl = *impl_;
		LightmapReadback out{};
		out.reading = impl.lightmap_reading;
		out.source_slot = impl.lightmap_slot;
		out.source_revision = impl.lightmap_revision;
		out.width = impl.lightmap_width;
		out.height = impl.lightmap_height;
		out.handed = static_cast<std::uint32_t>(impl.lightmap_written.size());
		out.capacity = core::abi::MAX_ENTITIES;
		out.rebinds = impl.lightmap_rebinds;
		if (out.handed == 0) {
			return out;
		}
		auto words = buffer_words(impl, impl.places_buffer, out.handed * 4U, "reading the lightmap places");
		if (!words) {
			return std::unexpected(words.error());
		}
		out.place_words.reserve(out.handed);
		for (std::uint32_t index = 0; index < out.handed; ++index) {
			std::array<std::uint32_t, 4> place{};
			for (std::uint32_t word = 0; word < 4U; ++word) {
				place[word] = (*words)[(index * 4U) + word];
			}
			out.place_words.push_back(place);
		}
		return out;
	}

	ProbesReadback SceneRenderer::probes_readback() const {
		const Impl& impl = *impl_;
		ProbesReadback out{};
		out.reading = impl.probes_reading;
		out.source_slot = impl.probes_slot;
		out.source_revision = impl.probes_revision;
		out.width = impl.probes_width;
		out.height = impl.probes_height;
		out.rebinds = impl.probes_rebinds;
		out.grid = {impl.probe_grid.from.x, impl.probe_grid.from.y, impl.probe_grid.from.z, impl.probe_grid.step};
		out.counts = {impl.probe_grid.counts[0], impl.probe_grid.counts[1], impl.probe_grid.counts[2], 0};
		return out;
	}

	core::Result<std::vector<Mat4>> SceneRenderer::joints_readback() const {
		const Impl& impl = *impl_;
		std::vector<Mat4> out(impl.joint_count, Mat4(1.0F));
		if (out.empty()) {
			return out;
		}
		void* mapped = nullptr;
		if (const VkResult result = vmaMapMemory(impl.gpu->allocator(), impl.joints_buffer.allocation(), &mapped);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("mapping the joints readback", result));
		}
		const auto* lanes = static_cast<const float*>(mapped);
		for (Mat4& matrix : out) {
			for (int column = 0; column < 4; ++column) {
				for (int row = 0; row < 4; ++row) {
					matrix[column][row] = *lanes;
					++lanes;
				}
			}
		}
		vmaUnmapMemory(impl.gpu->allocator(), impl.joints_buffer.allocation());
		return out;
	}

	core::Result<SceneNumericBuffers> SceneRenderer::numeric_buffers() {
		const Impl& impl = *impl_;
		const bool prepass_drawn = impl.prepass_created && impl.prepass_started;
		const std::size_t texels = static_cast<std::size_t>(impl.width) * impl.height;
		SceneNumericBuffers out;
		out.width = impl.width;
		out.height = impl.height;
		if (prepass_drawn) {
			auto depth_bytes = copied_image(impl, impl.prepass_depth.get(), VK_IMAGE_ASPECT_DEPTH_BIT, impl.width,
											impl.height, texels * 4U, "copying the prepass depth");
			if (!depth_bytes) {
				return std::unexpected(depth_bytes.error());
			}
			out.prepass_depth.resize(texels);
			for (std::size_t index = 0; index < texels; ++index) {
				out.prepass_depth[index] = std::bit_cast<float>(little_u32(depth_bytes->data() + (index * 4U)));
			}
			auto surface_bytes = copied_image(impl, impl.prepass_surfaces.get(), VK_IMAGE_ASPECT_COLOR_BIT, impl.width,
											  impl.height, texels * 8U, "copying the prepass surfaces");
			if (!surface_bytes) {
				return std::unexpected(surface_bytes.error());
			}
			out.prepass_surfaces.resize(texels);
			for (std::size_t index = 0; index < texels; ++index) {
				for (std::size_t channel = 0; channel < 4; ++channel) {
					out.prepass_surfaces[index][channel] =
						half_into(little_u16(surface_bytes->data() + (index * 8U) + (channel * 2U)));
				}
			}
			auto material_bytes = copied_image(impl, impl.prepass_material.get(), VK_IMAGE_ASPECT_COLOR_BIT, impl.width,
											   impl.height, texels * 8U, "copying the prepass material");
			if (!material_bytes) {
				return std::unexpected(material_bytes.error());
			}
			out.prepass_material.resize(texels);
			for (std::size_t index = 0; index < texels; ++index) {
				for (std::size_t channel = 0; channel < 4; ++channel) {
					out.prepass_material[index][channel] =
						half_into(little_u16(material_bytes->data() + (index * 8U) + (channel * 2U)));
				}
			}
		}
		if (impl.occlusion_started) {
			const std::size_t half_texels = static_cast<std::size_t>(impl.occlusion_width) * impl.occlusion_height;
			auto occlusion_bytes =
				copied_image(impl, impl.occlusion_done.get(), VK_IMAGE_ASPECT_COLOR_BIT, impl.occlusion_width,
							 impl.occlusion_height, half_texels * 8U, "copying the occlusion values");
			if (!occlusion_bytes) {
				return std::unexpected(occlusion_bytes.error());
			}
			out.occlusion_width = impl.occlusion_width;
			out.occlusion_height = impl.occlusion_height;
			out.occlusion.resize(half_texels);
			for (std::size_t index = 0; index < half_texels; ++index) {
				for (std::size_t channel = 0; channel < 2; ++channel) {
					out.occlusion[index][channel] =
						std::bit_cast<float>(little_u32(occlusion_bytes->data() + (index * 8U) + (channel * 4U)));
				}
			}
			auto raw_bytes =
				copied_image(impl, impl.occlusion_raw.get(), VK_IMAGE_ASPECT_COLOR_BIT, impl.occlusion_width,
							 impl.occlusion_height, half_texels * 8U, "copying the raw occlusion values");
			if (!raw_bytes) {
				return std::unexpected(raw_bytes.error());
			}
			out.occlusion_raw.resize(half_texels);
			for (std::size_t index = 0; index < half_texels; ++index) {
				for (std::size_t channel = 0; channel < 2; ++channel) {
					out.occlusion_raw[index][channel] =
						std::bit_cast<float>(little_u32(raw_bytes->data() + (index * 8U) + (channel * 4U)));
				}
			}
		}
		const auto copy_rgba16 = [&](VkImage image, std::uint32_t image_width, std::uint32_t image_height,
									 std::vector<std::array<float, 4>>& out_values,
									 const char* action) -> core::Result<> {
			const std::size_t count = static_cast<std::size_t>(image_width) * image_height;
			auto bytes =
				copied_image(impl, image, VK_IMAGE_ASPECT_COLOR_BIT, image_width, image_height, count * 8U, action);
			if (!bytes) {
				return std::unexpected(bytes.error());
			}
			out_values.resize(count);
			for (std::size_t index = 0; index < count; ++index) {
				for (std::size_t channel = 0; channel < 4; ++channel) {
					out_values[index][channel] = half_into(little_u16(bytes->data() + (index * 8U) + (channel * 2U)));
				}
			}
			return {};
		};

		if (impl.reflection_started) {
			out.reflection_width = impl.reflection_width;
			out.reflection_height = impl.reflection_height;
			if (auto copied = copy_rgba16(impl.reflection_done.get(), impl.width, impl.height, out.reflection,
										  "copying the reflection values");
				!copied) {
				return std::unexpected(copied.error());
			}
			if (auto copied = copy_rgba16(impl.reflection_raw.get(), impl.reflection_width, impl.reflection_height,
										  out.reflection_raw, "copying the raw reflection values");
				!copied) {
				return std::unexpected(copied.error());
			}
		}
		if (impl.haze_started) {
			out.haze_width = impl.haze_width;
			out.haze_height = impl.haze_height;
			if (auto copied = copy_rgba16(impl.haze_averaged.get(), impl.haze_width, impl.haze_height, out.haze,
										  "copying the haze values");
				!copied) {
				return std::unexpected(copied.error());
			}
			if (auto copied = copy_rgba16(impl.haze_raw.get(), impl.haze_width, impl.haze_height, out.haze_raw,
										  "copying the raw haze values");
				!copied) {
				return std::unexpected(copied.error());
			}
		}
		if (impl.focus_started) {
			out.focus_width = impl.focus_width;
			out.focus_height = impl.focus_height;
			if (auto copied = copy_rgba16(impl.focus_across.get(), impl.focus_width, impl.focus_height,
										  out.focus_across, "copying the across focus values");
				!copied) {
				return std::unexpected(copied.error());
			}
			if (auto copied = copy_rgba16(impl.focus_down.get(), impl.focus_width, impl.focus_height, out.focus_down,
										  "copying the down focus values");
				!copied) {
				return std::unexpected(copied.error());
			}
		}
		return out;
	}

	// NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)

#undef COLBY_SCENE_TAKE

} // namespace colby::engine
