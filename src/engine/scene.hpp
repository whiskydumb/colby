#pragma once

// the mesh/pbr scene pass: registry upload, frustum culling, batching and the
// draw into the post chain's hdr target.

#include "core/abi/camera.hpp"
#include "core/abi/debug.hpp"
#include "core/abi/decal.hpp"
#include "core/abi/entity.hpp"
#include "core/abi/material.hpp"
#include "core/abi/mesh.hpp"
#include "core/abi/pose.hpp"
#include "core/abi/probes.hpp"
#include "core/abi/skeleton.hpp"
#include "core/abi/strew_layout.hpp"
#include "core/abi/texture.hpp"
#include "core/error.hpp"
#include "engine/api.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace colby::engine {

	class Gpu;
	class PostChain;

	/// one thing the scene pass draws.
	struct SceneEntity {
		/// what it draws.
		core::abi::Renderable renderable;
		/// where it is drawn, local to its parent when it has one.
		core::abi::Transform transform;
		/// its generational handle, for strewing layouts and hierarchy lookup.
		core::abi::EntityId id = core::abi::EntityId::NONE;
		/// what it hangs off, or NONE for a root.
		core::abi::EntityId parent = core::abi::EntityId::NONE;
		/// its strewing record; a nonzero rule means the mesh itself is not drawn here.
		core::abi::Strewing strewing = core::abi::Strewing::NONE;
		/// whether the frame leaves it out.
		bool hidden = false;
		/// what it shines, when it shines anything.
		core::abi::Light light = core::abi::Light::NONE;
		/// where a bake put its light; synthetic harnesses fill this through the ported atlas logic.
		core::abi::Baking baking = core::abi::Baking::NONE;
		/// what it paints onto the surfaces inside its box.
		core::abi::Decal decal = core::abi::Decal::NONE;
		/// whether it carries an emitter record, even one whose kind is none.
		bool has_emitter = false;
		/// whether a non-static body drives it; harness-only input to the ported bake filter.
		bool moving = false;
		/// what it throws, when it throws particles.
		core::abi::Emitter emitter = core::abi::Emitter::NONE;
		/// whether decals landing on it are painted into its surface.
		bool takes_decals = true;
		/// whether its drawing record says it covers what is behind it.
		bool covers = false;
	};

	/// the small world the ported scene pass draws.
	///
	/// the registries are part of the description rather than globals so the
	/// same revisioning rules apply as in rust: entries move only when their
	/// registry revisions move, and a re-uploaded picture rebuilds every
	/// material group naming it.
	struct SceneDescription {
		core::abi::Meshes meshes;
		core::abi::Textures textures;
		core::abi::Materials materials;
		/// the world's flat baked-light picture, or NONE for a world nobody baked.
		core::abi::TextureId lightmap = core::abi::TextureId::NONE;
		/// the `r.lightmap` switch; off binds the texel of nothing and hands no places out.
		bool lightmap_enabled = true;
		/// the world's baked probe picture and grid, or none for a world nobody baked.
		core::abi::Probes probes{};
		/// the `r.probes` switch; off leaves the lightmap read and binds no probe picture.
		bool probes_enabled = true;
		/// pose storage a harness can fill in place; used only when `pose_tables` is set.
		core::abi::Poses pose_storage;
		core::abi::Skeletons skeleton_storage;
		bool pose_tables = false;
		/// the pose table skinned renderables name, or null for the storage above.
		const core::abi::Poses* poses = nullptr;
		/// the skeleton registry those poses resolve against.
		const core::abi::Skeletons* skeletons = nullptr;
		/// how far past the previous step this frame's poses sit.
		float pose_interpolation = 1.0F;
		std::vector<SceneEntity> entities;
		/// what the strewing entities laid, keyed exactly as the core table is.
		core::abi::Strewn strewn;
		/// every live particle, in the exact core pool order.
		core::abi::Sparks sparks;
		/// the frame's live debug lines, exactly as the core debug pool scans them.
		core::abi::debug::Debug debug;
		/// the `r.strew` switch: off lays nothing away, but draws no copies.
		bool strew_enabled = true;
		core::abi::Camera camera;
		core::Vec3 clear{0.0F};
		core::Vec3 light{0.0F, -1.0F, 0.0F};
		core::Vec3 ambient{0.0F};
		/// whether the four directional cascade maps are drawn and sampled.
		bool shadows = false;
		/// whether the prepass and the sky-visibility estimate run and are sampled.
		bool occlusion = false;
		/// how much of what the estimate finds hidden the picture takes away.
		float occlusion_strength = 1.0F;
		/// whether the prepass and the screen-space reflections run and are sampled.
		bool reflections = false;
		/// how much of what the reflections find the picture takes.
		float reflection_strength = 1.0F;
		/// how much of the light crossing a unit of air the air scatters.
		float haze = 0.0F;
		/// the `r.decals` budget as a float, before rust's clamp and truncation.
		float decal_budget = 32.0F;
		/// the `r.detail` pixel threshold; nought or less draws every mesh whole.
		float detail_threshold = 1.0F;
		/// the `r.cover` switch: gpu occlusion culling through the prepass depth.
		bool cover = true;
		/// the `r.cover_size` pixel size; nought, less or nan disables the small split.
		float cover_size = 32.0F;
	};

	/// the numeric buffers the prepass, occlusion and reflection passes wrote, decoded to f32.
	struct SceneNumericBuffers {
		std::vector<float> prepass_depth;
		std::vector<std::array<float, 4>> prepass_surfaces;
		std::vector<std::array<float, 4>> prepass_material;
		std::vector<std::array<float, 2>> occlusion;
		std::vector<std::array<float, 2>> occlusion_raw;
		std::vector<std::array<float, 4>> reflection;
		std::vector<std::array<float, 4>> reflection_raw;
		std::vector<std::array<float, 4>> haze;
		std::vector<std::array<float, 4>> haze_raw;
		std::vector<std::array<float, 4>> focus_across;
		std::vector<std::array<float, 4>> focus_down;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::uint32_t occlusion_width = 0;
		std::uint32_t occlusion_height = 0;
		std::uint32_t reflection_width = 0;
		std::uint32_t reflection_height = 0;
		std::uint32_t haze_width = 0;
		std::uint32_t haze_height = 0;
		std::uint32_t focus_width = 0;
		std::uint32_t focus_height = 0;
	};

	/// the exact bytes of the decal atlas, one tightly packed rgba8 level at a time.
	struct DecalAtlasReadback {
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::vector<std::vector<std::uint8_t>> levels;
	};

	/// one flattened batch of the last frame, with the index run it drew.
	struct SceneBatchReadback {
		std::uint32_t mesh = 0;
		std::uint32_t material = 0;
		std::uint32_t first = 0;
		std::uint32_t count = 0;
		std::uint32_t first_index = 0;
		std::uint32_t index_count = 0;
		std::uint8_t level = 0;
		core::abi::Blend blend = core::abi::Blend::Opaque;
		bool skinned = false;
		bool small = false;
		/// 0 sky, 1 lightmap, 2 probes; probes are structurally absent in this milestone.
		std::uint32_t ambient = 0;
	};

	/// the flattened batches of the last frame, split exactly as the passes draw them.
	struct SceneDrawReadback {
		std::vector<SceneBatchReadback> solid;
		std::vector<SceneBatchReadback> blended;
		std::vector<SceneBatchReadback> shadow;
	};

	/// one joined strewn run of the last frame, exactly as the draw lists hold it.
	struct StrewRunReadback {
		std::uint32_t slot = 0;
		std::uint32_t map = UINT32_MAX;
		std::uint32_t mesh = 0;
		std::uint32_t material = 0;
		std::uint32_t first = 0;
		std::uint32_t count = 0;
		std::uint8_t level = 0;
		bool masked = false;
		bool probed = false;
	};

	/// one per-slot strewing buffer state, for verification harnesses only.
	struct StrewBufferReadback {
		std::uint32_t slot = 0;
		std::uint32_t copies = 0;
		std::uint32_t room = 0;
		std::uint32_t revision = 0;
		std::uint32_t digest_low = 0;
		std::uint32_t digest_high = 0;
		/// nought drawn, one blended-refused, two boned-refused.
		std::uint32_t refused = 0;
	};

	/// the integer strewing state of the last frame.
	struct StrewReadback {
		std::uint32_t pieces = 0;
		std::uint32_t patches = 0;
		std::uint32_t drawn = 0;
		std::uint32_t cast = 0;
		std::vector<StrewRunReadback> runs;
		std::vector<StrewRunReadback> shadow_runs;
		std::vector<StrewBufferReadback> buffers;
	};

	/// one contiguous particle drawing, test-only.
	struct SparkRunReadback {
		/// which blending the drawing uses, in the core row numbering.
		std::uint32_t blend = 0;
		/// which texture slot the drawing samples.
		core::abi::TextureId texture;
		/// the first shader instance of the drawing.
		std::uint32_t first = 0;
		/// how many shader instances the drawing covers.
		std::uint32_t count = 0;
	};

	/// the exact particle upload and draw list of one frame, test-only.
	struct SparkReadback {
		/// how many drawings were issued.
		std::uint32_t run_count = 0;
		/// how many shader instances were uploaded.
		std::uint32_t instance_count = 0;
		/// how many shader instances the never-shrinking buffer holds.
		std::uint32_t capacity = 0;
		/// how many particle pipelines are built.
		std::uint32_t pipelines = 0;
		/// every issued drawing, in issue order.
		std::vector<SparkRunReadback> runs;
		/// every uploaded shader instance as eight exact little-endian words.
		std::vector<std::array<std::uint32_t, 8>> instance_words;
	};

	/// the exact debug-line upload of one frame, test-only.
	struct LinesReadback {
		/// how many vertices the two depth-tested runs draw before the always-run starts.
		std::uint32_t tested_vertices = 0;
		/// how many vertices were uploaded in total.
		std::uint32_t total_vertices = 0;
		/// how many vertices the never-shrinking buffer holds.
		std::uint32_t capacity = 0;
		/// every uploaded vertex as six exact little-endian words: position xyz, then color rgb.
		std::vector<std::array<std::uint32_t, 6>> vertex_words;
	};

	/// the integer and bit-level lightmap state of the last frame.
	struct LightmapReadback {
		bool reading = false;
		std::uint32_t source_slot = UINT32_MAX;
		std::uint32_t source_revision = 0;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::uint32_t handed = 0;
		std::uint32_t capacity = 0;
		std::uint32_t rebinds = 0;
		std::vector<std::array<std::uint32_t, 4>> place_words;
	};

	/// the integer and bit-level probes table state of the last frame.
	struct ProbesReadback {
		bool reading = false;
		std::uint32_t source_slot = UINT32_MAX;
		std::uint32_t source_revision = 0;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::uint32_t rebinds = 0;
		std::array<float, 4> grid{};
		std::array<std::uint32_t, 4> counts{};
	};

	/// the integer outputs of the gpu cover pass, read back after the synchronous frame.
	struct CoverReadback {
		bool ran = false;
		std::uint32_t instances = 0;
		std::uint32_t triangles = 0;
		std::vector<std::uint32_t> kept;
		std::vector<std::uint32_t> commands;
		std::vector<std::uint32_t> reaches;
		std::uint32_t small = 0;
		std::uint32_t batches = 0;
		std::uint32_t pyramid_levels = 0;
		std::uint64_t pyramid_fnv1a = 0;
	};

	/// a synchronous renderer of the scene's own pass.
	class COLBY_ENGINE_API SceneRenderer {
	public:
		/// creates the pipelines, the frame's descriptors and every stand-in.
		///
		/// @param gpu - the device to build against
		/// @param shader_path - the offline-compiled scene shader module
		/// @param shadow_shader_path - the offline-compiled shadow shader module
		/// @param width - the picture's width in texels
		/// @param height - the picture's height in texels
		[[nodiscard]] static core::Result<std::unique_ptr<SceneRenderer>>
		create(Gpu& gpu, const std::filesystem::path& shader_path, const std::filesystem::path& shadow_shader_path,
			   const std::filesystem::path& occlusion_shader_path, const std::filesystem::path& reflection_shader_path,
			   const std::filesystem::path& haze_shader_path, const std::filesystem::path& focus_shader_path,
			   const std::filesystem::path& cover_shader_path, std::uint32_t width, std::uint32_t height);

		SceneRenderer(const SceneRenderer&) = delete;
		SceneRenderer(SceneRenderer&&) = delete;
		SceneRenderer& operator=(const SceneRenderer&) = delete;
		SceneRenderer& operator=(SceneRenderer&&) = delete;
		~SceneRenderer();

		/// uploads what moved, culls and batches the entities and draws them.
		///
		/// the submission is made on the graphics queue and waited on before
		/// returning. the hdr target is left written and ready for @ref
		/// PostChain::resolve.
		///
		/// @param scene - the world to draw
		/// @param post - the hdr target owner
		[[nodiscard]] core::Result<> render(const SceneDescription& scene, PostChain& post);

		/// copies the pass-before and sky-visibility numbers out of their targets.
		///
		/// the targets have to exist, which means the last frame has to have asked
		/// for occlusion; the copy is synchronous like the frame itself.
		[[nodiscard]] core::Result<SceneNumericBuffers> numeric_buffers();

		/// copies the gpu decal atlas out, for exact data-side comparison.
		[[nodiscard]] core::Result<DecalAtlasReadback> decal_atlas_readback() const;

		/// copies the joint matrices gathered and uploaded for the last frame.
		[[nodiscard]] core::Result<std::vector<core::Mat4>> joints_readback() const;

		/// the flattened batch metadata of the last frame, for verification harnesses only.
		[[nodiscard]] SceneDrawReadback draw_readback() const;

		/// the integer outputs of the last frame's gpu cover pass, for verification harnesses only.
		[[nodiscard]] core::Result<CoverReadback> cover_readback() const;

		/// the integer strewing state of the last frame, for verification harnesses only.
		[[nodiscard]] StrewReadback strew_readback() const;

		/// the exact particle upload and draw list of the last frame, for verification harnesses only.
		[[nodiscard]] core::Result<SparkReadback> sparks_readback() const;

		/// the exact debug-line upload of the last frame, for verification harnesses only.
		[[nodiscard]] core::Result<LinesReadback> lines_readback() const;

		/// the exact lightmap table/upload state of the last frame, for verification harnesses only.
		[[nodiscard]] core::Result<LightmapReadback> lightmap_readback() const;

		/// the exact probes table/upload state of the last frame, for verification harnesses only.
		[[nodiscard]] ProbesReadback probes_readback() const;

		struct Impl;

	private:
		explicit SceneRenderer(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
