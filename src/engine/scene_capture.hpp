#pragma once

// one-shot offscreen rendering of the step-7a pbr golden scene through the
// real scene and post passes.

#include "core/error.hpp"
#include "engine/api.hpp"
#include "engine/mesh_capture.hpp"
#include "engine/post.hpp"
#include "engine/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace colby::engine {

	class Gpu;

	/// builds the exact rust `golden_scene` world: eight entities on the floor,
	/// the checker and cutout textures, and the materials in registry order.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription golden_scene_description();

	/// the golden world plus one smooth-red occluder, exactly rust's `golden_shadow_scene`.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription shadow_scene_description();

	/// the golden world restaged around three local lamps, exactly rust's lamp golden.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription lamp_scene_description();

	/// the golden world with the prepass and sky-visibility estimate on.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription ssao_scene_description();

	/// a split smooth/rough floor reflecting a wall, with screen-space reflections on.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription ssr_scene_description();
	[[nodiscard]] COLBY_ENGINE_API SceneDescription decal_scene_description();

	/// the lamp golden with volumetric haze in its air.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription haze_scene_description();

	/// the base golden with the lens focused into the scene.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription focus_scene_description();

	/// two cubes on a two-bone elbow, the far half bent a quarter turn.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription skin_scene_description();

	/// crossing translucent panes over opaque and masked controls.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription alpha_scene_description();

	/// one explicitly leveled mesh at controlled distances and scales.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription detail_scene_description();

	/// a covering box, one hidden and one visible small box, and one alpha pane.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription cover_scene_description();

	/// noisy ground carrying two real strewings and one alpha-blended refusal.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription strew_scene_description();

	/// one empty particle control and one mixed visible, hidden and textured particle scene.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription sparks_scene_description(bool empty = false);

	/// one empty debug-line control and one scene with ordinary, hidden, on-top and glass-covered lines.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription lines_scene_description(bool empty = false);

	/// the lightmap scene: baked opaque and masked things beside moving, skipped and glass controls.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription lightmap_scene_description();

	/// the probes scene: covered and outside controls, lightmap precedence, masked, alpha and unlit controls.
	[[nodiscard]] COLBY_ENGINE_API SceneDescription probes_scene_description();

	/// a synchronous one-frame renderer of the whole hdr pipeline.
	class COLBY_ENGINE_API SceneCapture {
	public:
		/// creates the scene renderer, post chain and final srgb target.
		///
		/// @param gpu - the device to build against
		/// @param scene_shader - the offline-compiled scene shader module
		/// @param shadow_shader - the offline-compiled shadow shader module
		/// @param occlusion_shader - the offline-compiled occlusion shader module
		/// @param reflection_shader - the offline-compiled reflection shader module
		/// @param haze_shader - the offline-compiled haze averaging shader module
		/// @param focus_shader - the offline-compiled depth-of-field shader module
		/// @param post_shader - the offline-compiled post shader module
		/// @param width - the picture's width in texels
		/// @param height - the picture's height in texels
		[[nodiscard]] static core::Result<std::unique_ptr<SceneCapture>>
		create(Gpu& gpu, const std::filesystem::path& scene_shader, const std::filesystem::path& shadow_shader,
			   const std::filesystem::path& occlusion_shader, const std::filesystem::path& reflection_shader,
			   const std::filesystem::path& haze_shader, const std::filesystem::path& focus_shader,
			   const std::filesystem::path& post_shader, std::uint32_t width, std::uint32_t height);

		SceneCapture(const SceneCapture&) = delete;
		SceneCapture(SceneCapture&&) = delete;
		SceneCapture& operator=(const SceneCapture&) = delete;
		SceneCapture& operator=(SceneCapture&&) = delete;
		~SceneCapture();

		/// renders one cold frame and reads back tight rgba8 pixels.
		///
		/// @param scene - the world to draw
		/// @param settings - the post-processing numbers to use
		/// @param seconds - how long the frame was; a cold eye ignores it
		[[nodiscard]] core::Result<CapturedImage>
		render(const SceneDescription& scene, const PostSettings& settings = {}, float seconds = 1.0F / 60.0F);

		/// copies the numeric buffers of the last frame's prepass and occlusion passes.
		[[nodiscard]] core::Result<SceneNumericBuffers> numeric_buffers();

		/// the exact gpu decal atlas bytes from the last frame.
		[[nodiscard]] core::Result<DecalAtlasReadback> decal_atlas_readback() const;

		/// the joint matrices uploaded for the last frame.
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
		explicit SceneCapture(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
