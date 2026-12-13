#pragma once

// the mesh/pbr scene pass: registry upload, frustum culling, batching and the
// draw into the post chain's hdr target.

#include "core/abi/camera.hpp"
#include "core/abi/entity.hpp"
#include "core/abi/material.hpp"
#include "core/abi/mesh.hpp"
#include "core/abi/texture.hpp"
#include "core/error.hpp"
#include "engine/api.hpp"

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
		/// where it is drawn.
		core::abi::Transform transform;
		/// whether the frame leaves it out.
		bool hidden = false;
		/// what it shines, when it shines anything.
		core::abi::Light light = core::abi::Light::NONE;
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
		std::vector<SceneEntity> entities;
		core::abi::Camera camera;
		core::Vec3 clear{0.0F};
		core::Vec3 light{0.0F, -1.0F, 0.0F};
		core::Vec3 ambient{0.0F};
		/// whether the four directional cascade maps are drawn and sampled.
		bool shadows = false;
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
			   std::uint32_t width, std::uint32_t height);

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

		struct Impl;

	private:
		explicit SceneRenderer(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
