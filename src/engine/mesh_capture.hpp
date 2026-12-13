#pragma once

// one-shot offscreen rendering of the step-four mesh control scene.

#include "core/abi/camera.hpp"
#include "core/abi/mesh.hpp"
#include "core/error.hpp"
#include "engine/api.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace colby::engine {

	class Gpu;

	/// one entity in the fixed control scene.
	struct MeshCaptureEntity {
		core::abi::MeshData mesh;
		core::Mat4 model;
		core::Vec3 color;
	};

	/// everything the control shader needs to know about the world.
	struct MeshCaptureScene {
		core::abi::Camera camera;
		core::Vec3 clear;
		core::Vec3 light_direction;
		float ambient = 0.0F;
		std::vector<MeshCaptureEntity> entities;
	};

	/// an rgba8 image in row-major top-to-bottom order.
	struct CapturedImage {
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::vector<std::uint8_t> pixels;
	};

	/// builds the fixed floor/cube/pyramid scene.
	[[nodiscard]] COLBY_ENGINE_API core::Result<MeshCaptureScene>
	control_mesh_scene(const std::filesystem::path& pyramid);
	/// the control camera view-projection as column-major f32 bits.
	[[nodiscard]] COLBY_ENGINE_API std::vector<std::uint32_t> control_view_projection_bits();
	/// one control model matrix as column-major f32 bits.
	[[nodiscard]] COLBY_ENGINE_API std::vector<std::uint32_t> control_model_bits(std::size_t entity);

	/// a synchronous one-frame offscreen renderer.
	class COLBY_ENGINE_API MeshCapture {
	public:
		/// creates the lambert pipeline and fixed command infrastructure.
		[[nodiscard]] static core::Result<std::unique_ptr<MeshCapture>>
		create(Gpu& gpu, const std::filesystem::path& shader_path, std::uint32_t width, std::uint32_t height);

		MeshCapture(const MeshCapture&) = delete;
		MeshCapture(MeshCapture&&) = delete;
		MeshCapture& operator=(const MeshCapture&) = delete;
		MeshCapture& operator=(MeshCapture&&) = delete;
		~MeshCapture();

		/// renders one frame and reads back tight rgba8 pixels.
		[[nodiscard]] core::Result<CapturedImage> render(const MeshCaptureScene& scene);

		struct Impl;

	private:
		explicit MeshCapture(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
