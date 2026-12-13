#pragma once

// the window half of drawing: a surface, its swapchain and presenting.
//
// as in rust/engine/renderer.rs there is deliberately no abstract rhi here.
// everything is written straight against vulkan; scene-level render passes can
// grow beside this file without making the window own the device.

#include "core/error.hpp"
#include "core/math.hpp"
#include "engine/api.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vulkan/vulkan.h>

struct SDL_Window;

namespace colby::engine {

	class Gpu;

	/// a window surface and everything needed to put frames into it.
	///
	/// the renderer borrows `Gpu`; the caller must keep the gpu alive for the
	/// renderer's whole lifetime. destruction waits for submitted work once at
	/// shutdown and then destroys dependent objects before the surface.
	class COLBY_ENGINE_API Renderer {
	public:
		/// implementation detail; named only so renderer.cpp can split its large
		/// setup and frame bodies into internal free functions.
		struct Impl;

		/// creates the surface, swapchain, synchronization and triangle pipeline.
		///
		/// @param gpu - the process device to draw with
		/// @param window - the sdl window to present into
		/// @param triangle_shader - the slang-compiled triangle SPIR-V module
		/// @return a renderer ready for `render`, or a graphics error
		[[nodiscard]] static core::Result<std::unique_ptr<Renderer>>
		create(Gpu& gpu, SDL_Window* window, const std::filesystem::path& triangle_shader);

		Renderer(const Renderer&) = delete;
		Renderer(Renderer&&) = delete;
		Renderer& operator=(const Renderer&) = delete;
		Renderer& operator=(Renderer&&) = delete;

		~Renderer();

		/// records that the window changed size.
		///
		/// zero means minimized or otherwise not drawable. the actual swapchain
		/// work is deferred to the next frame so event ordering cannot make the
		/// window and surface sizes disagree inside that frame.
		void resize(std::uint32_t width, std::uint32_t height);

		/// acquires, draws the camera-proof scene and presents it.
		///
		/// a minimized or zero-sized window is a skipped frame, not an error.
		/// out-of-date and suboptimal swapchains are recreated outside the
		/// acquire-present critical section.
		[[nodiscard]] core::Result<> render(const core::Mat4& view_projection);

		/// the current swapchain size in physical pixels, or zero while minimized.
		[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> size() const;

		/// the format the swapchain and pipeline were created with.
		[[nodiscard]] VkFormat format() const;

	private:
		explicit Renderer(std::unique_ptr<Impl> impl);

		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
