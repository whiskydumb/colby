#pragma once

// the process-wide half of drawing: one instance, one chosen adapter, one
// logical device and its queues.
//
// the split mirrors rust/engine/gpu.rs rather than wgpu's api surface. a
// second device cannot share memory with the first without a cpu round trip,
// so windows, captures and future editor viewports all borrow this object
// instead of opening devices of their own.

#include "core/error.hpp"
#include "engine/api.hpp"

#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>

struct SDL_Window;
struct VmaAllocator_T;

namespace colby::engine {

	/// the instance, the adapter it chose, the device and its queues.
	///
	/// constructed once by the host and borrowed by every renderer. destruction
	/// tears down vma, the device, the validation messenger and the instance in
	/// reverse creation order.
	class COLBY_ENGINE_API Gpu {
	public:
		/// brings up vulkan, chooses a physical device and creates the logical device.
		///
		/// validation layers and the debug messenger are mandatory in debug
		/// builds and absent in release builds. `present_to` is used for a
		/// temporary surface while adapters are ranked, mirroring the rust
		/// implementation's present-compatibility check.
		///
		/// @param present_to - a vulkan-capable sdl window, or null for a device
		/// that does not have to present
		/// @return the process device, or a graphics error explaining what failed
		[[nodiscard]] static core::Result<std::unique_ptr<Gpu>> open(SDL_Window* present_to);

		Gpu(const Gpu&) = delete;
		Gpu(Gpu&&) = delete;
		Gpu& operator=(const Gpu&) = delete;
		Gpu& operator=(Gpu&&) = delete;

		~Gpu();

		/// the vulkan instance surfaces are created on.
		[[nodiscard]] VkInstance instance() const;

		/// the physical device the logical device was made on.
		[[nodiscard]] VkPhysicalDevice physical_device() const;

		/// the logical device everything below the window borrows.
		[[nodiscard]] VkDevice device() const;

		/// the queue graphics work is submitted to.
		[[nodiscard]] VkQueue graphics_queue() const;

		/// the queue presents are submitted to.
		[[nodiscard]] VkQueue present_queue() const;

		/// the queue family graphics work is submitted to.
		[[nodiscard]] std::uint32_t graphics_family() const;

		/// the queue family presents are submitted to.
		[[nodiscard]] std::uint32_t present_family() const;

		/// the vma allocator owned by this device.
		[[nodiscard]] VmaAllocator_T* allocator() const;

		/// whether this build installed validation layers and a debug messenger.
		[[nodiscard]] static bool validation_active();

		/// how many validation warnings or errors this process has reported.
		///
		/// the callback belongs to vulkan rather than to one c++ object, so the
		/// count is process-wide. `open` resets it before creating the instance.
		[[nodiscard]] static std::uint64_t validation_problems();

	private:
		struct Impl;

		explicit Gpu(std::unique_ptr<Impl> impl);

		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
