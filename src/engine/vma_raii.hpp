#pragma once

// the move-only vma wrappers and small creation helpers every offscreen
// renderer here builds on. these began file-local to mesh_capture.cpp; the
// scene and post-chain renderers need the same things, so they live here now.

#include "core/error.hpp"
#include "engine/vulkan_error.hpp"
#include "engine/vulkan_handle.hpp"

#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <cstring>
#include <utility>

namespace colby::engine {

	/// a vma buffer that destroys itself, movable and nothing else.
	class VmaBuffer {
	public:
		VmaBuffer() = default;
		VmaBuffer(VmaAllocator a, VkBuffer b, VmaAllocation m): allocator_(a), buffer_(b), allocation_(m) { }
		VmaBuffer(const VmaBuffer&) = delete;
		VmaBuffer& operator=(const VmaBuffer&) = delete;
		VmaBuffer(VmaBuffer&& o) noexcept
			: allocator_(std::exchange(o.allocator_, nullptr)), buffer_(std::exchange(o.buffer_, VK_NULL_HANDLE)),
			  allocation_(std::exchange(o.allocation_, nullptr)) { }
		VmaBuffer& operator=(VmaBuffer&& o) noexcept {
			if (this != &o) {
				reset();
				allocator_ = std::exchange(o.allocator_, nullptr);
				buffer_ = std::exchange(o.buffer_, VK_NULL_HANDLE);
				allocation_ = std::exchange(o.allocation_, nullptr);
			}
			return *this;
		}
		~VmaBuffer() {
			reset();
		}
		[[nodiscard]] VkBuffer get() const {
			return buffer_;
		}
		[[nodiscard]] VmaAllocation allocation() const {
			return allocation_;
		}
		void reset() {
			if (buffer_ != VK_NULL_HANDLE) {
				vmaDestroyBuffer(allocator_, buffer_, allocation_);
				buffer_ = VK_NULL_HANDLE;
				allocation_ = nullptr;
			}
		}

	private:
		VmaAllocator allocator_ = nullptr;
		VkBuffer buffer_ = VK_NULL_HANDLE;
		VmaAllocation allocation_ = nullptr;
	};

	/// a vma image that destroys itself, movable and nothing else.
	class VmaImage {
	public:
		VmaImage() = default;
		VmaImage(VmaAllocator a, VkImage i, VmaAllocation m): allocator_(a), image_(i), allocation_(m) { }
		VmaImage(const VmaImage&) = delete;
		VmaImage& operator=(const VmaImage&) = delete;
		VmaImage(VmaImage&& o) noexcept
			: allocator_(std::exchange(o.allocator_, nullptr)), image_(std::exchange(o.image_, VK_NULL_HANDLE)),
			  allocation_(std::exchange(o.allocation_, nullptr)) { }
		VmaImage& operator=(VmaImage&& o) noexcept {
			if (this != &o) {
				reset();
				allocator_ = std::exchange(o.allocator_, nullptr);
				image_ = std::exchange(o.image_, VK_NULL_HANDLE);
				allocation_ = std::exchange(o.allocation_, nullptr);
			}
			return *this;
		}
		~VmaImage() {
			reset();
		}
		[[nodiscard]] VkImage get() const {
			return image_;
		}
		void reset() {
			if (image_ != VK_NULL_HANDLE) {
				vmaDestroyImage(allocator_, image_, allocation_);
				image_ = VK_NULL_HANDLE;
				allocation_ = nullptr;
			}
		}

	private:
		VmaAllocator allocator_ = nullptr;
		VkImage image_ = VK_NULL_HANDLE;
		VmaAllocation allocation_ = nullptr;
	};

	namespace vma_detail {

		/// a host-visible buffer with an optional initial contents copy.
		///
		/// @param allocator - the vma allocator to build against
		/// @param data - what to write first, or nothing for an empty buffer
		/// @param size - how many bytes the buffer holds
		/// @param usage - the vulkan usage flags
		/// @param action - what to call the failure when there is one
		[[nodiscard]] inline core::Result<VmaBuffer> buffer(VmaAllocator allocator, const void* data, std::size_t size,
															VkBufferUsageFlags usage, const char* action) {
			VkBufferCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
			info.size = size;
			info.usage = usage;
			VmaAllocationCreateInfo memory{};
			memory.usage = VMA_MEMORY_USAGE_AUTO;
			memory.flags =
				static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) |
				static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT);
			VkBuffer held = VK_NULL_HANDLE;
			VmaAllocation allocation = nullptr;
			if (const VkResult result = vmaCreateBuffer(allocator, &info, &memory, &held, &allocation, nullptr);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(action, result));
			}
			if (data != nullptr && size != 0) {
				void* mapped = nullptr;
				if (const VkResult result = vmaMapMemory(allocator, allocation, &mapped); result != VK_SUCCESS) {
					vmaDestroyBuffer(allocator, held, allocation);
					return std::unexpected(detail::vk_error("mapping a capture buffer", result));
				}
				std::memcpy(mapped, data, size);
				vmaUnmapMemory(allocator, allocation);
			}
			return VmaBuffer(allocator, held, allocation);
		}

		/// a two-dimensional device image of one mip level.
		///
		/// @param allocator - the vma allocator to build against
		/// @param width - the width in texels
		/// @param height - the height in texels
		/// @param format - the vulkan format
		/// @param usage - the vulkan usage flags
		/// @param action - what to call the failure when there is one
		/// @param levels - how many mip levels, one unless the upload says more
		/// @param layers - how many array layers, one unless a cube says six
		[[nodiscard]] inline core::Result<VmaImage> image(VmaAllocator allocator, std::uint32_t width,
														  std::uint32_t height, VkFormat format,
														  VkImageUsageFlags usage, const char* action,
														  std::uint32_t levels = 1, std::uint32_t layers = 1,
														  VkImageCreateFlags flags = 0) {
			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkImageCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
			info.imageType = VK_IMAGE_TYPE_2D;
			info.format = format;
			info.extent = {.width = width, .height = height, .depth = 1};
			info.mipLevels = levels;
			info.arrayLayers = layers;
			info.samples = VK_SAMPLE_COUNT_1_BIT;
			info.tiling = VK_IMAGE_TILING_OPTIMAL;
			info.usage = usage;
			info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			info.flags = flags;
			if (layers == 6) {
				info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
			}
			VmaAllocationCreateInfo memory{};
			memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
			VkImage held = VK_NULL_HANDLE;
			VmaAllocation allocation = nullptr;
			if (const VkResult result = vmaCreateImage(allocator, &info, &memory, &held, &allocation, nullptr);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error(action, result));
			}
			return VmaImage(allocator, held, allocation);
		}

		/// a view of one image, whole levels and layers.
		///
		/// @param device - the device to build against
		/// @param image - the image viewed
		/// @param format - the format the view reads it as
		/// @param aspect - which aspects the view covers
		/// @param type - the view's dimensionality, flat unless a cube says otherwise
		/// @param levels - how many mip levels the view covers
		/// @param layers - how many array layers the view covers
		[[nodiscard]] inline core::Result<detail::UniqueHandle<VkImageView>>
		view(VkDevice device, VkImage image, VkFormat format, VkImageAspectFlags aspect,
			 VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D, std::uint32_t levels = 1, std::uint32_t layers = 1) {
			VkImageViewCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
			info.image = image;
			info.viewType = type;
			info.format = format;
			info.subresourceRange = {
				.aspectMask = aspect,
				.baseMipLevel = 0,
				.levelCount = levels,
				.baseArrayLayer = 0,
				.layerCount = layers,
			};
			VkImageView held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateImageView(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating an image view", result));
			}
			return detail::UniqueHandle<VkImageView>(
				held, [device](VkImageView image_view) { vkDestroyImageView(device, image_view, nullptr); });
		}

	} // namespace vma_detail

} // namespace colby::engine
