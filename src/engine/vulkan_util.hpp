#pragma once

// small vulkan recording helpers shared by the offline scene and post-chain
// renderers. everything here is setup-or-capture scale, not a frame-hot api.

#include "core/error.hpp"
#include "engine/vulkan_error.hpp"
#include "engine/vulkan_handle.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <vector>

namespace colby::engine::vkutil {

	/// destroys one device handle type with its matching vulkan call.
	template <class T, void (*Destroy)(VkDevice, T, const VkAllocationCallbacks*)>
	[[nodiscard]] detail::UniqueHandle<T> device_handle(VkDevice device, T handle) {
		return detail::UniqueHandle<T>(handle, [device](T held) { Destroy(device, held, nullptr); });
	}

	/// one image-layout transition.
	inline void image_barrier(VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect, VkImageLayout before,
							  VkImageLayout after, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
							  VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access, std::uint32_t levels = 1,
							  std::uint32_t layers = 1) {
		VkImageMemoryBarrier2 barrier{};
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		barrier.srcStageMask = src_stage;
		barrier.srcAccessMask = src_access;
		barrier.dstStageMask = dst_stage;
		barrier.dstAccessMask = dst_access;
		barrier.oldLayout = before;
		barrier.newLayout = after;
		barrier.image = image;
		barrier.subresourceRange = {
			.aspectMask = aspect,
			.baseMipLevel = 0,
			.levelCount = levels,
			.baseArrayLayer = 0,
			.layerCount = layers,
		};
		VkDependencyInfo dependency{};
		dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dependency.imageMemoryBarrierCount = 1;
		dependency.pImageMemoryBarriers = &barrier;
		vkCmdPipelineBarrier2(command, &dependency);
	}

	/// the three vertex/input streams of one static batch, in the scene's exact layout.
	struct StaticMeshVertexInput {
		std::array<VkVertexInputBindingDescription, 3> bindings{};
		std::array<VkVertexInputAttributeDescription, 14> attributes{};
	};

	/// the shared static-batch vertex layout: mesh, placements and paint.
	///
	/// the scene pass, the shadow passes and the pass before the scene all have
	/// to agree on these numbers because a location belongs to the pipeline rather
	/// than to one shader. skinned pipelines add their fourth stream separately.
	[[nodiscard]] inline const StaticMeshVertexInput& static_mesh_vertex_input() {
		static const StaticMeshVertexInput input{
			.bindings =
				std::array{
					VkVertexInputBindingDescription{
						.binding = 0,
						.stride = 48,
						.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
					},
					VkVertexInputBindingDescription{
						.binding = 1,
						.stride = 128,
						.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE,
					},
					VkVertexInputBindingDescription{
						.binding = 2,
						.stride = 16,
						.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
					},
				},
			.attributes =
				std::array{
					VkVertexInputAttributeDescription{
						.location = 0,
						.binding = 0,
						.format = VK_FORMAT_R32G32B32_SFLOAT,
						.offset = 0,
					},
					VkVertexInputAttributeDescription{
						.location = 1,
						.binding = 0,
						.format = VK_FORMAT_R32G32B32_SFLOAT,
						.offset = 12,
					},
					VkVertexInputAttributeDescription{
						.location = 2,
						.binding = 0,
						.format = VK_FORMAT_R32G32_SFLOAT,
						.offset = 24,
					},
					VkVertexInputAttributeDescription{
						.location = 3,
						.binding = 0,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 32,
					},
					VkVertexInputAttributeDescription{
						.location = 4,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 0,
					},
					VkVertexInputAttributeDescription{
						.location = 5,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 16,
					},
					VkVertexInputAttributeDescription{
						.location = 6,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 32,
					},
					VkVertexInputAttributeDescription{
						.location = 7,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 48,
					},
					VkVertexInputAttributeDescription{
						.location = 8,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 64,
					},
					VkVertexInputAttributeDescription{
						.location = 9,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 80,
					},
					VkVertexInputAttributeDescription{
						.location = 10,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_SFLOAT,
						.offset = 96,
					},
					VkVertexInputAttributeDescription{
						.location = 11,
						.binding = 1,
						.format = VK_FORMAT_R32G32B32A32_UINT,
						.offset = 112,
					},
					VkVertexInputAttributeDescription{
						.location = 14,
						.binding = 2,
						.format = VK_FORMAT_R16G16B16A16_UNORM,
						.offset = 0,
					},
					VkVertexInputAttributeDescription{
						.location = 15,
						.binding = 2,
						.format = VK_FORMAT_R32G32_SFLOAT,
						.offset = 8,
					},
				},
		};
		return input;
	}

	/// the four vertex/input streams of one skinned batch.
	struct SkinnedMeshVertexInput {
		std::array<VkVertexInputBindingDescription, 4> bindings{};
		std::array<VkVertexInputAttributeDescription, 16> attributes{};
	};

	/// the shared skinned-batch vertex layout: the static streams plus bones and weights.
	///
	/// bones arrive as four u16 and weights as four unorm8 fractions of 255,
	/// exactly the 12-byte `SkinVertex` abi.
	[[nodiscard]] inline const SkinnedMeshVertexInput& skinned_mesh_vertex_input() {
		static const StaticMeshVertexInput& still = static_mesh_vertex_input();
		static const SkinnedMeshVertexInput input = [] {
			SkinnedMeshVertexInput out{};
			std::copy(still.bindings.begin(), still.bindings.end(), out.bindings.begin());
			out.bindings[3] = VkVertexInputBindingDescription{
				.binding = 3,
				.stride = 12,
				.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
			};
			std::copy(still.attributes.begin(), still.attributes.end(), out.attributes.begin());
			out.attributes[14] = VkVertexInputAttributeDescription{
				.location = 12,
				.binding = 3,
				.format = VK_FORMAT_R16G16B16A16_UINT,
				.offset = 0,
			};
			out.attributes[15] = VkVertexInputAttributeDescription{
				.location = 13,
				.binding = 3,
				.format = VK_FORMAT_R8G8B8A8_UNORM,
				.offset = 8,
			};
			return out;
		}();
		return input;
	}

	/// the description of one descriptor binding.
	[[nodiscard]] constexpr VkDescriptorSetLayoutBinding binding(std::uint32_t number, VkDescriptorType type,
																 VkShaderStageFlags stages) {
		return {
			.binding = number,
			.descriptorType = type,
			.descriptorCount = 1,
			.stageFlags = stages,
			.pImmutableSamplers = nullptr,
		};
	}

	/// creates a descriptor set layout or reports the vulkan failure.
	[[nodiscard]] inline core::Result<detail::UniqueHandle<VkDescriptorSetLayout>>
	descriptor_layout(VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings, const char* action) {
		VkDescriptorSetLayoutCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
		info.bindingCount = static_cast<std::uint32_t>(bindings.size());
		info.pBindings = bindings.data();
		VkDescriptorSetLayout held = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateDescriptorSetLayout(device, &info, nullptr, &held); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error(action, result));
		}
		return device_handle<VkDescriptorSetLayout, vkDestroyDescriptorSetLayout>(device, held);
	}

	/// writes the image or sampler entry of one descriptor set.
	inline void write_image_descriptor(VkDevice device, VkDescriptorSet set, std::uint32_t number,
									   VkDescriptorType type, VkImageView view, VkSampler sampler,
									   VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		VkDescriptorImageInfo image{};
		image.imageLayout = layout;
		image.imageView = view;
		image.sampler = sampler;
		VkWriteDescriptorSet write{};
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = set;
		write.dstBinding = number;
		write.descriptorCount = 1;
		write.descriptorType = type;
		write.pImageInfo = &image;
		vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
	}

	/// writes one buffer entry of one descriptor set.
	inline void write_buffer_descriptor(VkDevice device, VkDescriptorSet set, std::uint32_t number,
										VkDescriptorType type, VkBuffer buffer, VkDeviceSize size) {
		VkDescriptorBufferInfo bytes{};
		bytes.buffer = buffer;
		bytes.offset = 0;
		bytes.range = size;
		VkWriteDescriptorSet write{};
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = set;
		write.dstBinding = number;
		write.descriptorCount = 1;
		write.descriptorType = type;
		write.pBufferInfo = &bytes;
		vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
	}

	/// allocates descriptor sets of the given layouts.
	[[nodiscard]] inline core::Result<std::vector<VkDescriptorSet>>
	descriptor_sets(VkDevice device, VkDescriptorPool pool, const std::vector<VkDescriptorSetLayout>& layouts,
					const char* action) {
		std::vector<VkDescriptorSet> sets(layouts.size(), VK_NULL_HANDLE);
		if (layouts.empty()) {
			return sets;
		}
		VkDescriptorSetAllocateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		info.descriptorPool = pool;
		info.descriptorSetCount = static_cast<std::uint32_t>(layouts.size());
		info.pSetLayouts = layouts.data();
		if (const VkResult result = vkAllocateDescriptorSets(device, &info, sets.data()); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error(action, result));
		}
		return sets;
	}

	/// sets the negative-height viewport and exact scissor of one target.
	inline void full_viewport(VkCommandBuffer command, std::uint32_t width, std::uint32_t height) {
		const VkViewport viewport{
			.x = 0.0F,
			.y = static_cast<float>(height),
			.width = static_cast<float>(width),
			.height = -static_cast<float>(height),
			.minDepth = 0.0F,
			.maxDepth = 1.0F,
		};
		const VkRect2D scissor{.offset = {.x = 0, .y = 0}, .extent = {.width = width, .height = height}};
		vkCmdSetViewport(command, 0, 1, &viewport);
		vkCmdSetScissor(command, 0, 1, &scissor);
	}

	/// records one full-screen color pass around its caller's pipeline binds.
	inline void full_pass(VkCommandBuffer command, VkImageView target, std::uint32_t width, std::uint32_t height) {
		VkRenderingAttachmentInfo color{};
		color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		color.imageView = target;
		color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		VkRenderingInfo rendering{};
		rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		rendering.renderArea = {.offset = {.x = 0, .y = 0}, .extent = {.width = width, .height = height}};
		rendering.layerCount = 1;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachments = &color;
		vkCmdBeginRendering(command, &rendering);
		full_viewport(command, width, height);
		vkCmdDraw(command, 3, 1, 0, 0);
		vkCmdEndRendering(command);
	}

	/// submits one command buffer and waits for it.
	[[nodiscard]] inline core::Result<> submit_and_wait(VkQueue queue, VkCommandBuffer command, const char* action) {
		VkSubmitInfo submit{};
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &command;
		if (const VkResult result = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error(action, result));
		}
		if (const VkResult result = vkQueueWaitIdle(queue); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("waiting for a capture submission", result));
		}
		return {};
	}

} // namespace colby::engine::vkutil
