#include "engine/renderer.hpp"

#include "core/log.hpp"
#include "engine/gpu.hpp"
#include "engine/shader.hpp"
#include "engine/vulkan_error.hpp"
#include "engine/vulkan_handle.hpp"

#include <SDL3/SDL_vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>
#include <vk_mem_alloc.h>

namespace colby::engine {

	namespace {

		constexpr std::uint32_t FRAMES_IN_FLIGHT = 2;
		constexpr std::uint64_t FOREVER = UINT64_MAX;

		struct Vertex {
			std::array<float, 3> position;
			std::array<float, 3> color;
		};

		static_assert(sizeof(Vertex) == 24, "the triangle vertex layout is part of the pipeline contract");

		struct Frame {
			detail::UniqueHandle<VkSemaphore> image_available;
			detail::UniqueHandle<VkFence> in_flight;
			VkCommandBuffer command_buffer = VK_NULL_HANDLE;
		};

		/// owns a buffer and its vma allocation as one object.
		class VmaBuffer {
		public:
			VmaBuffer() = default;

			VmaBuffer(VmaAllocator allocator, VkBuffer buffer, VmaAllocation allocation)
				: allocator_(allocator), buffer_(buffer), allocation_(allocation) { }

			VmaBuffer(const VmaBuffer&) = delete;
			VmaBuffer& operator=(const VmaBuffer&) = delete;

			VmaBuffer(VmaBuffer&& other) noexcept
				: allocator_(std::exchange(other.allocator_, nullptr)),
				  buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
				  allocation_(std::exchange(other.allocation_, nullptr)) { }

			VmaBuffer& operator=(VmaBuffer&& other) noexcept {
				if (this != &other) {
					reset();
					allocator_ = std::exchange(other.allocator_, nullptr);
					buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
					allocation_ = std::exchange(other.allocation_, nullptr);
				}

				return *this;
			}

			~VmaBuffer() {
				reset();
			}

			[[nodiscard]] VkBuffer get() const {
				return buffer_;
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

		[[nodiscard]] core::Error sdl_error(std::string_view action) {
			return core::Error::graphics(std::format("{}: {}", action, SDL_GetError()));
		}

		[[nodiscard]] bool srgb_format(VkFormat format) {
			return format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_R8G8B8A8_SRGB;
		}

		[[nodiscard]] core::Result<VkSurfaceFormatKHR> choose_surface_format(VkPhysicalDevice device,
																			 VkSurfaceKHR surface) {
			std::uint32_t count = 0;
			if (const VkResult result = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, nullptr);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("counting surface formats", result));
			}
			if (count == 0) {
				return std::unexpected(core::Error::graphics("the surface reports no formats"));
			}

			std::vector<VkSurfaceFormatKHR> formats(count);
			if (const VkResult result = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, formats.data());
				result != VK_SUCCESS && result != VK_INCOMPLETE) {
				return std::unexpected(detail::vk_error("reading surface formats", result));
			}
			formats.resize(count);

			if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED) {
				return VkSurfaceFormatKHR{
					.format = VK_FORMAT_B8G8R8A8_SRGB,
					.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
				};
			}

			for (const VkSurfaceFormatKHR& format : formats) {
				if (srgb_format(format.format) && format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
					return format;
				}
			}

			if (formats.empty()) {
				return std::unexpected(core::Error::graphics("the surface reports no formats"));
			}

			return formats.front();
		}

		[[nodiscard]] core::Result<> require_fifo(VkPhysicalDevice device, VkSurfaceKHR surface) {
			std::uint32_t count = 0;
			if (const VkResult result = vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, nullptr);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("counting surface present modes", result));
			}

			std::vector<VkPresentModeKHR> modes(count);
			if (const VkResult result =
					vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, modes.data());
				result != VK_SUCCESS && result != VK_INCOMPLETE) {
				return std::unexpected(detail::vk_error("reading surface present modes", result));
			}

			for (const VkPresentModeKHR mode : modes) {
				if (mode == VK_PRESENT_MODE_FIFO_KHR) {
					return {};
				}
			}

			return std::unexpected(core::Error::graphics("the surface does not offer fifo presentation"));
		}

		[[nodiscard]] VkCompositeAlphaFlagBitsKHR choose_composite_alpha(VkCompositeAlphaFlagsKHR supported) {
			constexpr std::array preference{
				VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
				VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
				VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
				VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
			};

			for (const VkCompositeAlphaFlagBitsKHR alpha : preference) {
				if ((supported & static_cast<VkCompositeAlphaFlagsKHR>(alpha)) != 0) {
					return alpha;
				}
			}

			return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
		}

		[[nodiscard]] std::pair<std::uint32_t, std::uint32_t>
		window_pixels(SDL_Window* window, std::uint32_t fallback_width, std::uint32_t fallback_height) {
			int width = 0;
			int height = 0;
			if (!SDL_GetWindowSizeInPixels(window, &width, &height)) {
				return {fallback_width, fallback_height};
			}

			return {static_cast<std::uint32_t>(std::max(width, 0)), static_cast<std::uint32_t>(std::max(height, 0))};
		}

		[[nodiscard]] VkExtent2D choose_extent(const VkSurfaceCapabilitiesKHR& capabilities, std::uint32_t width,
											   std::uint32_t height) {
			if (capabilities.currentExtent.width != std::numeric_limits<std::uint32_t>::max()) {
				return capabilities.currentExtent;
			}

			VkExtent2D extent{.width = width, .height = height};
			extent.width =
				std::clamp(extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
			extent.height =
				std::clamp(extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
			return extent;
		}

		constexpr std::uint32_t CAMERA_PROOF_VERTEX_COUNT = 420;

		void push_triangle(std::vector<Vertex>& vertices, const Vertex& a, const Vertex& b, const Vertex& c) {
			vertices.push_back(a);
			vertices.push_back(b);
			vertices.push_back(c);
		}

		void push_quad(std::vector<Vertex>& vertices, const std::array<float, 3>& a, const std::array<float, 3>& b,
					   const std::array<float, 3>& c, const std::array<float, 3>& d,
					   const std::array<float, 3>& color) {
			push_triangle(vertices, {.position = a, .color = color}, {.position = b, .color = color},
						  {.position = c, .color = color});
			push_triangle(vertices, {.position = a, .color = color}, {.position = c, .color = color},
						  {.position = d, .color = color});
		}

		[[nodiscard]] std::vector<Vertex> camera_proof_vertices() {
			std::vector<Vertex> vertices;
			vertices.reserve(CAMERA_PROOF_VERTEX_COUNT);

			// a checkerboard floor: coplanar tiles never need depth testing to
			// read as ground, and perspective across them makes camera motion visible.
			for (int x = 0; x < 8; ++x) {
				for (int z = 0; z < 8; ++z) {
					const float x0 = static_cast<float>(x) - 4.0F;
					const float z0 = static_cast<float>(z) - 4.0F;
					const float x1 = x0 + 1.0F;
					const float z1 = z0 + 1.0F;
					const bool even = (x + z) % 2 == 0;
					const std::array<float, 3> color =
						even ? std::array<float, 3>{0.18F, 0.19F, 0.22F} : std::array<float, 3>{0.34F, 0.36F, 0.40F};
					push_quad(vertices, {x0, -0.51F, z0}, {x1, -0.51F, z0}, {x1, -0.51F, z1}, {x0, -0.51F, z1}, color);
				}
			}

			// one cube standing on the floor, each face a different color.
			constexpr float L = -0.5F;
			constexpr float H = 0.5F;
			push_quad(vertices, {L, L, H}, {H, L, H}, {H, H, H}, {L, H, H}, {0.85F, 0.18F, 0.12F});
			push_quad(vertices, {H, L, L}, {L, L, L}, {L, H, L}, {H, H, L}, {0.12F, 0.45F, 0.85F});
			push_quad(vertices, {H, L, H}, {H, L, L}, {H, H, L}, {H, H, H}, {0.15F, 0.72F, 0.25F});
			push_quad(vertices, {L, L, L}, {L, L, H}, {L, H, H}, {L, H, L}, {0.85F, 0.65F, 0.10F});
			push_quad(vertices, {L, H, H}, {H, H, H}, {H, H, L}, {L, H, L}, {0.65F, 0.20F, 0.85F});
			push_quad(vertices, {L, L, L}, {H, L, L}, {H, L, H}, {L, L, H}, {0.15F, 0.75F, 0.75F});

			return vertices;
		}

		[[nodiscard]] core::Result<VmaBuffer> create_vertex_buffer(VmaAllocator allocator) {
			const std::vector<Vertex> vertices = camera_proof_vertices();
			if (vertices.size() != CAMERA_PROOF_VERTEX_COUNT) {
				return std::unexpected(core::Error::graphics("the camera-proof vertex count changed"));
			}
			const auto bytes = static_cast<VkDeviceSize>(vertices.size() * sizeof(Vertex));

			VkBufferCreateInfo buffer_info{};
			buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
			buffer_info.size = bytes;
			buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
			buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

			VmaAllocationCreateInfo allocation_create{};
			allocation_create.flags =
				static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) |
				static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT);
			allocation_create.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

			VkBuffer buffer = VK_NULL_HANDLE;
			VmaAllocation allocation = nullptr;
			VmaAllocationInfo allocation_info{};
			if (const VkResult result = vmaCreateBuffer(allocator, &buffer_info, &allocation_create, &buffer,
														&allocation, &allocation_info);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the camera-proof vertex buffer", result));
			}

			VmaBuffer owned(allocator, buffer, allocation);
			if (allocation_info.pMappedData == nullptr) {
				return std::unexpected(core::Error::graphics("vma did not return mapped vertex buffer memory"));
			}

			std::memcpy(allocation_info.pMappedData, vertices.data(), bytes);
			if (const VkResult result = vmaFlushAllocation(allocator, allocation, 0, bytes); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("flushing the camera-proof vertex buffer", result));
			}

			return owned;
		}

		[[nodiscard]] core::Result<> create_pipeline(VkDevice device, const std::filesystem::path& shader_path,
													 VkFormat color_format,
													 detail::UniqueHandle<VkPipelineLayout>& pipeline_layout,
													 detail::UniqueHandle<VkPipeline>& pipeline) {
			auto module_result = shader::create_shader_module(device, shader_path);
			if (!module_result) {
				return std::unexpected(module_result.error());
			}

			detail::UniqueHandle<VkShaderModule> const shader_module(
				*module_result, [device](VkShaderModule module) { vkDestroyShaderModule(device, module, nullptr); });

			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineShaderStageCreateInfo vertex_stage{};
			vertex_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			vertex_stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
			vertex_stage.module = shader_module.get();
			vertex_stage.pName = "vertex_main";

			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineShaderStageCreateInfo fragment_stage{};
			fragment_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			fragment_stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			fragment_stage.module = shader_module.get();
			fragment_stage.pName = "fragment_main";

			const std::array stages{vertex_stage, fragment_stage};

			const VkVertexInputBindingDescription binding{
				.binding = 0,
				.stride = sizeof(Vertex),
				.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
			};
			const std::array attributes{
				VkVertexInputAttributeDescription{
					.location = 0,
					.binding = 0,
					.format = VK_FORMAT_R32G32B32_SFLOAT,
					.offset = static_cast<std::uint32_t>(offsetof(Vertex, position)),
				},
				VkVertexInputAttributeDescription{
					.location = 1,
					.binding = 0,
					.format = VK_FORMAT_R32G32B32_SFLOAT,
					.offset = static_cast<std::uint32_t>(offsetof(Vertex, color)),
				},
			};

			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertex_input.vertexBindingDescriptionCount = 1;
			vertex_input.pVertexBindingDescriptions = &binding;
			vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
			vertex_input.pVertexAttributeDescriptions = attributes.data();

			VkPipelineInputAssemblyStateCreateInfo input_assembly{};
			input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
			input_assembly.primitiveRestartEnable = VK_FALSE;

			VkPipelineViewportStateCreateInfo viewport{};
			viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			viewport.viewportCount = 1;
			viewport.scissorCount = 1;

			VkPipelineRasterizationStateCreateInfo rasterization{};
			rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			rasterization.depthClampEnable = VK_FALSE;
			rasterization.rasterizerDiscardEnable = VK_FALSE;
			rasterization.polygonMode = VK_POLYGON_MODE_FILL;
			rasterization.cullMode = VK_CULL_MODE_NONE;
			rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			rasterization.depthBiasEnable = VK_FALSE;
			rasterization.lineWidth = 1.0F;

			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			multisample.sampleShadingEnable = VK_FALSE;

			VkPipelineColorBlendAttachmentState blend_attachment{};
			blend_attachment.blendEnable = VK_FALSE;
			blend_attachment.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);

			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blending.logicOpEnable = VK_FALSE;
			blending.attachmentCount = 1;
			blending.pAttachments = &blend_attachment;

			const std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic{};
			dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
			dynamic.pDynamicStates = dynamic_states.data();

			VkPushConstantRange camera_range{};
			camera_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
			camera_range.offset = 0;
			camera_range.size = sizeof(core::Mat4);

			VkPipelineLayoutCreateInfo layout_info{};
			layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
			layout_info.pushConstantRangeCount = 1;
			layout_info.pPushConstantRanges = &camera_range;

			VkPipelineLayout raw_layout = VK_NULL_HANDLE;
			if (const VkResult result = vkCreatePipelineLayout(device, &layout_info, nullptr, &raw_layout);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the triangle pipeline layout", result));
			}

			pipeline_layout = detail::UniqueHandle<VkPipelineLayout>(
				raw_layout, [device](VkPipelineLayout layout) { vkDestroyPipelineLayout(device, layout, nullptr); });

			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachmentFormats = &color_format;

			VkGraphicsPipelineCreateInfo pipeline_info{};
			pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			pipeline_info.pNext = &rendering;
			pipeline_info.stageCount = static_cast<std::uint32_t>(stages.size());
			pipeline_info.pStages = stages.data();
			pipeline_info.pVertexInputState = &vertex_input;
			pipeline_info.pInputAssemblyState = &input_assembly;
			pipeline_info.pViewportState = &viewport;
			pipeline_info.pRasterizationState = &rasterization;
			pipeline_info.pMultisampleState = &multisample;
			pipeline_info.pColorBlendState = &blending;
			pipeline_info.pDynamicState = &dynamic;
			pipeline_info.layout = pipeline_layout.get();

			VkPipeline raw_pipeline = VK_NULL_HANDLE;
			if (const VkResult result =
					vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &raw_pipeline);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the triangle graphics pipeline", result));
			}

			pipeline = detail::UniqueHandle<VkPipeline>(
				raw_pipeline, [device](VkPipeline handle) { vkDestroyPipeline(device, handle, nullptr); });
			return {};
		}

		[[nodiscard]] VkImageMemoryBarrier2 image_barrier(VkImage image, VkImageLayout before, VkImageLayout after,
														  VkAccessFlags2 source_access,
														  VkAccessFlags2 destination_access,
														  VkPipelineStageFlags2 source_stage,
														  VkPipelineStageFlags2 destination_stage) {
			VkImageMemoryBarrier2 barrier{};
			barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			barrier.srcStageMask = source_stage;
			barrier.srcAccessMask = source_access;
			barrier.dstStageMask = destination_stage;
			barrier.dstAccessMask = destination_access;
			barrier.oldLayout = before;
			barrier.newLayout = after;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.image = image;
			barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			barrier.subresourceRange.baseMipLevel = 0;
			barrier.subresourceRange.levelCount = 1;
			barrier.subresourceRange.baseArrayLayer = 0;
			barrier.subresourceRange.layerCount = 1;
			return barrier;
		}

	} // namespace

	struct Renderer::Impl {
		Gpu* gpu = nullptr;
		SDL_Window* window = nullptr;
		VkSurfaceFormatKHR surface_format{};
		VkExtent2D extent{};
		std::uint32_t requested_width = 0;
		std::uint32_t requested_height = 0;
		bool minimized = false;
		bool resize_pending = false;
		bool swapchain_outdated = false;
		std::uint32_t frame_index = 0;

		// declaration order is chosen so destruction runs pipeline first and
		// surface last. image views always die before the swapchain they view.
		detail::UniqueHandle<VkSurfaceKHR> surface;
		detail::UniqueHandle<VkSwapchainKHR> swapchain;
		std::vector<VkImage> swapchain_images;
		std::vector<detail::UniqueHandle<VkImageView>> image_views;
		detail::UniqueHandle<VkCommandPool> command_pool;
		std::vector<Frame> frames;
		std::vector<detail::UniqueHandle<VkSemaphore>> render_finished;
		VmaBuffer vertex_buffer;
		detail::UniqueHandle<VkPipelineLayout> pipeline_layout;
		detail::UniqueHandle<VkPipeline> pipeline;
	};

	namespace {

		/// creates or recreates the swapchain. a zero-sized surface is a valid
		/// minimized state and leaves impl.swapchain empty rather than failing.
		[[nodiscard]] core::Result<> recreate_swapchain(Renderer::Impl& impl, bool force) {
			int const logical_width = static_cast<int>(impl.requested_width);
			int const logical_height = static_cast<int>(impl.requested_height);
			const auto [window_width, window_height] =
				window_pixels(impl.window, static_cast<std::uint32_t>(std::max(logical_width, 0)),
							  static_cast<std::uint32_t>(std::max(logical_height, 0)));

			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkSurfaceCapabilitiesKHR capabilities{};
			if (const VkResult result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(impl.gpu->physical_device(),
																				  impl.surface.get(), &capabilities);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("reading surface capabilities", result));
			}

			const VkExtent2D extent = choose_extent(capabilities, window_width, window_height);
			if (extent.width == 0 || extent.height == 0) {
				impl.minimized = true;
				return {};
			}

			if (!force && impl.swapchain && extent.width == impl.extent.width && extent.height == impl.extent.height) {
				impl.minimized = false;
				return {};
			}

			if (const VkResult result = vkDeviceWaitIdle(impl.gpu->device()); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("waiting for the device before swapchain recreation", result));
			}

			impl.swapchain_images.clear();
			impl.image_views.clear();
			impl.render_finished.clear();

			detail::UniqueHandle<VkSwapchainKHR> old_swapchain = std::move(impl.swapchain);

			std::uint32_t image_count = capabilities.minImageCount + 1;
			if (capabilities.maxImageCount != 0) {
				image_count = std::min(image_count, capabilities.maxImageCount);
			}

			if ((capabilities.supportedUsageFlags &
				 static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) == 0) {
				return std::unexpected(core::Error::graphics("the surface cannot be used as a color attachment"));
			}

			const std::array families{impl.gpu->graphics_family(), impl.gpu->present_family()};
			const bool unified = families[0] == families[1];

			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkSwapchainCreateInfoKHR create_info{};
			create_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
			create_info.surface = impl.surface.get();
			create_info.minImageCount = image_count;
			create_info.imageFormat = impl.surface_format.format;
			create_info.imageColorSpace = impl.surface_format.colorSpace;
			create_info.imageExtent = extent;
			create_info.imageArrayLayers = 1;
			create_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
			create_info.imageSharingMode = unified ? VK_SHARING_MODE_EXCLUSIVE : VK_SHARING_MODE_CONCURRENT;
			create_info.queueFamilyIndexCount = unified ? 1U : 2U;
			create_info.pQueueFamilyIndices = families.data();
			create_info.preTransform =
				(capabilities.supportedTransforms &
				 static_cast<VkSurfaceTransformFlagsKHR>(VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)) != 0 ?
					VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR :
					capabilities.currentTransform;
			create_info.compositeAlpha = choose_composite_alpha(capabilities.supportedCompositeAlpha);
			create_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
			create_info.clipped = VK_TRUE;
			create_info.oldSwapchain = old_swapchain.get();

			VkSwapchainKHR raw_swapchain = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateSwapchainKHR(impl.gpu->device(), &create_info, nullptr, &raw_swapchain);
				result != VK_SUCCESS) {
				impl.swapchain = std::move(old_swapchain);
				return std::unexpected(detail::vk_error("creating the swapchain", result));
			}

			old_swapchain.reset();

			VkDevice device = impl.gpu->device();
			detail::UniqueHandle<VkSwapchainKHR> swapchain(
				raw_swapchain, [device](VkSwapchainKHR handle) { vkDestroySwapchainKHR(device, handle, nullptr); });

			std::uint32_t actual_image_count = 0;
			if (const VkResult result = vkGetSwapchainImagesKHR(device, swapchain.get(), &actual_image_count, nullptr);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("counting swapchain images", result));
			}

			std::vector<VkImage> images(actual_image_count);
			if (const VkResult result =
					vkGetSwapchainImagesKHR(device, swapchain.get(), &actual_image_count, images.data());
				result != VK_SUCCESS && result != VK_INCOMPLETE) {
				return std::unexpected(detail::vk_error("reading swapchain images", result));
			}
			images.resize(actual_image_count);

			impl.image_views.clear();
			impl.image_views.reserve(images.size());
			for (VkImage image : images) {
				VkImageViewCreateInfo view_info{};
				view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
				view_info.image = image;
				view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
				view_info.format = impl.surface_format.format;
				view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
				view_info.subresourceRange.baseMipLevel = 0;
				view_info.subresourceRange.levelCount = 1;
				view_info.subresourceRange.baseArrayLayer = 0;
				view_info.subresourceRange.layerCount = 1;

				VkImageView raw_view = VK_NULL_HANDLE;
				if (const VkResult result = vkCreateImageView(device, &view_info, nullptr, &raw_view);
					result != VK_SUCCESS) {
					return std::unexpected(detail::vk_error("creating a swapchain image view", result));
				}

				impl.image_views.emplace_back(
					raw_view, [device](VkImageView view) { vkDestroyImageView(device, view, nullptr); });
			}

			impl.render_finished.clear();
			impl.render_finished.reserve(images.size());
			for (std::size_t image = 0; image < images.size(); ++image) {
				VkSemaphoreCreateInfo semaphore_info{};
				semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

				VkSemaphore raw_semaphore = VK_NULL_HANDLE;
				if (const VkResult result = vkCreateSemaphore(device, &semaphore_info, nullptr, &raw_semaphore);
					result != VK_SUCCESS) {
					return std::unexpected(detail::vk_error("creating a render-finished semaphore", result));
				}

				impl.render_finished.emplace_back(
					raw_semaphore, [device](VkSemaphore semaphore) { vkDestroySemaphore(device, semaphore, nullptr); });
			}

			impl.swapchain_images = images;
			impl.swapchain = std::move(swapchain);
			impl.extent = extent;
			impl.minimized = false;
			impl.swapchain_outdated = false;

			COLBY_DEBUG(std::format("swapchain configured at {}x{} with {} images", extent.width, extent.height,
									images.size()));
			return {};
		}

		[[nodiscard]] core::Result<> create_command_objects(Renderer::Impl& impl) {
			VkDevice device = impl.gpu->device();

			VkCommandPoolCreateInfo pool_info{};
			pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
			pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
			pool_info.queueFamilyIndex = impl.gpu->graphics_family();

			VkCommandPool raw_pool = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateCommandPool(device, &pool_info, nullptr, &raw_pool);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the frame command pool", result));
			}

			impl.command_pool = detail::UniqueHandle<VkCommandPool>(
				raw_pool, [device](VkCommandPool pool) { vkDestroyCommandPool(device, pool, nullptr); });

			impl.frames.clear();
			impl.frames.reserve(FRAMES_IN_FLIGHT);

			for (std::uint32_t index = 0; index < FRAMES_IN_FLIGHT; ++index) {
				Frame frame;

				VkSemaphoreCreateInfo semaphore_info{};
				semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
				VkSemaphore raw_semaphore = VK_NULL_HANDLE;
				if (const VkResult result = vkCreateSemaphore(device, &semaphore_info, nullptr, &raw_semaphore);
					result != VK_SUCCESS) {
					return std::unexpected(detail::vk_error("creating an image-available semaphore", result));
				}
				frame.image_available = detail::UniqueHandle<VkSemaphore>(
					raw_semaphore, [device](VkSemaphore semaphore) { vkDestroySemaphore(device, semaphore, nullptr); });

				VkFenceCreateInfo fence_info{};
				fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
				fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
				VkFence raw_fence = VK_NULL_HANDLE;
				if (const VkResult result = vkCreateFence(device, &fence_info, nullptr, &raw_fence);
					result != VK_SUCCESS) {
					return std::unexpected(detail::vk_error("creating an in-flight fence", result));
				}
				frame.in_flight = detail::UniqueHandle<VkFence>(
					raw_fence, [device](VkFence fence) { vkDestroyFence(device, fence, nullptr); });

				VkCommandBufferAllocateInfo allocate_info{};
				allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
				allocate_info.commandPool = impl.command_pool.get();
				allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
				allocate_info.commandBufferCount = 1;
				if (const VkResult result = vkAllocateCommandBuffers(device, &allocate_info, &frame.command_buffer);
					result != VK_SUCCESS) {
					return std::unexpected(detail::vk_error("allocating a frame command buffer", result));
				}

				impl.frames.push_back(std::move(frame));
			}

			return {};
		}

		[[nodiscard]] core::Result<> record_frame(Renderer::Impl& impl, Frame const& frame, std::uint32_t image_index,
												  const core::Mat4& view_projection) {
			if (const VkResult result = vkResetCommandBuffer(frame.command_buffer, 0); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("resetting a frame command buffer", result));
			}

			VkCommandBufferBeginInfo begin_info{};
			begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
			begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

			if (const VkResult result = vkBeginCommandBuffer(frame.command_buffer, &begin_info); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("beginning a frame command buffer", result));
			}

			if (image_index >= impl.swapchain_images.size() || image_index >= impl.image_views.size()) {
				return std::unexpected(core::Error::graphics("the acquired swapchain image index is out of range"));
			}

			VkImage image = impl.swapchain_images[image_index];

			VkImageMemoryBarrier2 const to_attachment =
				image_barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
							  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
							  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);

			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.imageMemoryBarrierCount = 1;
			dependency.pImageMemoryBarriers = &to_attachment;
			vkCmdPipelineBarrier2(frame.command_buffer, &dependency);

			VkRenderingAttachmentInfo color{};
			color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
			color.imageView = impl.image_views[image_index].get();
			color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
			color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			color.clearValue.color.float32[0] = 0.015F;
			color.clearValue.color.float32[1] = 0.015F;
			color.clearValue.color.float32[2] = 0.018F;
			color.clearValue.color.float32[3] = 1.0F;

			VkRenderingInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
			rendering.renderArea.offset = {.x = 0, .y = 0};
			rendering.renderArea.extent = impl.extent;
			rendering.layerCount = 1;
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachments = &color;

			vkCmdBeginRendering(frame.command_buffer, &rendering);

			VkViewport viewport{};
			viewport.x = 0.0F;
			viewport.y = static_cast<float>(impl.extent.height);
			viewport.width = static_cast<float>(impl.extent.width);
			viewport.height = -static_cast<float>(impl.extent.height);
			viewport.minDepth = 0.0F;
			viewport.maxDepth = 1.0F;
			vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);

			VkRect2D scissor{};
			scissor.offset = {.x = 0, .y = 0};
			scissor.extent = impl.extent;
			vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);

			vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline.get());
			vkCmdPushConstants(frame.command_buffer, impl.pipeline_layout.get(), VK_SHADER_STAGE_VERTEX_BIT, 0,
							   sizeof(core::Mat4), &view_projection);
			VkBuffer vertex_buffer = impl.vertex_buffer.get();
			constexpr VkDeviceSize offset = 0;
			vkCmdBindVertexBuffers(frame.command_buffer, 0, 1, &vertex_buffer, &offset);
			vkCmdDraw(frame.command_buffer, CAMERA_PROOF_VERTEX_COUNT, 1, 0, 0);

			vkCmdEndRendering(frame.command_buffer);

			VkImageMemoryBarrier2 const to_present =
				image_barrier(image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
							  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 0,
							  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_NONE);

			dependency.imageMemoryBarrierCount = 1;
			dependency.pImageMemoryBarriers = &to_present;
			vkCmdPipelineBarrier2(frame.command_buffer, &dependency);

			if (const VkResult result = vkEndCommandBuffer(frame.command_buffer); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("ending a frame command buffer", result));
			}

			return {};
		}

		[[nodiscard]] core::Result<> initialize(Renderer::Impl& impl, const std::filesystem::path& shader_path) {
			VkSurfaceKHR raw_surface = VK_NULL_HANDLE;
			if (!SDL_Vulkan_CreateSurface(impl.window, impl.gpu->instance(), nullptr, &raw_surface)) {
				return std::unexpected(sdl_error("creating the window surface"));
			}

			VkInstance instance = impl.gpu->instance();
			impl.surface = detail::UniqueHandle<VkSurfaceKHR>(raw_surface, [instance](VkSurfaceKHR surface) {
				SDL_Vulkan_DestroySurface(instance, surface, nullptr);
			});

			VkBool32 present_supported = VK_FALSE;
			if (const VkResult result = vkGetPhysicalDeviceSurfaceSupportKHR(
					impl.gpu->physical_device(), impl.gpu->present_family(), impl.surface.get(), &present_supported);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("checking present support on the window surface", result));
			}
			if (present_supported == VK_FALSE) {
				return std::unexpected(
					core::Error::graphics("the selected queue family cannot present to this surface"));
			}

			auto format_result = choose_surface_format(impl.gpu->physical_device(), impl.surface.get());
			if (!format_result) {
				return std::unexpected(format_result.error());
			}
			impl.surface_format = *format_result;

			if (const auto result = require_fifo(impl.gpu->physical_device(), impl.surface.get()); !result) {
				return std::unexpected(result.error());
			}

			impl.requested_width = 1280;
			impl.requested_height = 720;
			if (const auto result = recreate_swapchain(impl, false); !result) {
				return std::unexpected(result.error());
			}

			if (const auto result = create_command_objects(impl); !result) {
				return std::unexpected(result.error());
			}

			auto vertex_buffer = create_vertex_buffer(impl.gpu->allocator());
			if (!vertex_buffer) {
				return std::unexpected(vertex_buffer.error());
			}
			impl.vertex_buffer = std::move(*vertex_buffer);

			if (const auto result = create_pipeline(impl.gpu->device(), shader_path, impl.surface_format.format,
													impl.pipeline_layout, impl.pipeline);
				!result) {
				return std::unexpected(result.error());
			}

			return {};
		}

	} // namespace

	core::Result<std::unique_ptr<Renderer>> Renderer::create(Gpu& gpu, SDL_Window* window,
															 const std::filesystem::path& triangle_shader) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		impl->window = window;

		if (const auto result = initialize(*impl, triangle_shader); !result) {
			return std::unexpected(result.error());
		}

		return std::unique_ptr<Renderer>(new Renderer(std::move(impl)));
	}

	Renderer::Renderer(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }

	Renderer::~Renderer() {
		if (!impl_) {
			return;
		}

		// object destruction is shutdown, not frame synchronization. submitted
		// work has to be finished before the swapchain, command pool, semaphores
		// and vma buffer it uses can be destroyed.
		if (impl_->gpu != nullptr && impl_->gpu->device() != VK_NULL_HANDLE) {
			static_cast<void>(vkDeviceWaitIdle(impl_->gpu->device()));
		}
	}

	void Renderer::resize(std::uint32_t width, std::uint32_t height) {
		impl_->requested_width = width;
		impl_->requested_height = height;

		if (width == 0 || height == 0) {
			impl_->minimized = true;
			impl_->resize_pending = false;
			return;
		}

		impl_->minimized = false;
		impl_->resize_pending = true;
	}

	core::Result<> Renderer::render(const core::Mat4& view_projection) {
		Impl& impl = *impl_;

		if (impl.minimized) {
			return {};
		}

		if (impl.resize_pending) {
			impl.resize_pending = false;
			if (const auto result = recreate_swapchain(impl, impl.swapchain_outdated); !result) {
				return std::unexpected(result.error());
			}
			if (impl.minimized) {
				return {};
			}
		}

		if (!impl.swapchain || impl.frames.empty()) {
			return {};
		}

		const Frame& frame = impl.frames[impl.frame_index];
		VkDevice device = impl.gpu->device();
		VkFence fence = frame.in_flight.get();

		if (const VkResult result = vkWaitForFences(device, 1, &fence, VK_TRUE, FOREVER); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("waiting for a frame fence", result));
		}

		std::uint32_t image_index = 0;
		const VkResult acquire = vkAcquireNextImageKHR(device, impl.swapchain.get(), FOREVER,
													   frame.image_available.get(), VK_NULL_HANDLE, &image_index);
		if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
			impl.swapchain_outdated = true;
			impl.resize_pending = true;
			return {};
		}
		if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) {
			return std::unexpected(detail::vk_error("acquiring the next swapchain image", acquire));
		}
		const bool stale = acquire == VK_SUBOPTIMAL_KHR;

		if (image_index >= impl.image_views.size() || image_index >= impl.render_finished.size()) {
			return std::unexpected(core::Error::graphics("the acquired swapchain image has no view or semaphore"));
		}

		if (const VkResult result = vkResetFences(device, 1, &fence); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("resetting a frame fence", result));
		}

		if (const auto result = record_frame(impl, frame, image_index, view_projection); !result) {
			return std::unexpected(result.error());
		}

		VkSemaphoreSubmitInfo wait_semaphore{};
		wait_semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
		wait_semaphore.semaphore = frame.image_available.get();
		wait_semaphore.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

		VkCommandBufferSubmitInfo command_buffer{};
		command_buffer.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
		command_buffer.commandBuffer = frame.command_buffer;

		VkSemaphoreSubmitInfo signal_semaphore{};
		signal_semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
		signal_semaphore.semaphore = impl.render_finished[image_index].get();
		signal_semaphore.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

		VkSubmitInfo2 submit{};
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
		submit.waitSemaphoreInfoCount = 1;
		submit.pWaitSemaphoreInfos = &wait_semaphore;
		submit.commandBufferInfoCount = 1;
		submit.pCommandBufferInfos = &command_buffer;
		submit.signalSemaphoreInfoCount = 1;
		submit.pSignalSemaphoreInfos = &signal_semaphore;

		if (const VkResult result = vkQueueSubmit2(impl.gpu->graphics_queue(), 1, &submit, fence);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("submitting a frame", result));
		}

		VkSemaphore finished = impl.render_finished[image_index].get();
		VkSwapchainKHR swapchain = impl.swapchain.get();

		VkPresentInfoKHR present{};
		present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
		present.waitSemaphoreCount = 1;
		present.pWaitSemaphores = &finished;
		present.swapchainCount = 1;
		present.pSwapchains = &swapchain;
		present.pImageIndices = &image_index;

		const VkResult presented = vkQueuePresentKHR(impl.gpu->present_queue(), &present);
		if (presented == VK_ERROR_OUT_OF_DATE_KHR) {
			impl.swapchain_outdated = true;
			impl.resize_pending = true;
		} else if (presented == VK_SUBOPTIMAL_KHR) {
			impl.resize_pending = true;
		} else if (presented != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("presenting a frame", presented));
		}

		if (stale) {
			impl.resize_pending = true;
		}

		impl.frame_index = (impl.frame_index + 1) % FRAMES_IN_FLIGHT;
		return {};
	}

	std::pair<std::uint32_t, std::uint32_t> Renderer::size() const {
		if (impl_->minimized) {
			return {0, 0};
		}

		return {impl_->extent.width, impl_->extent.height};
	}

	VkFormat Renderer::format() const {
		return impl_->surface_format.format;
	}

} // namespace colby::engine
