#include "engine/mesh_capture.hpp"

#include "core/abi/entity.hpp"
#include "core/abi/mesh_file.hpp"
#include "engine/gpu.hpp"
#include "engine/shader.hpp"
#include "engine/vulkan_error.hpp"
#include "engine/vulkan_handle.hpp"

#include <vk_mem_alloc.h>

#include <array>
#include <bit>
#include <cstring>
#include <utility>

namespace colby::engine {
	namespace {
		using core::Mat3;
		using core::Mat4;
		using core::Result;
		using core::Vec3;
		using core::abi::MeshVertex;
		using core::abi::Transform;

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

		[[nodiscard]] std::array<Transform, 3> transforms() {
			Transform floor = Transform::at(Vec3(0.0F, -0.5F, 0.0F));
			floor.scale = Vec3(14.0F, 1.0F, 14.0F);
			return {floor, Transform::at(Vec3(0.0F, 0.0F, 0.0F)), Transform::at(Vec3(2.5F, 0.0F, 0.0F))};
		}

		[[nodiscard]] core::abi::Camera camera() {
			core::abi::Camera out;
			out.position = Vec3(4.0F, 4.0F, 7.0F);
			out.target = Vec3(0.0F, 0.0F, 0.0F);
			out.up = Vec3(0.0F, 1.0F, 0.0F);
			out.fov_y = 0.9F;
			return out;
		}

		[[nodiscard]] std::vector<std::uint32_t> matrix_bits(const Mat4& matrix) {
			std::vector<std::uint32_t> bits;
			for (glm::length_t c = 0; c < 4; ++c) {
				for (glm::length_t r = 0; r < 4; ++r) {
					bits.push_back(std::bit_cast<std::uint32_t>(matrix[c][r]));
				}
			}
			return bits;
		}

		[[nodiscard]] std::array<float, 16> columns(const Mat4& matrix) {
			std::array<float, 16> out{};
			std::size_t at = 0;
			for (glm::length_t c = 0; c < 4; ++c) {
				for (glm::length_t r = 0; r < 4; ++r) {
					out.at(at++) = matrix[c][r];
				}
			}
			return out;
		}

		[[nodiscard]] std::array<float, 16> normal_matrix(const Mat4& model) {
			const Mat3 normal = glm::transpose(glm::inverse(Mat3(model)));
			Mat4 held(0.0F);
			for (glm::length_t c = 0; c < 3; ++c) {
				for (glm::length_t r = 0; r < 3; ++r) {
					held[c][r] = normal[c][r];
				}
			}
			return columns(held);
		}

		struct Uniforms {
			std::array<float, 16> view_projection{};
			std::array<float, 16> model{};
			std::array<float, 16> normal{};
			std::array<float, 4> color{};
			std::array<float, 4> light{};
			std::array<float, 4> ambient{};
		};
		static_assert(sizeof(Uniforms) == 240);

		[[nodiscard]] Result<VmaBuffer> buffer(VmaAllocator allocator, const void* data, std::size_t size,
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

		[[nodiscard]] Result<VmaImage> image(VmaAllocator allocator, std::uint32_t width, std::uint32_t height,
											 VkFormat format, VkImageUsageFlags usage, const char* action) {
			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkImageCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
			info.imageType = VK_IMAGE_TYPE_2D;
			info.format = format;
			info.extent = {.width = width, .height = height, .depth = 1};
			info.mipLevels = 1;
			info.arrayLayers = 1;
			info.samples = VK_SAMPLE_COUNT_1_BIT;
			info.tiling = VK_IMAGE_TILING_OPTIMAL;
			info.usage = usage;
			info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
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

		[[nodiscard]] Result<detail::UniqueHandle<VkImageView>> view(VkDevice device, VkImage image, VkFormat format,
																	 VkImageAspectFlags aspect) {
			VkImageViewCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
			info.image = image;
			info.viewType = VK_IMAGE_VIEW_TYPE_2D;
			info.format = format;
			info.subresourceRange = {
				.aspectMask = aspect,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			VkImageView held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateImageView(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a capture image view", result));
			}
			return detail::UniqueHandle<VkImageView>(
				held, [device](VkImageView v) { vkDestroyImageView(device, v, nullptr); });
		}

		void barrier(VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect, VkImageLayout before,
					 VkImageLayout after, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
					 VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
			VkImageMemoryBarrier2 one{};
			one.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			one.srcStageMask = src_stage;
			one.srcAccessMask = src_access;
			one.dstStageMask = dst_stage;
			one.dstAccessMask = dst_access;
			one.oldLayout = before;
			one.newLayout = after;
			one.image = image;
			one.subresourceRange = {
				.aspectMask = aspect,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.imageMemoryBarrierCount = 1;
			dependency.pImageMemoryBarriers = &one;
			vkCmdPipelineBarrier2(command, &dependency);
		}

	} // namespace

	Result<MeshCaptureScene> control_mesh_scene(const std::filesystem::path& pyramid) {
		auto loaded = core::abi::MeshFile::open(pyramid);
		if (!loaded) {
			return std::unexpected(loaded.error());
		}
		const auto places = transforms();
		MeshCaptureScene scene{
			.camera = camera(),
			.clear = Vec3(0.04F, 0.05F, 0.07F),
			.light_direction = Vec3(-0.5F, -1.0F, -0.35F),
			.ambient = 0.22F,
			.entities = {},
		};
		scene.entities.push_back(
			{.mesh = core::abi::quad(), .model = places[0].matrix(), .color = Vec3(0.16F, 0.17F, 0.20F)});
		scene.entities.push_back(
			{.mesh = core::abi::cube(), .model = places[1].matrix(), .color = Vec3(0.95F, 0.76F, 0.20F)});
		scene.entities.push_back(
			{.mesh = loaded->to_mesh_data(), .model = places[2].matrix(), .color = Vec3(0.9F, 0.1F, 0.1F)});
		return scene;
	}

	std::vector<std::uint32_t> control_view_projection_bits() {
		return matrix_bits(camera().view_projection(1280.0F / 720.0F));
	}

	std::vector<std::uint32_t> control_model_bits(std::size_t entity) {
		const auto places = transforms();
		return entity < places.size() ? matrix_bits(places.at(entity).matrix()) : std::vector<std::uint32_t>{};
	}

	struct MeshCapture::Impl {
		Gpu* gpu = nullptr;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		detail::UniqueHandle<VkDescriptorSetLayout> descriptor_layout;
		detail::UniqueHandle<VkDescriptorPool> descriptor_pool;
		detail::UniqueHandle<VkPipelineLayout> pipeline_layout;
		detail::UniqueHandle<VkPipeline> pipeline;
		detail::UniqueHandle<VkCommandPool> command_pool;
		VkCommandBuffer command = VK_NULL_HANDLE;
	};

	namespace {
		Result<> make_pipeline(MeshCapture::Impl& impl, const std::filesystem::path& shader_path) {
			VkDevice device = impl.gpu->device();
			VkDescriptorSetLayoutBinding binding{};
			binding.binding = 0;
			binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			binding.descriptorCount = 1;
			binding.stageFlags = static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT) |
								 static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT);
			VkDescriptorSetLayoutCreateInfo layout_info{};
			layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
			layout_info.bindingCount = 1;
			layout_info.pBindings = &binding;
			VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
			if (const VkResult r = vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &set_layout);
				r != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the mesh descriptor layout", r));
			}
			impl.descriptor_layout = {
				set_layout, [device](VkDescriptorSetLayout h) { vkDestroyDescriptorSetLayout(device, h, nullptr); }};
			VkDescriptorPoolSize size{};
			size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			size.descriptorCount = 8;
			VkDescriptorPoolCreateInfo pool_info{};
			pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
			pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
			pool_info.maxSets = 8;
			pool_info.poolSizeCount = 1;
			pool_info.pPoolSizes = &size;
			VkDescriptorPool pool = VK_NULL_HANDLE;
			if (const VkResult r = vkCreateDescriptorPool(device, &pool_info, nullptr, &pool); r != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the mesh descriptor pool", r));
			}
			impl.descriptor_pool = {pool,
									[device](VkDescriptorPool h) { vkDestroyDescriptorPool(device, h, nullptr); }};
			auto shader = shader::create_shader_module(device, shader_path);
			if (!shader) {
				return std::unexpected(shader.error());
			}
			detail::UniqueHandle<VkShaderModule> const module(
				*shader, [device](VkShaderModule h) { vkDestroyShaderModule(device, h, nullptr); });
			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = module.get();
			stages[0].pName = "vertex_main";
			stages[1] = stages[0];
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].pName = "fragment_main";
			const VkVertexInputBindingDescription vertex_binding{
				.binding = 0,
				.stride = sizeof(MeshVertex),
				.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
			};
			const std::array attrs{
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
			};
			VkPipelineVertexInputStateCreateInfo vertices{};
			vertices.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertices.vertexBindingDescriptionCount = 1;
			vertices.pVertexBindingDescriptions = &vertex_binding;
			vertices.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attrs.size());
			vertices.pVertexAttributeDescriptions = attrs.data();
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
			// vulkan requires zero-initialization; zero is also the valid empty bitmask value.
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo depth{};
			depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			depth.depthTestEnable = VK_TRUE;
			depth.depthWriteEnable = VK_TRUE;
			depth.depthCompareOp = VK_COMPARE_OP_LESS;
			VkPipelineColorBlendAttachmentState blend_attachment{};
			blend_attachment.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
											  static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			VkPipelineColorBlendStateCreateInfo blend{};
			blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blend.attachmentCount = 1;
			blend.pAttachments = &blend_attachment;
			const std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic{};
			dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
			dynamic.pDynamicStates = dynamic_states.data();
			VkPipelineLayoutCreateInfo pipeline_layout_info{};
			pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
			pipeline_layout_info.setLayoutCount = 1;
			VkDescriptorSetLayout raw_layout = impl.descriptor_layout.get();
			pipeline_layout_info.pSetLayouts = &raw_layout;
			VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
			if (const VkResult r = vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout);
				r != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the mesh pipeline layout", r));
			}
			impl.pipeline_layout = {pipeline_layout,
									[device](VkPipelineLayout h) { vkDestroyPipelineLayout(device, h, nullptr); }};
			const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
			const VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachmentFormats = &color_format;
			rendering.depthAttachmentFormat = depth_format;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertices;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pDepthStencilState = &depth;
			info.pColorBlendState = &blend;
			info.pDynamicState = &dynamic;
			info.layout = impl.pipeline_layout.get();
			VkPipeline pipeline = VK_NULL_HANDLE;
			if (const VkResult r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
				r != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the mesh pipeline", r));
			}
			impl.pipeline = {pipeline, [device](VkPipeline h) { vkDestroyPipeline(device, h, nullptr); }};
			return {};
		}
	} // namespace

	Result<std::unique_ptr<MeshCapture>> MeshCapture::create(Gpu& gpu, const std::filesystem::path& shader_path,
															 std::uint32_t width, std::uint32_t height) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		impl->width = width;
		impl->height = height;
		if (const auto result = make_pipeline(*impl, shader_path); !result) {
			return std::unexpected(result.error());
		}
		VkCommandPoolCreateInfo pool_info{};
		pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		pool_info.queueFamilyIndex = gpu.graphics_family();
		VkCommandPool pool = VK_NULL_HANDLE;
		if (const VkResult r = vkCreateCommandPool(gpu.device(), &pool_info, nullptr, &pool); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the mesh command pool", r));
		}
		impl->command_pool = {pool,
							  [device = gpu.device()](VkCommandPool h) { vkDestroyCommandPool(device, h, nullptr); }};
		VkCommandBufferAllocateInfo allocate{};
		allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocate.commandPool = pool;
		allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocate.commandBufferCount = 1;
		if (const VkResult r = vkAllocateCommandBuffers(gpu.device(), &allocate, &impl->command); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("allocating the mesh command buffer", r));
		}
		return std::unique_ptr<MeshCapture>(new MeshCapture(std::move(impl)));
	}

	MeshCapture::MeshCapture(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }
	MeshCapture::~MeshCapture() = default;

	Result<CapturedImage> MeshCapture::render(const MeshCaptureScene& scene) {
		Impl const& impl = *impl_;
		Gpu const& gpu = *impl.gpu;
		VkDevice device = gpu.device();
		VmaAllocator allocator = gpu.allocator();
		const std::size_t bytes = static_cast<std::size_t>(impl.width) * impl.height * 4U;
		auto color = image(allocator, impl.width, impl.height, VK_FORMAT_R8G8B8A8_UNORM,
						   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
							   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
						   "creating the capture color image");
		if (!color) {
			return std::unexpected(color.error());
		}
		auto depth = image(allocator, impl.width, impl.height, VK_FORMAT_D32_SFLOAT,
						   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, "creating the capture depth image");
		if (!depth) {
			return std::unexpected(depth.error());
		}
		auto color_view = view(device, color->get(), VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
		if (!color_view) {
			return std::unexpected(color_view.error());
		}
		auto depth_view = view(device, depth->get(), VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);
		if (!depth_view) {
			return std::unexpected(depth_view.error());
		}
		auto readback =
			buffer(allocator, nullptr, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, "creating the capture readback buffer");
		if (!readback) {
			return std::unexpected(readback.error());
		}

		struct GpuEntity {
			VmaBuffer vertices;
			VmaBuffer indices;
			VmaBuffer uniforms;
			VkDescriptorSet set = VK_NULL_HANDLE;
			std::uint32_t index_count = 0;
		};
		std::vector<GpuEntity> entities;
		std::vector<VkDescriptorSet> sets(scene.entities.size(), VK_NULL_HANDLE);
		if (!scene.entities.empty()) {
			std::vector<VkDescriptorSetLayout> layouts(scene.entities.size(), impl.descriptor_layout.get());
			VkDescriptorSetAllocateInfo allocate{};
			allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			allocate.descriptorPool = impl.descriptor_pool.get();
			allocate.descriptorSetCount = static_cast<std::uint32_t>(layouts.size());
			allocate.pSetLayouts = layouts.data();
			if (const VkResult r = vkAllocateDescriptorSets(device, &allocate, sets.data()); r != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("allocating mesh descriptor sets", r));
			}
		}
		const auto vp =
			columns(scene.camera.view_projection(static_cast<float>(impl.width) / static_cast<float>(impl.height)));
		const Vec3 light = core::detail::glam_normalized(scene.light_direction);
		for (std::size_t at = 0; at < scene.entities.size(); ++at) {
			const MeshCaptureEntity& source = scene.entities[at];
			GpuEntity held;
			auto v = buffer(allocator, source.mesh.vertices.data(), source.mesh.vertices.size() * sizeof(MeshVertex),
							VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, "creating a mesh vertex buffer");
			if (!v) {
				return std::unexpected(v.error());
			}
			held.vertices = std::move(*v);
			auto i = buffer(allocator, source.mesh.indices.data(), source.mesh.indices.size() * sizeof(std::uint32_t),
							VK_BUFFER_USAGE_INDEX_BUFFER_BIT, "creating a mesh index buffer");
			if (!i) {
				return std::unexpected(i.error());
			}
			held.indices = std::move(*i);
			Uniforms uniforms{
				.view_projection = vp,
				.model = columns(source.model),
				.normal = normal_matrix(source.model),
				.color = {source.color.x, source.color.y, source.color.z, 1.0F},
				.light = {light.x, light.y, light.z, 0.0F},
				.ambient = {scene.ambient, 0.0F, 0.0F, 0.0F},
			};
			auto u = buffer(allocator, &uniforms, sizeof(uniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
							"creating a mesh uniform buffer");
			if (!u) {
				return std::unexpected(u.error());
			}
			held.uniforms = std::move(*u);
			held.set = sets[at];
			held.index_count = static_cast<std::uint32_t>(source.mesh.indices.size());
			VkDescriptorBufferInfo const info{.buffer = held.uniforms.get(), .offset = 0, .range = sizeof(Uniforms)};
			VkWriteDescriptorSet write{};
			write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			write.dstSet = held.set;
			write.dstBinding = 0;
			write.descriptorCount = 1;
			write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			write.pBufferInfo = &info;
			vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
			entities.push_back(std::move(held));
		}
		if (const VkResult r = vkResetCommandBuffer(impl.command, 0); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("resetting the mesh command buffer", r));
		}
		VkCommandBufferBeginInfo begin{};
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (const VkResult r = vkBeginCommandBuffer(impl.command, &begin); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("beginning the mesh command buffer", r));
		}
		barrier(impl.command, color->get(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		barrier(impl.command, depth->get(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		VkRenderingAttachmentInfo color_attachment{};
		color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		color_attachment.imageView = color_view->get();
		color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		color_attachment.clearValue.color.float32[0] = scene.clear.x;
		color_attachment.clearValue.color.float32[1] = scene.clear.y;
		color_attachment.clearValue.color.float32[2] = scene.clear.z;
		color_attachment.clearValue.color.float32[3] = 1.0F;
		VkRenderingAttachmentInfo depth_attachment{};
		depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		depth_attachment.imageView = depth_view->get();
		depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		depth_attachment.clearValue.depthStencil.depth = 1.0F;
		VkRenderingInfo rendering{};
		rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		rendering.renderArea = {.offset = {.x = 0, .y = 0}, .extent = {.width = impl.width, .height = impl.height}};
		rendering.layerCount = 1;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachments = &color_attachment;
		rendering.pDepthAttachment = &depth_attachment;
		vkCmdBeginRendering(impl.command, &rendering);
		const VkViewport viewport{
			.x = 0.0F,
			.y = static_cast<float>(impl.height),
			.width = static_cast<float>(impl.width),
			.height = -static_cast<float>(impl.height),
			.minDepth = 0.0F,
			.maxDepth = 1.0F,
		};
		const VkRect2D scissor{.offset = {.x = 0, .y = 0}, .extent = {.width = impl.width, .height = impl.height}};
		vkCmdSetViewport(impl.command, 0, 1, &viewport);
		vkCmdSetScissor(impl.command, 0, 1, &scissor);
		vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline.get());
		for (const GpuEntity& entity : entities) {
			const VkDeviceSize zero = 0;
			VkBuffer vertex = entity.vertices.get();
			vkCmdBindVertexBuffers(impl.command, 0, 1, &vertex, &zero);
			vkCmdBindIndexBuffer(impl.command, entity.indices.get(), 0, VK_INDEX_TYPE_UINT32);
			vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 0, 1,
									&entity.set, 0, nullptr);
			vkCmdDrawIndexed(impl.command, entity.index_count, 1, 0, 0, 0);
		}
		vkCmdEndRendering(impl.command);
		barrier(impl.command, color->get(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		VkBufferImageCopy copy{};
		copy.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		};
		copy.imageExtent = {.width = impl.width, .height = impl.height, .depth = 1};
		vkCmdCopyImageToBuffer(impl.command, color->get(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback->get(), 1,
							   &copy);
		if (const VkResult r = vkEndCommandBuffer(impl.command); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("ending the mesh command buffer", r));
		}
		VkSubmitInfo submit{};
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &impl.command;
		if (const VkResult r = vkQueueSubmit(gpu.graphics_queue(), 1, &submit, VK_NULL_HANDLE); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("submitting the mesh capture", r));
		}
		if (const VkResult r = vkQueueWaitIdle(gpu.graphics_queue()); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("waiting for the mesh capture", r));
		}
		void* mapped = nullptr;
		if (const VkResult r = vmaMapMemory(allocator, readback->allocation(), &mapped); r != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("mapping the capture readback", r));
		}
		CapturedImage out{.width = impl.width, .height = impl.height, .pixels = std::vector<std::uint8_t>(bytes)};
		std::memcpy(out.pixels.data(), mapped, bytes);
		vmaUnmapMemory(allocator, readback->allocation());
		if (!sets.empty()) {
			vkFreeDescriptorSets(device, impl.descriptor_pool.get(), static_cast<std::uint32_t>(sets.size()),
								 sets.data());
		}
		return out;
	}

} // namespace colby::engine
