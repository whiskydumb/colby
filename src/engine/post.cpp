#include "engine/post.hpp"

#include "engine/gpu.hpp"
#include "engine/shader.hpp"
#include "engine/vma_raii.hpp"
#include "engine/vulkan_util.hpp"

#include <vk_mem_alloc.h>

#include <array>
#include <cmath>
#include <cstring>

namespace colby::engine {
	namespace {
		constexpr std::uint32_t METER_WIDE = 64;
		constexpr std::uint32_t METER_SMALL = 8;
		constexpr float MIDDLE_GREY = 0.18F;

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define COLBY_POST_TAKE(field, expression)         \
	do {                                           \
		auto held_ = (expression);                 \
		if (!held_) {                              \
			return std::unexpected(held_.error()); \
		}                                          \
		(field) = std::move(*held_);               \
	} while (false)

		/// one linear clamped sampler, which is what every post pass reads with.
		[[nodiscard]] core::Result<detail::UniqueHandle<VkSampler>> post_sampler(VkDevice device) {
			VkSamplerCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			info.magFilter = VK_FILTER_LINEAR;
			info.minFilter = VK_FILTER_LINEAR;
			info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
			info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.maxLod = VK_LOD_CLAMP_NONE;
			VkSampler held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateSampler(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the post sampler", result));
			}
			return vkutil::device_handle<VkSampler, vkDestroySampler>(device, held);
		}

		/// the full-screen replace pipeline shared by every post pass.
		[[nodiscard]] core::Result<detail::UniqueHandle<VkPipeline>>
		post_pipeline(VkDevice device, VkPipelineLayout layout, VkShaderModule shader, const char* fragment,
					  VkFormat format) {
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			stages[0].pName = "vertex_screen";
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = fragment;
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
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
			raster.cullMode = VK_CULL_MODE_NONE;
			raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
			raster.lineWidth = 1.0F;
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineColorBlendAttachmentState color{};
			color.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT) |
								   static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			blending.attachmentCount = 1;
			blending.pAttachments = &color;
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachmentFormats = &format;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = 2;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a post pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}

		/// transitions a color image between shader reading and attachment writing.
		void color_reattach(VkCommandBuffer command, VkImage image, VkImageLayout before) {
			vkutil::image_barrier(
				command, image, VK_IMAGE_ASPECT_COLOR_BIT, before, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				before == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT :
													  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
				before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		}

		/// transitions a color image from attachment writing to shader reading.
		void color_readable(VkCommandBuffer command, VkImage image) {
			vkutil::image_barrier(command, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
								  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
								  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
								  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
	} // namespace

	struct PostChain::Impl {
		Gpu* gpu = nullptr;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		VkCommandPool command_pool = VK_NULL_HANDLE;
		VkCommandBuffer command = VK_NULL_HANDLE;
		VmaImage target;
		detail::UniqueHandle<VkImageView> target_view;
		std::array<VmaImage, 2> rungs;
		std::array<detail::UniqueHandle<VkImageView>, 2> rung_views;
		std::array<VmaImage, 2> eyes;
		std::array<detail::UniqueHandle<VkImageView>, 2> eye_views;
		VmaBuffer tuning_buffer;
		detail::UniqueHandle<VkSampler> sampler;
		detail::UniqueHandle<VkDescriptorSetLayout> tuning_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> source_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> eye_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> bloom_layout;
		detail::UniqueHandle<VkPipelineLayout> pipeline_layout;
		detail::UniqueHandle<VkShaderModule> shader;
		detail::UniqueHandle<VkPipeline> luminance;
		detail::UniqueHandle<VkPipeline> reduce;
		detail::UniqueHandle<VkPipeline> adapt;
		detail::UniqueHandle<VkPipeline> composite;
		detail::UniqueHandle<VkDescriptorPool> descriptor_pool;
		VkDescriptorSet tuning_set = VK_NULL_HANDLE;
		VkDescriptorSet target_set = VK_NULL_HANDLE;
		std::array<VkDescriptorSet, 2> rung_sets{};
		std::array<VkDescriptorSet, 2> eye_sets{};
		VkDescriptorSet bloom_stand_in_set = VK_NULL_HANDLE;
		VkImageLayout target_layout = VK_IMAGE_LAYOUT_UNDEFINED;
		std::array<VkImageLayout, 2> rung_layouts{VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};
		std::uint32_t eye = 0;
		bool adapted = false;

		Impl() = default;
		Impl(const Impl&) = delete;
		Impl(Impl&&) = delete;
		Impl& operator=(const Impl&) = delete;
		Impl& operator=(Impl&&) = delete;

		~Impl() {
			if (gpu != nullptr && command_pool != VK_NULL_HANDLE) {
				vkDestroyCommandPool(gpu->device(), command_pool, nullptr);
			}
		}
	};

	core::Result<std::unique_ptr<PostChain>> PostChain::create(Gpu& gpu, const std::filesystem::path& shader_path,
															   std::uint32_t width, std::uint32_t height,
															   VkFormat final_format) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		impl->width = width;
		impl->height = height;
		VkDevice device = gpu.device();
		VmaAllocator allocator = gpu.allocator();

		VkCommandPoolCreateInfo pool{};
		pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		pool.queueFamilyIndex = gpu.graphics_family();
		if (const VkResult result = vkCreateCommandPool(device, &pool, nullptr, &impl->command_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the post command pool", result));
		}
		VkCommandBufferAllocateInfo allocate{};
		allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocate.commandPool = impl->command_pool;
		allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocate.commandBufferCount = 1;
		if (const VkResult result = vkAllocateCommandBuffers(device, &allocate, &impl->command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("allocating the post command buffer", result));
		}

		COLBY_POST_TAKE(impl->target,
						vma_detail::image(allocator, width, height, VK_FORMAT_R16G16B16A16_SFLOAT,
										  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
											  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT),
										  "creating the hdr target"));
		COLBY_POST_TAKE(impl->target_view, vma_detail::view(device, impl->target.get(), VK_FORMAT_R16G16B16A16_SFLOAT,
															VK_IMAGE_ASPECT_COLOR_BIT));
		for (std::size_t index = 0; index < 2; ++index) {
			const std::uint32_t side = index == 0 ? METER_WIDE : METER_SMALL;
			COLBY_POST_TAKE(impl->rungs[index],
							vma_detail::image(allocator, side, side, VK_FORMAT_R16_SFLOAT,
											  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
												  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT),
											  "creating a luminance ladder rung"));
			COLBY_POST_TAKE(impl->rung_views[index], vma_detail::view(device, impl->rungs[index].get(),
																	  VK_FORMAT_R16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT));
			COLBY_POST_TAKE(impl->eyes[index],
							vma_detail::image(allocator, 1, 1, VK_FORMAT_R16_SFLOAT,
											  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
												  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) |
												  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT),
											  "creating an eye texture"));
			COLBY_POST_TAKE(impl->eye_views[index], vma_detail::view(device, impl->eyes[index].get(),
																	 VK_FORMAT_R16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT));
		}
		const std::array<std::uint8_t, 64> zeroes{};
		COLBY_POST_TAKE(impl->tuning_buffer,
						vma_detail::buffer(allocator, zeroes.data(), zeroes.size(), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
										   "creating the post tuning buffer"));
		COLBY_POST_TAKE(impl->sampler, post_sampler(device));
		COLBY_POST_TAKE(impl->tuning_layout,
						vkutil::descriptor_layout(
							device,
							{vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT)},
							"creating the post tuning layout"));
		COLBY_POST_TAKE(impl->source_layout,
						vkutil::descriptor_layout(
							device,
							{vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
							 vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)},
							"creating the post source layout"));
		COLBY_POST_TAKE(impl->eye_layout,
						vkutil::descriptor_layout(
							device,
							{vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT)},
							"creating the post eye layout"));
		COLBY_POST_TAKE(impl->bloom_layout,
						vkutil::descriptor_layout(
							device,
							{vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
							 vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)},
							"creating the post bloom layout"));

		const std::array layouts{
			impl->tuning_layout.get(),
			impl->source_layout.get(),
			impl->eye_layout.get(),
			impl->bloom_layout.get(),
		};
		VkPipelineLayoutCreateInfo pipeline_layout{};
		pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipeline_layout.setLayoutCount = static_cast<std::uint32_t>(layouts.size());
		pipeline_layout.pSetLayouts = layouts.data();
		VkPipelineLayout held_layout = VK_NULL_HANDLE;
		if (const VkResult result = vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &held_layout);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the post pipeline layout", result));
		}
		impl->pipeline_layout = vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held_layout);
		VkShaderModule module = VK_NULL_HANDLE;
		auto loaded = shader::create_shader_module(device, shader_path);
		if (!loaded) {
			return std::unexpected(loaded.error());
		}
		module = *loaded;
		impl->shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, module);
		COLBY_POST_TAKE(impl->luminance, post_pipeline(device, impl->pipeline_layout.get(), module,
													   "fragment_luminance", VK_FORMAT_R16_SFLOAT));
		COLBY_POST_TAKE(impl->reduce, post_pipeline(device, impl->pipeline_layout.get(), module, "fragment_reduce",
													VK_FORMAT_R16_SFLOAT));
		COLBY_POST_TAKE(impl->adapt, post_pipeline(device, impl->pipeline_layout.get(), module, "fragment_adapt",
												   VK_FORMAT_R16_SFLOAT));
		COLBY_POST_TAKE(impl->composite,
						post_pipeline(device, impl->pipeline_layout.get(), module, "fragment_composite", final_format));

		const std::array pool_sizes{
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 12},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 8},
		};
		VkDescriptorPoolCreateInfo pool_info{};
		pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
		pool_info.maxSets = 8;
		pool_info.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
		pool_info.pPoolSizes = pool_sizes.data();
		VkDescriptorPool held_pool = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateDescriptorPool(device, &pool_info, nullptr, &held_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the post descriptor pool", result));
		}
		impl->descriptor_pool = vkutil::device_handle<VkDescriptorPool, vkDestroyDescriptorPool>(device, held_pool);
		const std::vector<VkDescriptorSetLayout> set_layouts{
			impl->tuning_layout.get(), impl->source_layout.get(), impl->source_layout.get(), impl->source_layout.get(),
			impl->eye_layout.get(),	   impl->eye_layout.get(),	  impl->bloom_layout.get(),
		};
		auto sets = vkutil::descriptor_sets(device, impl->descriptor_pool.get(), set_layouts,
											"allocating the post descriptor sets");
		if (!sets) {
			return std::unexpected(sets.error());
		}
		impl->tuning_set = (*sets)[0];
		impl->target_set = (*sets)[1];
		impl->rung_sets[0] = (*sets)[2];
		impl->rung_sets[1] = (*sets)[3];
		impl->eye_sets[0] = (*sets)[4];
		impl->eye_sets[1] = (*sets)[5];
		impl->bloom_stand_in_set = (*sets)[6];
		vkutil::write_buffer_descriptor(device, impl->tuning_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
										impl->tuning_buffer.get(), 64);
		vkutil::write_image_descriptor(device, impl->target_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->target_view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->target_set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->sampler.get());
		for (std::size_t index = 0; index < 2; ++index) {
			vkutil::write_image_descriptor(device, impl->rung_sets[index], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl->rung_views[index].get(), VK_NULL_HANDLE);
			vkutil::write_image_descriptor(device, impl->rung_sets[index], 1, VK_DESCRIPTOR_TYPE_SAMPLER,
										   VK_NULL_HANDLE, impl->sampler.get());
			vkutil::write_image_descriptor(device, impl->eye_sets[index], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
										   impl->eye_views[index].get(), VK_NULL_HANDLE);
		}
		vkutil::write_image_descriptor(device, impl->bloom_stand_in_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->target_view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->bloom_stand_in_set, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->sampler.get());

		// vulkan does not promise zeroed memory. the eye's history is real data,
		// so both texels are explicitly cleared before the first frame reads one.
		VkCommandBufferBeginInfo begin{};
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (const VkResult result = vkBeginCommandBuffer(impl->command, &begin); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("beginning the post initialization", result));
		}
		for (const VmaImage& eye : impl->eyes) {
			vkutil::image_barrier(impl->command, eye.get(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
								  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
								  VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			const VkClearColorValue clear{};
			const VkImageSubresourceRange range{
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			};
			vkCmdClearColorImage(impl->command, eye.get(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
			vkutil::image_barrier(impl->command, eye.get(), VK_IMAGE_ASPECT_COLOR_BIT,
								  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								  VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
								  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
		if (const VkResult result = vkEndCommandBuffer(impl->command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("ending the post initialization", result));
		}
		if (auto submitted =
				vkutil::submit_and_wait(gpu.graphics_queue(), impl->command, "submitting the post initialization");
			!submitted) {
			return std::unexpected(submitted.error());
		}
		// NOLINTNEXTLINE(clang-analyzer-core.StackAddressEscape)
		return std::unique_ptr<PostChain>(new PostChain(std::move(impl)));
	}

	PostChain::PostChain(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }
	PostChain::~PostChain() = default;

	VkImage PostChain::target_image() const {
		return impl_->target.get();
	}
	VkImageView PostChain::target_view() const {
		return impl_->target_view.get();
	}
	std::uint32_t PostChain::width() const {
		return impl_->width;
	}
	std::uint32_t PostChain::height() const {
		return impl_->height;
	}

	void PostChain::prepare_target(VkCommandBuffer command) {
		color_reattach(command, impl_->target.get(), impl_->target_layout);
		impl_->target_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}

	core::Result<> PostChain::resolve(VkImage final_image, VkImageView final_view, const PostSettings& settings,
									  float seconds, VkImageLayout final_before) {
		Impl& impl = *impl_;
		const Gpu& gpu = *impl.gpu;
		struct Tuning {
			std::array<float, 4> curve{};
			std::array<float, 4> meter{};
			std::array<float, 4> bloom{};
			std::array<float, 4> depth{};
		};
		float moving = 1.0F;
		if (impl.adapted) {
			moving = settings.exposure_rate <= 0.0F || seconds <= 0.0F ?
						 0.0F :
						 1.0F - std::exp(-seconds * settings.exposure_rate);
		}
		const Tuning tuning{
			.curve =
				{
					static_cast<float>(settings.tonemap),
					settings.white,
					settings.exposure,
					settings.auto_exposure ? 1.0F : 0.0F,
				},
			.meter =
				{
					MIDDLE_GREY * std::exp2(settings.exposure_bias),
					std::min(settings.exposure_min, settings.exposure_max),
					settings.exposure_max,
					moving,
				},
			.bloom = {settings.bloom, settings.bloom_threshold, settings.bloom_threshold * 0.5F, 0.0F},
			.depth = {0.0F, 0.0F, 0.0F, 0.0F},
		};
		void* mapped = nullptr;
		if (const VkResult result = vmaMapMemory(gpu.allocator(), impl.tuning_buffer.allocation(), &mapped);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("mapping the post tuning buffer", result));
		}
		std::memcpy(mapped, &tuning, sizeof(tuning));
		vmaUnmapMemory(gpu.allocator(), impl.tuning_buffer.allocation());

		if (const VkResult result = vkResetCommandBuffer(impl.command, 0); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("resetting the post command buffer", result));
		}
		VkCommandBufferBeginInfo begin{};
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (const VkResult result = vkBeginCommandBuffer(impl.command, &begin); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("beginning the post chain", result));
		}
		color_readable(impl.command, impl.target.get());
		impl.target_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		color_reattach(impl.command, impl.rungs[0].get(), impl.rung_layouts[0]);
		vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.luminance.get());
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 1, 1,
								&impl.target_set, 0, nullptr);
		vkutil::full_pass(impl.command, impl.rung_views[0].get(), METER_WIDE, METER_WIDE);
		color_readable(impl.command, impl.rungs[0].get());
		impl.rung_layouts[0] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		color_reattach(impl.command, impl.rungs[1].get(), impl.rung_layouts[1]);
		vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.reduce.get());
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 1, 1,
								impl.rung_sets.data(), 0, nullptr);
		vkutil::full_pass(impl.command, impl.rung_views[1].get(), METER_SMALL, METER_SMALL);
		color_readable(impl.command, impl.rungs[1].get());
		impl.rung_layouts[1] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		const std::uint32_t before = impl.eye;
		const std::uint32_t after = 1U - before;
		color_reattach(impl.command, impl.eyes[after].get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.adapt.get());
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 0, 1,
								&impl.tuning_set, 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 1, 1,
								&impl.rung_sets[1], 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 2, 1,
								&impl.eye_sets[before], 0, nullptr);
		vkutil::full_pass(impl.command, impl.eye_views[after].get(), 1, 1);
		color_readable(impl.command, impl.eyes[after].get());
		impl.eye = after;
		impl.adapted = true;

		vkutil::image_barrier(impl.command, final_image, VK_IMAGE_ASPECT_COLOR_BIT, final_before,
							  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
							  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		vkCmdBindPipeline(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.composite.get());
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 0, 1,
								&impl.tuning_set, 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 1, 1,
								&impl.target_set, 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 2, 1,
								&impl.eye_sets[impl.eye], 0, nullptr);
		vkCmdBindDescriptorSets(impl.command, VK_PIPELINE_BIND_POINT_GRAPHICS, impl.pipeline_layout.get(), 3, 1,
								&impl.bloom_stand_in_set, 0, nullptr);
		vkutil::full_pass(impl.command, final_view, impl.width, impl.height);
		if (const VkResult result = vkEndCommandBuffer(impl.command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("ending the post chain", result));
		}
		if (auto submitted = vkutil::submit_and_wait(gpu.graphics_queue(), impl.command, "submitting the post chain");
			!submitted) {
			return std::unexpected(submitted.error());
		}
		return {};
	}

#undef COLBY_POST_TAKE

} // namespace colby::engine
