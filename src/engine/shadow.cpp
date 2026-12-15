#include "engine/shadow.hpp"

#include "engine/gpu.hpp"
#include "engine/shader.hpp"
#include "engine/vma_raii.hpp"
#include "engine/vulkan_util.hpp"

#include <vk_mem_alloc.h>

#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace colby::engine::shadow {
	namespace {
		using core::Mat4;
		using core::Vec3;
		using core::Vec4;

		constexpr float LAMBDA = 0.7F;
		constexpr float CASTER_REACH = 50.0F;
		constexpr float CASCADES_F = 4.0F;
		constexpr float LOCAL_F = 256.0F;
		constexpr float CONE_CEILING = 2.6179939F;
		constexpr float LOCAL_NEAR = 0.01F;
		constexpr float PI_HALF = 1.57079632679489661923F;

		[[nodiscard]] float whole(std::uint32_t value) {
			return static_cast<float>(value <= 255 ? static_cast<std::uint8_t>(value) : static_cast<std::uint8_t>(0));
		}

		/// glam's column-accumulating matrix-vector multiplication.
		[[nodiscard]] Vec4 multiply_vec4(const Mat4& matrix, const Vec4& vector) {
			Vec4 held = matrix[0] * vector.x;
			held = held + matrix[1] * vector.y;
			held = held + matrix[2] * vector.z;
			held = held + matrix[3] * vector.w;
			return held;
		}

		/// glam's matrix multiplication: every column of the right side through the left.
		[[nodiscard]] Mat4 multiply_mat4(const Mat4& left, const Mat4& right) {
			return {multiply_vec4(left, right[0]), multiply_vec4(left, right[1]), multiply_vec4(left, right[2]),
					multiply_vec4(left, right[3])};
		}

		/// glam's right-handed directx-style perspective: zero-to-one depth, y up.
		[[nodiscard]] Mat4 perspective(float fov, float aspect, float near, float far) {
			const float half_fov = 0.5F * fov;
			const float sine = std::sin(half_fov);
			const float cosine = std::cos(half_fov);
			const float height = cosine / sine;
			const float xx = height / aspect;
			const float inverse_range = 1.0F / (far - near);
			const float zz = -far * inverse_range;
			const float tz = (-near * far) * inverse_range;
			return {Vec4(xx, 0.0F, 0.0F, 0.0F), Vec4(0.0F, height, 0.0F, 0.0F), Vec4(0.0F, 0.0F, zz, -1.0F),
					Vec4(0.0F, 0.0F, tz, 0.0F)};
		}

		/// glam's right-handed directx-style orthographic projection.
		[[nodiscard]] Mat4 orthographic(float left, float right, float bottom, float top, float near, float far) {
			const float width_inverse = 1.0F / (right - left);
			const float height_inverse = 1.0F / (top - bottom);
			const float depth_inverse = 1.0F / (far - near);
			const float xx = width_inverse + width_inverse;
			const float yy = height_inverse + height_inverse;
			const float zz = -depth_inverse;
			const float tx = -(left + right) * width_inverse;
			const float ty = -(top + bottom) * height_inverse;
			const float tz = -near * depth_inverse;
			return {Vec4(xx, 0.0F, 0.0F, 0.0F), Vec4(0.0F, yy, 0.0F, 0.0F), Vec4(0.0F, 0.0F, zz, 0.0F),
					Vec4(tx, ty, tz, 1.0F)};
		}

		/// glam's right-handed look-at matrix. direction is normalized inside,
		/// exactly as look_at_mat4 does before calling look_to_mat4.
		[[nodiscard]] Mat4 look_at(const Vec3& eye, const Vec3& center, const Vec3& up) {
			const Vec3 forward = core::detail::glam_normalized(center - eye);
			const Vec3 side = core::detail::glam_normalized(core::detail::glam_cross(forward, up));
			const Vec3 upward = core::detail::glam_cross(side, forward);
			return {Vec4(side.x, upward.x, -forward.x, 0.0F), Vec4(side.y, upward.y, -forward.y, 0.0F),
					Vec4(side.z, upward.z, -forward.z, 0.0F),
					Vec4(-core::detail::glam_dot(eye, side), -core::detail::glam_dot(eye, upward),
						 core::detail::glam_dot(eye, forward), 1.0F)};
		}

		/// glam Mat4::project_point3, including its division association.
		[[nodiscard]] Vec3 project_point3(const Mat4& matrix, const Vec3& point) {
			Vec4 held = matrix[0] * point.x;
			held = matrix[1] * point.y + held;
			held = matrix[2] * point.z + held;
			held = matrix[3] + held;
			held = held / held.w;
			return {held.x, held.y, held.z};
		}

		/// pins a cascade's texel grid to the world rather than to the camera.
		[[nodiscard]] Mat4 snap(Mat4 matrix) {
			const float half = RESOLUTION_F * 0.5F;
			const Vec3 landed = project_point3(matrix, Vec3(0.0F)) * half;
			if (!core::detail::glam_is_finite(landed)) {
				return matrix;
			}
			const Vec3 offset =
				(Vec3(std::round(landed.x), std::round(landed.y), std::round(landed.z)) - landed) / half;
			matrix[3].x += offset.x;
			matrix[3].y += offset.y;
			return matrix;
		}

		/// where one cut falls, blending an even split with an even ratio.
		[[nodiscard]] float split_at(float near, float far, std::uint32_t index) {
			const float step = whole(index);
			const float fraction = step / CASCADES_F;
			const float logarithmic = near * std::pow(far / near, fraction);
			const float uniform = std::fma(far - near, fraction, near);
			return std::fma(1.0F - LAMBDA, uniform, LAMBDA * logarithmic);
		}

		/// the smallest sphere holding one slice of the view.
		[[nodiscard]] std::pair<Vec3, float> enclose(const core::abi::Camera& camera, float aspect, float near,
													 float far) {
			const Vec3 forward =
				core::detail::glam_normalize_or(camera.target - camera.position, Vec3(0.0F, 0.0F, -1.0F));
			const float held_aspect = core::detail::rust_max(aspect, 0.001F);
			const float spread = std::tan(core::detail::rust_clamp(camera.fov_y, 0.1F, 3.0F) * 0.5F) *
								 std::sqrt(std::fma(held_aspect, held_aspect, 1.0F));
			const float squared = spread * spread;
			const float depth = core::detail::rust_min((far + near) * (1.0F + squared) * 0.5F, far);
			const float radius =
				core::detail::rust_max(std::hypot(far - depth, far * spread), std::hypot(depth - near, near * spread));
			const Vec3 center(core::detail::rust_mul_add(forward.x, depth, camera.position.x),
							  core::detail::rust_mul_add(forward.y, depth, camera.position.y),
							  core::detail::rust_mul_add(forward.z, depth, camera.position.z));
			return {center, core::detail::rust_max(radius, 0.001F)};
		}

		/// the matrix taking the world into one cascade's clip space.
		[[nodiscard]] Mat4 look(const Vec3& center, float extent, const Vec3& direction) {
			const float back = extent + CASTER_REACH;
			const Vec3 up = std::abs(direction.y) > 0.99F ? Vec3(0.0F, 0.0F, 1.0F) : Vec3(0.0F, 1.0F, 0.0F);
			const Mat4 view = look_at(center - direction * back, center, up);
			const Mat4 projection = orthographic(-extent, extent, -extent, extent, 0.0F, back + extent);
			return snap(multiply_mat4(projection, view));
		}

		[[nodiscard]] float cone_fov(float outer) {
			return core::detail::rust_clamp(outer * 2.0F, 0.01F, CONE_CEILING);
		}

		[[nodiscard]] Mat4 local_projection(float fov, float range) {
			const float far = core::detail::rust_max(range, 0.02F);
			const float near = core::detail::rust_clamp(far * LOCAL_NEAR, 0.01F, far * 0.5F);
			return perspective(fov, 1.0F, near, far);
		}
	} // namespace

	Cascades cascades_none() {
		return {};
	}

	Tile Tile::layer(std::uint32_t layer) {
		Tile out;
		out.bounds[0] = 0.0F;
		out.bounds[1] = 0.0F;
		out.bounds[2] = 1.0F;
		out.bounds[3] = 1.0F;
		out.place[0] = 0.0F;
		out.place[1] = 0.0F;
		out.place[2] = 1.0F;
		out.place[3] = whole(layer);
		return out;
	}

	Tile Tile::local(std::uint32_t slot) {
		const float across = whole(slot % LOCAL_ROW);
		const float down = whole((slot / LOCAL_ROW) % LOCAL_ROW);
		const float side = LOCAL_F / RESOLUTION_F;
		const float origin_u = across * side;
		const float origin_v = down * side;
		const float inset = 0.5F / RESOLUTION_F;
		Tile out;
		out.bounds[0] = origin_u + inset;
		out.bounds[1] = origin_v + inset;
		out.bounds[2] = (origin_u + side) - inset;
		out.bounds[3] = (origin_v + side) - inset;
		out.place[0] = origin_u;
		out.place[1] = origin_v;
		out.place[2] = side;
		out.place[3] = whole(CASCADES);
		return out;
	}

	std::uint32_t Tile::layer_index() const {
		return static_cast<std::uint32_t>(core::detail::rust_max(place[3], 0.0F));
	}

	std::array<std::uint32_t, 3> Tile::viewport() const {
		const float side = core::detail::rust_max(std::round(place[2] * RESOLUTION_F), 1.0F);
		return {
			static_cast<std::uint32_t>(std::round(place[0] * RESOLUTION_F)),
			static_cast<std::uint32_t>(std::round(place[1] * RESOLUTION_F)),
			static_cast<std::uint32_t>(side),
		};
	}

	std::array<Tile, CASCADES> cascade_tiles() {
		std::array<Tile, CASCADES> out{};
		for (std::uint32_t slice = 0; slice < CASCADES; ++slice) {
			out[slice] = Tile::layer(slice);
		}
		return out;
	}

	std::array<core::Mat4, 6> faces(const core::Vec3& position, float range) {
		const std::array axes{
			Vec3(1.0F, 0.0F, 0.0F),	 Vec3(-1.0F, 0.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F),
			Vec3(0.0F, -1.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F),  Vec3(0.0F, 0.0F, -1.0F),
		};
		const std::array ups{
			Vec3(0.0F, 1.0F, 0.0F),	 Vec3(0.0F, 1.0F, 0.0F), Vec3(0.0F, 0.0F, 1.0F),
			Vec3(0.0F, 0.0F, -1.0F), Vec3(0.0F, 1.0F, 0.0F), Vec3(0.0F, 1.0F, 0.0F),
		};
		const Mat4 projection = local_projection(PI_HALF, range);
		std::array<core::Mat4, 6> out{};
		for (std::size_t face = 0; face < out.size(); ++face) {
			out[face] = multiply_mat4(projection, look_at(position, position + axes[face], ups[face]));
		}
		return out;
	}

	core::Mat4 cone(const core::Vec3& position, const core::Vec3& direction, float range, float outer) {
		const Vec3 along = core::detail::glam_normalize_or(direction, Vec3(0.0F, 0.0F, -1.0F));
		const Vec3 up = std::abs(along.y) > 0.99F ? Vec3(0.0F, 0.0F, 1.0F) : Vec3(0.0F, 1.0F, 0.0F);
		return multiply_mat4(local_projection(cone_fov(outer), range), look_at(position, position + along, up));
	}

	float spread(float fov) {
		return (2.0F * std::tan(fov * 0.5F)) / LOCAL_F;
	}

	float point_spread() {
		return spread(PI_HALF);
	}

	float cone_spread(float outer) {
		return spread(cone_fov(outer));
	}

	Cascades fit(const core::abi::Camera& camera, float aspect, const core::Vec3& light, float distance) {
		const float near = core::detail::rust_max(camera.near, 0.001F);
		const float limited = core::detail::rust_clamp(distance, 1.0F, 500.0F);
		const float far =
			core::detail::rust_clamp(limited, near + 0.01F, core::detail::rust_max(camera.far, near + 0.02F));
		const Vec3 direction = core::detail::glam_normalize_or(light, Vec3(0.0F, -1.0F, 0.0F));
		Cascades out = cascades_none();
		float start = near;
		for (std::uint32_t slice = 0; slice < CASCADES; ++slice) {
			const float end = split_at(near, far, slice + 1);
			const auto [center, radius] = enclose(camera, aspect, start, end);
			const float texel = (2.0F * radius) / RESOLUTION_F;
			const float extent = radius + texel;
			out.matrices[slice] = look(center, extent, direction);
			out.splits[slice] = end;
			out.texels[slice] = (2.0F * extent) / RESOLUTION_F;
			start = end;
		}
		return out;
	}

	namespace {
		constexpr std::uint32_t SLOT_COUNT = CASCADES + LOCAL_TILES;
		constexpr VkDeviceSize SLOT_BYTES = 256;
		constexpr std::uint32_t PIPELINE_COUNT = 8;
		constexpr VkDeviceSize MATRIX_BYTES = 64;

		/// one matrix in the column-major byte order glam writes.
		[[nodiscard]] std::array<float, 16> matrix_columns(const Mat4& matrix) {
			std::array<float, 16> out{};
			for (std::size_t column = 0; column < 4; ++column) {
				for (std::size_t row = 0; row < 4; ++row) {
					out[(column * 4) + row] = matrix[static_cast<int>(column)][static_cast<int>(row)];
				}
			}
			return out;
		}

		/// moves one created owner into its field or carries the failure unchanged.
		template <class T>
		[[nodiscard]] core::Result<> take_created(T& field, core::Result<T> created) {
			if (!created) {
				return std::unexpected(std::move(created.error()));
			}
			field = std::move(*created);
			return {};
		}

		/// one array layer as a depth attachment.
		[[nodiscard]] core::Result<detail::UniqueHandle<VkImageView>> layer_view(VkDevice device, VkImage image,
																				 std::uint32_t layer) {
			VkImageViewCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
			info.image = image;
			info.viewType = VK_IMAGE_VIEW_TYPE_2D;
			info.format = VK_FORMAT_D32_SFLOAT;
			info.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = layer,
				.layerCount = 1,
			};
			VkImageView held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateImageView(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a shadow layer view", result));
			}
			return detail::UniqueHandle<VkImageView>(
				held, [device](VkImageView image_view) { vkDestroyImageView(device, image_view, nullptr); });
		}

		/// the comparison sampler exactly as wgpu's vulkan backend spells it.
		///
		/// wgpu maps CompareFunction::LessEqual directly to VK_COMPARE_OP_LESS_OR_EQUAL.
		/// in both apis the reference depth is the comparison's left operand and the
		/// texel depth is its right operand, so a fragment at or nearer than the
		/// depth the light wrote passes as lit.
		[[nodiscard]] core::Result<detail::UniqueHandle<VkSampler>> comparison_sampler(VkDevice device) {
			VkSamplerCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			info.magFilter = VK_FILTER_LINEAR;
			info.minFilter = VK_FILTER_LINEAR;
			info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
			info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.compareEnable = VK_TRUE;
			info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
			info.minLod = 0.0F;
			info.maxLod = 32.0F;
			VkSampler held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateSampler(device, &info, nullptr, &held); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the shadow comparison sampler", result));
			}
			return vkutil::device_handle<VkSampler, vkDestroySampler>(device, held);
		}

		/// one static depth-only pipeline, biased for a cascade or unbiased for a lamp.
		[[nodiscard]] core::Result<detail::UniqueHandle<VkPipeline>> depth_pipeline(VkDevice device,
																					VkPipelineLayout layout,
																					VkShaderModule shader, bool local,
																					bool masked, bool skinned = false) {
			const auto& static_layout = vkutil::static_mesh_vertex_input();
			const auto& skinned_layout = vkutil::skinned_mesh_vertex_input();
			const VkVertexInputBindingDescription* bindings =
				skinned ? skinned_layout.bindings.data() : static_layout.bindings.data();
			const auto binding_count =
				static_cast<std::uint32_t>(skinned ? skinned_layout.bindings.size() : static_layout.bindings.size());
			const auto attribute_count = skinned ? skinned_layout.attributes.size() : static_layout.attributes.size();
			const VkVertexInputAttributeDescription* attribute_source =
				skinned ? skinned_layout.attributes.data() : static_layout.attributes.data();
			std::vector<VkVertexInputAttributeDescription> attributes;
			for (std::size_t at = 0; at < attribute_count; ++at) {
				const VkVertexInputAttributeDescription& attribute = attribute_source[at];
				const bool model = attribute.location >= 4 && attribute.location <= 7;
				const bool bones = attribute.location == 11 || attribute.location == 12 || attribute.location == 13;
				const bool shared = attribute.location == 0 || model || (skinned && bones);
				const bool cutout = attribute.location == 2 || attribute.location == 9 || attribute.location == 14;
				if (shared || (masked && cutout)) {
					attributes.push_back(attribute);
				}
			}
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
			stages[0].module = shader;
			const char* vertex_entry = "vertex_main";
			if (skinned) {
				vertex_entry = masked ? "vertex_masked_skinned" : "vertex_skinned";
			} else if (masked) {
				vertex_entry = "vertex_masked";
			}
			stages[0].pName = vertex_entry;
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			stages[1].module = shader;
			stages[1].pName = "fragment_masked";
			VkPipelineVertexInputStateCreateInfo vertex_input{};
			vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			vertex_input.vertexBindingDescriptionCount = binding_count;
			vertex_input.pVertexBindingDescriptions = bindings;
			vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
			vertex_input.pVertexAttributeDescriptions = attributes.data();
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
			if (!local) {
				raster.depthBiasEnable = VK_TRUE;
				raster.depthBiasConstantFactor = 4.0F;
				raster.depthBiasSlopeFactor = 2.5F;
				raster.depthBiasClamp = 0.0F;
			}
			// NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization)
			VkPipelineMultisampleStateCreateInfo multisample{};
			multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo depth{};
			depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			depth.depthTestEnable = VK_TRUE;
			depth.depthWriteEnable = VK_TRUE;
			depth.depthCompareOp = VK_COMPARE_OP_LESS;
			VkPipelineColorBlendStateCreateInfo blending{};
			blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			const std::array dynamic{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
			VkPipelineDynamicStateCreateInfo dynamic_state{};
			dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dynamic_state.dynamicStateCount = static_cast<std::uint32_t>(dynamic.size());
			dynamic_state.pDynamicStates = dynamic.data();
			VkPipelineRenderingCreateInfo rendering{};
			rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendering.colorAttachmentCount = 0;
			rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
			VkGraphicsPipelineCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			info.pNext = &rendering;
			info.stageCount = masked ? 2U : 1U;
			info.pStages = stages.data();
			info.pVertexInputState = &vertex_input;
			info.pInputAssemblyState = &assembly;
			info.pViewportState = &viewport;
			info.pRasterizationState = &raster;
			info.pMultisampleState = &multisample;
			info.pDepthStencilState = &depth;
			info.pColorBlendState = &blending;
			info.pDynamicState = &dynamic_state;
			info.layout = layout;
			VkPipeline held = VK_NULL_HANDLE;
			if (const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &held);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating a shadow pipeline", result));
			}
			return vkutil::device_handle<VkPipeline, vkDestroyPipeline>(device, held);
		}
	} // namespace

	struct Maps::Impl {
		Gpu* gpu = nullptr;
		VmaImage atlas;
		std::vector<detail::UniqueHandle<VkImageView>> layers;
		detail::UniqueHandle<VkImageView> sample_view;
		detail::UniqueHandle<VkSampler> sampler;
		VmaBuffer uniforms;
		detail::UniqueHandle<VkDescriptorSetLayout> matrix_layout;
		detail::UniqueHandle<VkDescriptorSetLayout> sampling_layout;
		detail::UniqueHandle<VkDescriptorPool> descriptor_pool;
		std::vector<VkDescriptorSet> slots;
		VkDescriptorSet sampled = VK_NULL_HANDLE;
		detail::UniqueHandle<VkShaderModule> shader;
		detail::UniqueHandle<VkPipelineLayout> layout;
		std::array<detail::UniqueHandle<VkPipeline>, PIPELINE_COUNT> pipelines;
		VkImageLayout atlas_layout = VK_IMAGE_LAYOUT_UNDEFINED;
	};

	core::Result<std::unique_ptr<Maps>> Maps::create(Gpu& gpu, VkDescriptorSetLayout joints_layout,
													 VkDescriptorSetLayout material_layout,
													 const std::filesystem::path& shader_path) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		VkDevice device = gpu.device();

		if (auto taken = take_created(
				impl->matrix_layout,
				vkutil::descriptor_layout(
					device, {vkutil::binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)},
					"creating the shadow matrix descriptor layout"));
			!taken) {
			return std::unexpected(taken.error());
		}
		if (auto taken =
				take_created(impl->sampling_layout,
							 vkutil::descriptor_layout(
								 device,
								 {
									 vkutil::binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT),
									 vkutil::binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
								 },
								 "creating the shadow sampling descriptor layout"));
			!taken) {
			return std::unexpected(taken.error());
		}
		if (auto taken = take_created(
				impl->atlas,
				vma_detail::image(gpu.allocator(), RESOLUTION, RESOLUTION, VK_FORMAT_D32_SFLOAT,
								  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) |
									  static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT),
								  "creating the shadow atlas", 1, LAYERS));
			!taken) {
			return std::unexpected(taken.error());
		}
		for (std::uint32_t layer = 0; layer < LAYERS; ++layer) {
			auto view = layer_view(device, impl->atlas.get(), layer);
			if (!view) {
				return std::unexpected(view.error());
			}
			impl->layers.push_back(std::move(*view));
		}
		if (auto taken = take_created(
				impl->sample_view, vma_detail::view(device, impl->atlas.get(), VK_FORMAT_D32_SFLOAT,
													VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, LAYERS));
			!taken) {
			return std::unexpected(taken.error());
		}
		if (auto taken = take_created(impl->sampler, comparison_sampler(device)); !taken) {
			return std::unexpected(taken.error());
		}
		const std::vector<std::uint8_t> zeros(static_cast<std::size_t>(SLOT_BYTES * SLOT_COUNT), 0);
		if (auto taken = take_created(impl->uniforms, vma_detail::buffer(gpu.allocator(), zeros.data(), zeros.size(),
																		 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
																		 "creating the shadow matrix uniforms"));
			!taken) {
			return std::unexpected(taken.error());
		}

		auto loaded = shader::create_shader_module(device, shader_path);
		if (!loaded) {
			return std::unexpected(loaded.error());
		}
		impl->shader = vkutil::device_handle<VkShaderModule, vkDestroyShaderModule>(device, *loaded);
		const std::array shadow_set_layouts{impl->matrix_layout.get(), joints_layout, material_layout};
		VkPipelineLayoutCreateInfo pipeline_layout{};
		pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipeline_layout.setLayoutCount = static_cast<std::uint32_t>(shadow_set_layouts.size());
		pipeline_layout.pSetLayouts = shadow_set_layouts.data();
		VkPipelineLayout held_layout = VK_NULL_HANDLE;
		if (const VkResult result = vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &held_layout);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the shadow pipeline layout", result));
		}
		impl->layout = vkutil::device_handle<VkPipelineLayout, vkDestroyPipelineLayout>(device, held_layout);
		for (std::uint32_t local = 0; local <= 1; ++local) {
			for (std::uint32_t masked = 0; masked <= 1; ++masked) {
				for (std::uint32_t skinned = 0; skinned <= 1; ++skinned) {
					const auto index =
						(static_cast<std::size_t>(local) * 4U) + (static_cast<std::size_t>(masked) * 2U) + skinned;
					auto pipeline =
						depth_pipeline(device, impl->layout.get(), *loaded, local != 0, masked != 0, skinned != 0);
					if (!pipeline) {
						return std::unexpected(pipeline.error());
					}
					impl->pipelines[index] = std::move(*pipeline);
				}
			}
		}

		const std::array pool_sizes{
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = SLOT_COUNT},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1},
			VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 1},
		};
		VkDescriptorPoolCreateInfo pool_info{};
		pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
		pool_info.maxSets = SLOT_COUNT + 1;
		pool_info.poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size());
		pool_info.pPoolSizes = pool_sizes.data();
		VkDescriptorPool held_pool = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateDescriptorPool(device, &pool_info, nullptr, &held_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the shadow descriptor pool", result));
		}
		impl->descriptor_pool = vkutil::device_handle<VkDescriptorPool, vkDestroyDescriptorPool>(device, held_pool);
		std::vector<VkDescriptorSetLayout> wanted(SLOT_COUNT, impl->matrix_layout.get());
		wanted.push_back(impl->sampling_layout.get());
		auto sets = vkutil::descriptor_sets(device, impl->descriptor_pool.get(), wanted,
											"allocating the shadow descriptor sets");
		if (!sets) {
			return std::unexpected(sets.error());
		}
		impl->slots.assign(sets->begin(), sets->begin() + SLOT_COUNT);
		impl->sampled = (*sets)[SLOT_COUNT];
		for (std::uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
			VkDescriptorBufferInfo bytes{};
			bytes.buffer = impl->uniforms.get();
			bytes.offset = SLOT_BYTES * slot;
			bytes.range = MATRIX_BYTES;
			VkWriteDescriptorSet write{};
			write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			write.dstSet = impl->slots[slot];
			write.dstBinding = 0;
			write.descriptorCount = 1;
			write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			write.pBufferInfo = &bytes;
			vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
		}
		vkutil::write_image_descriptor(device, impl->sampled, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
									   impl->sample_view.get(), VK_NULL_HANDLE);
		vkutil::write_image_descriptor(device, impl->sampled, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
									   impl->sampler.get());

		return std::unique_ptr<Maps>(new Maps(std::move(impl)));
	}

	Maps::Maps(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }
	Maps::~Maps() = default;

	VkDescriptorSetLayout Maps::sample_layout() const {
		return impl_->sampling_layout.get();
	}

	VkDescriptorSet Maps::sample_set() const {
		return impl_->sampled;
	}

	VkPipelineLayout Maps::pipeline_layout() const {
		return impl_->layout.get();
	}

	VkImageView Maps::layer(std::uint32_t layer) const {
		if (layer >= impl_->layers.size()) {
			return VK_NULL_HANDLE;
		}
		return impl_->layers[layer].get();
	}

	VkDescriptorSet Maps::slot(std::uint32_t slot) const {
		if (slot >= impl_->slots.size()) {
			return VK_NULL_HANDLE;
		}
		return impl_->slots[slot];
	}

	VkPipeline Maps::casting(bool local, bool masked, bool skinned) const {
		const auto index = static_cast<std::size_t>(local ? 4U : 0U) + static_cast<std::size_t>(masked ? 2U : 0U) +
						   static_cast<std::size_t>(skinned ? 1U : 0U);
		return impl_->pipelines[index].get();
	}

	namespace {
		[[nodiscard]] core::Result<> write_matrix(VmaAllocator allocator, const VmaBuffer& uniforms, std::uint32_t slot,
												  const Mat4& matrix) {
			if (slot >= SLOT_COUNT) {
				return {};
			}
			const auto bytes = matrix_columns(matrix);
			void* mapped = nullptr;
			if (const VkResult result = vmaMapMemory(allocator, uniforms.allocation(), &mapped); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("mapping the shadow matrix uniforms", result));
			}
			std::memcpy(static_cast<std::uint8_t*>(mapped) + (SLOT_BYTES * slot), bytes.data(),
						bytes.size() * sizeof(float));
			vmaUnmapMemory(allocator, uniforms.allocation());
			return {};
		}
	} // namespace

	core::Result<> Maps::upload(const Cascades& cascades) {
		for (std::uint32_t slice = 0; slice < CASCADES; ++slice) {
			if (auto written = write_matrix(impl_->gpu->allocator(), impl_->uniforms, slice, cascades.matrices[slice]);
				!written) {
				return std::unexpected(written.error());
			}
		}
		return {};
	}

	core::Result<> Maps::upload_local(std::uint32_t tile, const core::Mat4& matrix) {
		return write_matrix(impl_->gpu->allocator(), impl_->uniforms, CASCADES + tile, matrix);
	}

	void Maps::record_depth_transition(VkCommandBuffer command) {
		Impl& impl = *impl_;
		if (impl.atlas_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
			return;
		}
		const bool first = impl.atlas_layout == VK_IMAGE_LAYOUT_UNDEFINED;
		const VkPipelineStageFlags2 source_stage =
			first ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		const VkAccessFlags2 source_access = first ? 0U : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		vkutil::image_barrier(command, impl.atlas.get(), VK_IMAGE_ASPECT_DEPTH_BIT, impl.atlas_layout,
							  VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, source_stage, source_access,
							  VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
							  static_cast<VkAccessFlags2>(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT) |
								  static_cast<VkAccessFlags2>(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
							  1, LAYERS);
		impl.atlas_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	}

	void Maps::record_sample_transition(VkCommandBuffer command) {
		Impl& impl = *impl_;
		if (impl.atlas_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
			return;
		}
		const bool first = impl.atlas_layout == VK_IMAGE_LAYOUT_UNDEFINED;
		const VkPipelineStageFlags2 source_stage =
			first ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		const VkAccessFlags2 source_access =
			first ? 0U :
					static_cast<VkAccessFlags2>(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT) |
						static_cast<VkAccessFlags2>(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		vkutil::image_barrier(command, impl.atlas.get(), VK_IMAGE_ASPECT_DEPTH_BIT, impl.atlas_layout,
							  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, source_stage, source_access,
							  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, LAYERS);
		impl.atlas_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}

} // namespace colby::engine::shadow
