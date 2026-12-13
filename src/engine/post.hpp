#pragma once

// the hdr target and the measured-exposure post chain drawn after the scene.

#include "core/error.hpp"
#include "engine/api.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vulkan/vulkan.h>

namespace colby::engine {

	class Gpu;

	/// the numbers a frame's post-processing is asked to use.
	struct PostSettings {
		/// which curve squeezes the picture: nought linear, one reinhard, two aces.
		std::uint32_t tonemap = 2;
		/// the value reinhard maps to white.
		float white = 4.0F;
		/// whether the exposure is measured from the picture.
		bool auto_exposure = true;
		/// the multiplier when the exposure is not measured.
		float exposure = 1.0F;
		/// stops added to a measured exposure.
		float exposure_bias = 0.0F;
		/// the smallest a measured exposure may be.
		float exposure_min = 0.05F;
		/// the largest a measured exposure may be.
		float exposure_max = 8.0F;
		/// how fast the eye adapts, in units a second.
		float exposure_rate = 2.0F;
		/// how much of the bright pass is added back; this slice runs none.
		float bloom = 0.0F;
		/// how bright a pixel has to be to bloom.
		float bloom_threshold = 1.0F;
	};

	/// the hdr target, the luminance ladder, the eye and the composite pass.
	///
	/// the object is synchronous rather than frame-in-flight: the capture harness
	/// asks for one frame at a time and every submit is waited on. the eye's one
	/// texel is persistent exactly as it is in the rust renderer.
	class COLBY_ENGINE_API PostChain {
	public:
		/// creates the target, ladder, samplers and pipelines.
		///
		/// @param gpu - the device to build against
		/// @param shader_path - the offline-compiled post shader module
		/// @param width - the picture's width in texels
		/// @param height - the picture's height in texels
		/// @param final_format - the format composite writes
		[[nodiscard]] static core::Result<std::unique_ptr<PostChain>> create(Gpu& gpu,
																			 const std::filesystem::path& shader_path,
																			 std::uint32_t width, std::uint32_t height,
																			 VkFormat final_format);

		PostChain(const PostChain&) = delete;
		PostChain(PostChain&&) = delete;
		PostChain& operator=(const PostChain&) = delete;
		PostChain& operator=(PostChain&&) = delete;
		~PostChain();

		/// the hdr image the scene pass writes.
		[[nodiscard]] VkImage target_image() const;
		/// the hdr view the scene pass writes.
		[[nodiscard]] VkImageView target_view() const;
		/// the picture's width in texels.
		[[nodiscard]] std::uint32_t width() const;
		/// the picture's height in texels.
		[[nodiscard]] std::uint32_t height() const;

		/// transitions the hdr target so a scene pass can write it.
		///
		/// @param command - a recording command buffer
		void prepare_target(VkCommandBuffer command);

		/// measures the picture, moves the eye and composites into a target.
		///
		/// the submission is made on the graphics queue and waited on before
		/// returning. the final image is left in color-attachment layout.
		///
		/// @param final_image - the image composite writes
		/// @param final_view - a view of that image in the creation format
		/// @param settings - what the world asks post-processing to do
		/// @param seconds - how long the frame was
		/// @param final_before - the layout the final image starts in
		[[nodiscard]] core::Result<> resolve(VkImage final_image, VkImageView final_view, const PostSettings& settings,
											 float seconds, VkImageLayout final_before = VK_IMAGE_LAYOUT_UNDEFINED);

		struct Impl;

	private:
		explicit PostChain(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine
