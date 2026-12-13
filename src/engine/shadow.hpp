#pragma once

// cascaded and local shadow-map arithmetic, ported device-free from
// rust/engine/shadow.rs. the gpu atlas/pipeline lives in the same module but
// these functions deliberately know nothing about vulkan.

#include "core/abi/camera.hpp"
#include "core/error.hpp"
#include "engine/api.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vulkan/vulkan.h>

namespace colby::engine {
	class Gpu;
}

namespace colby::engine::shadow {

	inline constexpr std::uint32_t CASCADES = 4;
	inline constexpr std::uint32_t RESOLUTION = 1024;
	inline constexpr std::uint32_t LOCAL = 256;
	inline constexpr std::uint32_t LOCAL_ROW = 4;
	inline constexpr std::uint32_t LOCAL_TILES = 16;
	inline constexpr std::uint32_t LAYERS = CASCADES + 1;
	inline constexpr float DEFAULT_DISTANCE = 50.0F;
	inline constexpr float RESOLUTION_F = 1024.0F;

	/// one fitted set of cascades, ready to be handed to the gpu.
	struct Cascades {
		core::Mat4 matrices[CASCADES]{};
		float splits[CASCADES]{};
		float texels[CASCADES]{};
	};

	/// cascades that shadow nothing.
	[[nodiscard]] COLBY_ENGINE_API Cascades cascades_none();

	/// where one shadow map sits in the atlas, exactly the rust uniform layout.
	struct Tile {
		float bounds[4]{};
		float place[4]{};

		/// the whole of one layer, which is what a cascade takes.
		[[nodiscard]] static COLBY_ENGINE_API Tile layer(std::uint32_t layer);

		/// one local map's tile, along the top row first.
		[[nodiscard]] static COLBY_ENGINE_API Tile local(std::uint32_t slot);

		/// which layer of the atlas it is on.
		[[nodiscard]] COLBY_ENGINE_API std::uint32_t layer_index() const;

		/// the rectangle it covers in its layer, in texels: x, y, side.
		[[nodiscard]] COLBY_ENGINE_API std::array<std::uint32_t, 3> viewport() const;
	};
	static_assert(sizeof(Tile) == 32);

	/// where each cascade's map sits in the atlas, nearest slice first.
	[[nodiscard]] COLBY_ENGINE_API std::array<Tile, CASCADES> cascade_tiles();

	/// one frame's bump allocator over the local atlas tiles.
	class Slots {
	public:
		/// a frame's worth, holding at most so many tiles.
		[[nodiscard]] static constexpr Slots with_room(std::uint32_t room) {
			return Slots(0, room > LOCAL_TILES ? LOCAL_TILES : room);
		}

		/// takes a run of tiles if there is one.
		[[nodiscard]] constexpr std::optional<std::uint32_t> take(std::uint32_t wanted) {
			if (wanted == 0 || wanted > room_ - used_) {
				return std::nullopt;
			}
			const std::uint32_t first = used_;
			used_ += wanted;
			return first;
		}

		/// how many tiles the frame has handed out.
		[[nodiscard]] constexpr std::uint32_t used() const {
			return used_;
		}

	private:
		constexpr Slots(std::uint32_t used, std::uint32_t room): used_(used), room_(room) { }
		std::uint32_t used_ = 0;
		std::uint32_t room_ = 0;
	};

	/// the six views a point light's shadow is drawn from, in +x -x +y -y +z -z order.
	[[nodiscard]] COLBY_ENGINE_API std::array<core::Mat4, 6> faces(const core::Vec3& position, float range);

	/// the one view a cone's shadow is drawn from.
	[[nodiscard]] COLBY_ENGINE_API core::Mat4 cone(const core::Vec3& position, const core::Vec3& direction, float range,
												   float outer);

	/// how much of the world one texel of a local map covers per unit of distance.
	[[nodiscard]] COLBY_ENGINE_API float spread(float fov);

	/// spread() for one face of a point light.
	[[nodiscard]] COLBY_ENGINE_API float point_spread();

	/// spread() for a cone of a given edge.
	[[nodiscard]] COLBY_ENGINE_API float cone_spread(float outer);

	/// fits one set of cascades to a camera and a light.
	///
	/// @param camera - where the view is, and how wide
	/// @param aspect - the target's width divided by its height
	/// @param light - the direction the light travels, of any length
	/// @param distance - how far out to shadow at all
	[[nodiscard]] COLBY_ENGINE_API Cascades fit(const core::abi::Camera& camera, float aspect, const core::Vec3& light,
												float distance);

	/// the depth atlas, matrix slots, sampling group and depth-only pipelines.
	///
	/// the first four array layers are the cascades; the fifth is the local-lamp
	/// tile layer. this slice builds the static unmasked and masked pipelines for
	/// both depth-bias modes. skinned variants deliberately return no pipeline
	/// until their vertex entries are ported.
	class COLBY_ENGINE_API Maps {
	public:
		/// creates the atlas and every pipeline and descriptor the passes use.
		///
		/// @param gpu - the device to build against
		/// @param joints_layout - the frame joint-buffer layout, bound as group one
		/// @param material_layout - the scene material layout, bound as group two
		/// @param shader_path - the offline-compiled shadow shader module
		[[nodiscard]] static core::Result<std::unique_ptr<Maps>> create(Gpu& gpu, VkDescriptorSetLayout joints_layout,
																		VkDescriptorSetLayout material_layout,
																		const std::filesystem::path& shader_path);

		Maps(const Maps&) = delete;
		Maps(Maps&&) = delete;
		Maps& operator=(const Maps&) = delete;
		Maps& operator=(Maps&&) = delete;
		~Maps();

		/// the scene's group-two descriptor layout.
		[[nodiscard]] VkDescriptorSetLayout sample_layout() const;
		/// the scene's group-two descriptor set over the whole atlas.
		[[nodiscard]] VkDescriptorSet sample_set() const;
		/// the pipeline layout every depth-only pipeline shares.
		[[nodiscard]] VkPipelineLayout pipeline_layout() const;
		/// one layer's depth-attachment view, or null outside the atlas.
		[[nodiscard]] VkImageView layer(std::uint32_t layer) const;
		/// one matrix-slot descriptor set, or null outside the slots.
		[[nodiscard]] VkDescriptorSet slot(std::uint32_t slot) const;

		/// the pipeline one batch casts through.
		///
		/// @param local - whether the map is a lamp's rather than a cascade's
		/// @param masked - whether the fragment stage must apply the alpha cutout
		/// @param skinned - whether bones move the geometry; not ported in this slice
		/// @return the pipeline, or null for a combination this slice cannot draw
		[[nodiscard]] VkPipeline casting(bool local, bool masked, bool skinned) const;

		/// writes one frame's four cascade matrices into slots nought to three.
		[[nodiscard]] core::Result<> upload(const Cascades& cascades);
		/// writes one local-tile matrix into the slot after the cascades.
		[[nodiscard]] core::Result<> upload_local(std::uint32_t tile, const core::Mat4& matrix);

		/// records the atlas's transition into depth-attachment layout, once.
		void record_depth_transition(VkCommandBuffer command);
		/// records the atlas's transition into shader-read layout, once.
		void record_sample_transition(VkCommandBuffer command);

		struct Impl;

	private:
		explicit Maps(std::unique_ptr<Impl> impl);
		std::unique_ptr<Impl> impl_;
	};

} // namespace colby::engine::shadow
