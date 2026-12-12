#pragma once

// offline-compiled SPIR-V loading. compilation belongs to cmake/slangc; this
// file only reads the sealed binary and wraps it in a shader module.

#include "core/error.hpp"

#include <filesystem>
#include <vulkan/vulkan.h>

namespace colby::engine::shader {

	/// reads a SPIR-V binary and creates its module.
	///
	/// the returned module is borrowed ownership-wise: the caller owns it and
	/// must destroy it with vkDestroyShaderModule. kept as a small helper
	/// because every render pass will need exactly these validations.
	///
	/// @param device - the device to create the module on
	/// @param path - the .spv file written by slangc
	/// @return the shader module or a graphics error
	[[nodiscard]] core::Result<VkShaderModule> create_shader_module(VkDevice device, const std::filesystem::path& path);

} // namespace colby::engine::shader
