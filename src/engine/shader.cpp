#include "engine/shader.hpp"

#include "engine/vulkan_error.hpp"

#include <cstdint>
#include <fstream>
#include <ios>
#include <vector>

namespace colby::engine::shader {

	namespace {

		constexpr std::uint32_t SPIRV_MAGIC = 0x07230203;
		constexpr std::size_t WORD_BYTES = sizeof(std::uint32_t);

	} // namespace

	core::Result<VkShaderModule> create_shader_module(VkDevice device, const std::filesystem::path& path) {
		std::ifstream input(path, std::ios::binary);
		if (!input) {
			return std::unexpected(core::Error::graphics(std::format("opening shader {} failed", path.string())));
		}

		input.seekg(0, std::ios::end);
		const std::streamoff end = input.tellg();
		if (end <= 0 || static_cast<std::uint64_t>(end) % WORD_BYTES != 0) {
			return std::unexpected(
				core::Error::graphics(std::format("shader {} is not a whole number of SPIR-V words", path.string())));
		}

		std::vector<std::uint32_t> words(static_cast<std::size_t>(end) / WORD_BYTES);
		input.seekg(0, std::ios::beg);
		input.read(reinterpret_cast<char*>(words.data()), end);
		if (!input) {
			return std::unexpected(core::Error::graphics(std::format("reading shader {} failed", path.string())));
		}

		if (words.front() != SPIRV_MAGIC) {
			return std::unexpected(core::Error::graphics(std::format("shader {} is not SPIR-V", path.string())));
		}

		VkShaderModuleCreateInfo create_info{};
		create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		create_info.codeSize = static_cast<std::size_t>(end);
		create_info.pCode = words.data();

		VkShaderModule module = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateShaderModule(device, &create_info, nullptr, &module);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating a shader module", result));
		}

		return module;
	}

} // namespace colby::engine::shader
