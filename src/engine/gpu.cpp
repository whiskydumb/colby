#include "engine/gpu.hpp"

#include "core/defer.hpp"
#include "core/log.hpp"
#include "engine/vulkan_error.hpp"
#include "engine/vulkan_handle.hpp"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <vector>
#include <vk_mem_alloc.h>

namespace colby::engine {

	namespace {

#ifndef NDEBUG
		constexpr bool VALIDATE = true;
#else
		constexpr bool VALIDATE = false;
#endif

		constexpr const char* VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";

		std::atomic_uint64_t& validation_problem_count() {
			static std::atomic_uint64_t count{0};
			return count;
		}

		VKAPI_ATTR VkBool32 VKAPI_CALL validation_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
														   VkDebugUtilsMessageTypeFlagsEXT type,
														   const VkDebugUtilsMessengerCallbackDataEXT* data,
														   void* user_data) {
			static_cast<void>(type);
			static_cast<void>(user_data);

			const auto severity_bits = static_cast<std::uint32_t>(severity);
			constexpr auto warning_bit = static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT);
			constexpr auto error_bit = static_cast<std::uint32_t>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT);
			const bool problem = (severity_bits & (warning_bit | error_bit)) != 0;
			if (problem) {
				validation_problem_count().fetch_add(1, std::memory_order_relaxed);
			}

			try {
				const std::string_view text =
					data != nullptr && data->pMessage != nullptr ? data->pMessage : "empty validation message";

				if ((severity_bits & error_bit) != 0) {
					COLBY_ERROR(std::format("vulkan validation error: {}", text));
				} else if ((severity_bits & warning_bit) != 0) {
					COLBY_WARN(std::format("vulkan validation warning: {}", text));
				} else {
					COLBY_DEBUG(std::format("vulkan validation: {}", text));
				}
			} catch (...) {
				// a vulkan callback must never let an exception escape through the loader.
				std::fputs("vulkan validation logging failed\n", stderr);
			}

			return VK_FALSE;
		}

		[[nodiscard]] core::Error sdl_error(std::string_view action) {
			return core::Error::graphics(std::format("{}: {}", action, SDL_GetError()));
		}

		[[nodiscard]] bool has_name(const std::vector<VkExtensionProperties>& properties, std::string_view wanted) {
			return std::ranges::any_of(properties, [&](const VkExtensionProperties& property) {
				return wanted == std::string_view(static_cast<const char*>(property.extensionName));
			});
		}

		[[nodiscard]] bool has_name(const std::vector<VkLayerProperties>& properties, std::string_view wanted) {
			return std::ranges::any_of(properties, [&](const VkLayerProperties& property) {
				return wanted == std::string_view(static_cast<const char*>(property.layerName));
			});
		}

		[[nodiscard]] std::string_view device_type_name(VkPhysicalDeviceType type) {
			switch (type) {
			case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
				return "integrated gpu";
			case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
				return "discrete gpu";
			case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
				return "virtual gpu";
			case VK_PHYSICAL_DEVICE_TYPE_CPU:
				return "cpu";
			case VK_PHYSICAL_DEVICE_TYPE_OTHER:
				return "other";
			case VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM:
				return "unknown";
			}

			return "unknown";
		}

		[[nodiscard]] int device_type_score(VkPhysicalDeviceType type) {
			switch (type) {
			case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
				return 10000;
			case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
				return 5000;
			case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
				return 1000;
			case VK_PHYSICAL_DEVICE_TYPE_CPU:
				return 100;
			case VK_PHYSICAL_DEVICE_TYPE_OTHER:
			case VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM:
				return 0;
			}

			return 0;
		}

		struct DeviceChoice {
			VkPhysicalDevice device = VK_NULL_HANDLE;
			std::uint32_t graphics_family = UINT32_MAX;
			std::uint32_t present_family = UINT32_MAX;
			VkPhysicalDeviceProperties properties{};
			int score = -1;
		};

		[[nodiscard]] bool surface_has_output(VkPhysicalDevice device, VkSurfaceKHR surface) {
			if (surface == VK_NULL_HANDLE) {
				return true;
			}

			std::uint32_t format_count = 0;
			if (vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &format_count, nullptr) != VK_SUCCESS ||
				format_count == 0) {
				return false;
			}

			std::uint32_t present_mode_count = 0;
			return vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &present_mode_count, nullptr) ==
					   VK_SUCCESS &&
				   present_mode_count != 0;
		}

		/// chooses the adapter once, preferring discrete hardware and a unified queue.
		[[nodiscard]] core::Result<DeviceChoice> select_device(VkInstance instance, VkSurfaceKHR surface) {
			std::uint32_t count = 0;
			if (const VkResult result = vkEnumeratePhysicalDevices(instance, &count, nullptr); result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("enumerating physical devices", result));
			}

			if (count == 0) {
				return std::unexpected(core::Error::graphics("no vulkan physical devices are available"));
			}

			std::vector<VkPhysicalDevice> devices(count);
			if (const VkResult result = vkEnumeratePhysicalDevices(instance, &count, devices.data());
				result != VK_SUCCESS && result != VK_INCOMPLETE) {
				return std::unexpected(detail::vk_error("enumerating physical devices", result));
			}
			devices.resize(count);

			DeviceChoice best;
			for (VkPhysicalDevice device : devices) {
				VkPhysicalDeviceProperties properties{};
				vkGetPhysicalDeviceProperties(device, &properties);
				if (properties.apiVersion < VK_API_VERSION_1_3) {
					continue;
				}

				std::uint32_t extension_count = 0;
				if (vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, nullptr) != VK_SUCCESS) {
					continue;
				}

				std::vector<VkExtensionProperties> extensions(extension_count);
				if (vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, extensions.data()) !=
					VK_SUCCESS) {
					continue;
				}

				if (!has_name(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
					continue;
				}

				VkPhysicalDeviceVulkan13Features vulkan13{};
				vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
				VkPhysicalDeviceFeatures2 features{};
				features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
				features.pNext = &vulkan13;
				vkGetPhysicalDeviceFeatures2(device, &features);
				if (vulkan13.dynamicRendering == VK_FALSE || vulkan13.synchronization2 == VK_FALSE) {
					continue;
				}

				std::uint32_t family_count = 0;
				vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, nullptr);
				std::vector<VkQueueFamilyProperties> families(family_count);
				vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, families.data());

				std::uint32_t graphics = UINT32_MAX;
				std::uint32_t present = UINT32_MAX;
				std::uint32_t unified = UINT32_MAX;

				for (std::uint32_t family = 0; family < family_count; ++family) {
					const bool draws =
						(families[family].queueFlags & static_cast<VkQueueFlags>(VK_QUEUE_GRAPHICS_BIT)) != 0;
					if (!draws) {
						continue;
					}

					if (graphics == UINT32_MAX) {
						graphics = family;
					}

					bool presents = surface == VK_NULL_HANDLE;
					if (surface != VK_NULL_HANDLE) {
						VkBool32 supported = VK_FALSE;
						if (vkGetPhysicalDeviceSurfaceSupportKHR(device, family, surface, &supported) == VK_SUCCESS) {
							presents = supported == VK_TRUE;
						}
					}

					if (presents && present == UINT32_MAX) {
						present = family;
					}
					if (presents && unified == UINT32_MAX) {
						unified = family;
					}
				}

				if (graphics == UINT32_MAX || present == UINT32_MAX || !surface_has_output(device, surface)) {
					continue;
				}

				DeviceChoice choice{
					.device = device,
					.graphics_family = unified != UINT32_MAX ? unified : graphics,
					.present_family = unified != UINT32_MAX ? unified : present,
					.properties = properties,
					.score = device_type_score(properties.deviceType),
				};
				if (unified != UINT32_MAX) {
					choice.score += 100;
				}

				if (choice.score > best.score) {
					best = choice;
				}
			}

			if (best.device == VK_NULL_HANDLE) {
				return std::unexpected(core::Error::graphics("no vulkan 1.3 adapter with graphics, present, swapchain, "
															 "dynamic rendering and synchronization2 support"));
			}

			return best;
		}

	} // namespace

	struct Gpu::Impl {
		VkPhysicalDevice physical_device = VK_NULL_HANDLE;
		std::uint32_t graphics_family = 0;
		std::uint32_t present_family = 0;
		VkQueue graphics_queue = VK_NULL_HANDLE;
		VkQueue present_queue = VK_NULL_HANDLE;

		// declaration order is destruction order reversed: allocator, device,
		// messenger, instance. that is the only safe teardown sequence.
		detail::UniqueHandle<VkInstance> instance;
		detail::UniqueHandle<VkDebugUtilsMessengerEXT> messenger;
		detail::UniqueHandle<VkDevice> device;
		detail::UniqueHandle<VmaAllocator> allocator;
	};

	core::Result<std::unique_ptr<Gpu>> Gpu::open(SDL_Window* present_to) {
		validation_problem_count().store(0, std::memory_order_relaxed);

		std::uint32_t instance_version = VK_API_VERSION_1_0;
		if (const VkResult version_result = vkEnumerateInstanceVersion(&instance_version);
			version_result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("reading the vulkan instance version", version_result));
		}
		if (instance_version < VK_API_VERSION_1_3) {
			return std::unexpected(core::Error::graphics(std::format(
				"vulkan 1.3 is required, but the loader reports {}.{}.{}", VK_API_VERSION_MAJOR(instance_version),
				VK_API_VERSION_MINOR(instance_version), VK_API_VERSION_PATCH(instance_version))));
		}

		std::uint32_t layer_count = 0;
		if (const VkResult result = vkEnumerateInstanceLayerProperties(&layer_count, nullptr); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("enumerating instance layers", result));
		}

		std::vector<VkLayerProperties> layers(layer_count);
		if (const VkResult result = vkEnumerateInstanceLayerProperties(&layer_count, layers.data());
			result != VK_SUCCESS && result != VK_INCOMPLETE) {
			return std::unexpected(detail::vk_error("enumerating instance layers", result));
		}

		std::uint32_t supported_extension_count = 0;
		if (const VkResult result =
				vkEnumerateInstanceExtensionProperties(nullptr, &supported_extension_count, nullptr);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("enumerating instance extensions", result));
		}

		std::vector<VkExtensionProperties> supported_extensions(supported_extension_count);
		if (const VkResult result = vkEnumerateInstanceExtensionProperties(nullptr, &supported_extension_count,
																		   supported_extensions.data());
			result != VK_SUCCESS && result != VK_INCOMPLETE) {
			return std::unexpected(detail::vk_error("enumerating instance extensions", result));
		}

		std::vector<const char*> enabled_layers;
		if constexpr (VALIDATE) {
			if (!has_name(layers, VALIDATION_LAYER)) {
				return std::unexpected(
					core::Error::graphics("VK_LAYER_KHRONOS_validation is required in debug builds"));
			}
			enabled_layers.push_back(VALIDATION_LAYER);
		}

		Uint32 sdl_extension_count = 0;
		const char* const* sdl_extensions = SDL_Vulkan_GetInstanceExtensions(&sdl_extension_count);
		if (sdl_extensions == nullptr) {
			return std::unexpected(sdl_error("reading SDL's vulkan instance extensions"));
		}

		std::vector<const char*> enabled_extensions(sdl_extensions, sdl_extensions + sdl_extension_count);
		if constexpr (VALIDATE) {
			const bool already_present = std::ranges::any_of(enabled_extensions, [](const char* extension) {
				return std::strcmp(extension, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
			});
			if (!already_present) {
				enabled_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
			}
		}

		for (const char* extension : enabled_extensions) {
			if (!has_name(supported_extensions, extension)) {
				return std::unexpected(core::Error::graphics(
					std::format("required vulkan instance extension {} is not available", extension)));
			}
		}

		VkApplicationInfo application{};
		application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
		application.pApplicationName = "colby";
		application.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
		application.pEngineName = "colby";
		application.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
		application.apiVersion = VK_API_VERSION_1_3;

		VkDebugUtilsMessengerCreateInfoEXT messenger_info{};
		messenger_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
		messenger_info.messageSeverity =
			static_cast<VkDebugUtilsMessageSeverityFlagsEXT>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) |
			static_cast<VkDebugUtilsMessageSeverityFlagsEXT>(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT);
		messenger_info.messageType =
			static_cast<VkDebugUtilsMessageTypeFlagsEXT>(VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT) |
			static_cast<VkDebugUtilsMessageTypeFlagsEXT>(VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) |
			static_cast<VkDebugUtilsMessageTypeFlagsEXT>(VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT);
		messenger_info.pfnUserCallback = validation_callback;

		VkInstanceCreateInfo instance_info{};
		instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
		instance_info.pApplicationInfo = &application;
		instance_info.enabledLayerCount = static_cast<std::uint32_t>(enabled_layers.size());
		instance_info.ppEnabledLayerNames = enabled_layers.data();
		instance_info.enabledExtensionCount = static_cast<std::uint32_t>(enabled_extensions.size());
		instance_info.ppEnabledExtensionNames = enabled_extensions.data();
		if constexpr (VALIDATE) {
			instance_info.pNext = &messenger_info;
		}

		VkInstance raw_instance = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateInstance(&instance_info, nullptr, &raw_instance); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the vulkan instance", result));
		}

		detail::UniqueHandle<VkInstance> instance(raw_instance,
												  [](VkInstance handle) { vkDestroyInstance(handle, nullptr); });

		detail::UniqueHandle<VkDebugUtilsMessengerEXT> messenger;
		if constexpr (VALIDATE) {
			const auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
				vkGetInstanceProcAddr(instance.get(), "vkCreateDebugUtilsMessengerEXT"));
			const auto destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
				vkGetInstanceProcAddr(instance.get(), "vkDestroyDebugUtilsMessengerEXT"));
			if (create_messenger == nullptr || destroy_messenger == nullptr) {
				return std::unexpected(core::Error::graphics("the debug utils functions are not available"));
			}

			VkDebugUtilsMessengerEXT raw_messenger = VK_NULL_HANDLE;
			if (const VkResult result = create_messenger(instance.get(), &messenger_info, nullptr, &raw_messenger);
				result != VK_SUCCESS) {
				return std::unexpected(detail::vk_error("creating the validation debug messenger", result));
			}

			VkInstance owning_instance = instance.get();
			messenger = detail::UniqueHandle<VkDebugUtilsMessengerEXT>(
				raw_messenger, [owning_instance, destroy_messenger](VkDebugUtilsMessengerEXT handle) {
					destroy_messenger(owning_instance, handle, nullptr);
				});
			COLBY_INFO("vulkan validation layers active");
		}

		VkSurfaceKHR probe_surface = VK_NULL_HANDLE;
		if (present_to != nullptr && !SDL_Vulkan_CreateSurface(present_to, instance.get(), nullptr, &probe_surface)) {
			return std::unexpected(sdl_error("creating the adapter probe surface"));
		}
		COLBY_DEFER(if (probe_surface != VK_NULL_HANDLE) {
			SDL_Vulkan_DestroySurface(instance.get(), probe_surface, nullptr);
		});

		auto choice_result = select_device(instance.get(), probe_surface);
		if (!choice_result) {
			return std::unexpected(choice_result.error());
		}
		const DeviceChoice choice = *choice_result;

		COLBY_INFO(std::format("drawing with {} ({}), vulkan {}.{}.{} driver 0x{:08x}", choice.properties.deviceName,
							   device_type_name(choice.properties.deviceType),
							   VK_API_VERSION_MAJOR(choice.properties.apiVersion),
							   VK_API_VERSION_MINOR(choice.properties.apiVersion),
							   VK_API_VERSION_PATCH(choice.properties.apiVersion), choice.properties.driverVersion));

		float const queue_priority = 1.0F;
		std::array<VkDeviceQueueCreateInfo, 2> queue_infos{};
		std::uint32_t queue_info_count = 1;

		queue_infos[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
		queue_infos[0].queueFamilyIndex = choice.graphics_family;
		queue_infos[0].queueCount = 1;
		queue_infos[0].pQueuePriorities = &queue_priority;

		if (choice.present_family != choice.graphics_family) {
			queue_infos[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
			queue_infos[1].queueFamilyIndex = choice.present_family;
			queue_infos[1].queueCount = 1;
			queue_infos[1].pQueuePriorities = &queue_priority;
			queue_info_count = 2;
		}

		VkPhysicalDeviceVulkan13Features supported13{};
		supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
		VkPhysicalDeviceFeatures2 supported{};
		supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
		supported.pNext = &supported13;
		vkGetPhysicalDeviceFeatures2(choice.device, &supported);

		VkPhysicalDeviceVulkan13Features vulkan13{};
		vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
		vulkan13.dynamicRendering = VK_TRUE;
		vulkan13.synchronization2 = VK_TRUE;
		vulkan13.maintenance4 = supported13.maintenance4;

		VkPhysicalDeviceVulkan11Features vulkan11{};
		vulkan11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
		vulkan11.shaderDrawParameters = VK_TRUE;
		vulkan11.pNext = &vulkan13;

		VkPhysicalDeviceFeatures2 device_features{};
		device_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
		device_features.pNext = &vulkan11;
		device_features.features.samplerAnisotropy = supported.features.samplerAnisotropy;

		const std::array device_extensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
		VkDeviceCreateInfo device_info{};
		device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
		device_info.pNext = &device_features;
		device_info.queueCreateInfoCount = queue_info_count;
		device_info.pQueueCreateInfos = queue_infos.data();
		device_info.enabledExtensionCount = static_cast<std::uint32_t>(device_extensions.size());
		device_info.ppEnabledExtensionNames = device_extensions.data();

		VkDevice raw_device = VK_NULL_HANDLE;
		if (const VkResult result = vkCreateDevice(choice.device, &device_info, nullptr, &raw_device);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the logical device", result));
		}

		detail::UniqueHandle<VkDevice> device(raw_device, [](VkDevice handle) { vkDestroyDevice(handle, nullptr); });

		VmaAllocatorCreateInfo allocator_info{};
		allocator_info.instance = instance.get();
		allocator_info.physicalDevice = choice.device;
		allocator_info.device = device.get();
		allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;

		VmaAllocator raw_allocator = VK_NULL_HANDLE;
		if (const VkResult result = vmaCreateAllocator(&allocator_info, &raw_allocator); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the vma allocator", result));
		}

		detail::UniqueHandle<VmaAllocator> allocator(raw_allocator,
													 [](VmaAllocator handle) { vmaDestroyAllocator(handle); });

		auto impl = std::make_unique<Impl>();
		impl->physical_device = choice.device;
		impl->graphics_family = choice.graphics_family;
		impl->present_family = choice.present_family;
		vkGetDeviceQueue(device.get(), choice.graphics_family, 0, &impl->graphics_queue);
		vkGetDeviceQueue(device.get(), choice.present_family, 0, &impl->present_queue);

		// the probe is instance-owned and must die before the instance wrapper is
		// moved; otherwise the deferred cleanup below would run with a null instance.
		if (probe_surface != VK_NULL_HANDLE) {
			SDL_Vulkan_DestroySurface(instance.get(), probe_surface, nullptr);
			probe_surface = VK_NULL_HANDLE;
		}

		impl->instance = std::move(instance);
		impl->messenger = std::move(messenger);
		impl->device = std::move(device);
		impl->allocator = std::move(allocator);

		return std::unique_ptr<Gpu>(new Gpu(std::move(impl)));
	}

	Gpu::Gpu(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }

	Gpu::~Gpu() = default;

	VkInstance Gpu::instance() const {
		return impl_->instance.get();
	}

	VkPhysicalDevice Gpu::physical_device() const {
		return impl_->physical_device;
	}

	VkDevice Gpu::device() const {
		return impl_->device.get();
	}

	VkQueue Gpu::graphics_queue() const {
		return impl_->graphics_queue;
	}

	VkQueue Gpu::present_queue() const {
		return impl_->present_queue;
	}

	std::uint32_t Gpu::graphics_family() const {
		return impl_->graphics_family;
	}

	std::uint32_t Gpu::present_family() const {
		return impl_->present_family;
	}

	VmaAllocator_T* Gpu::allocator() const {
		return impl_->allocator.get();
	}

	bool Gpu::validation_active() {
		return VALIDATE;
	}

	std::uint64_t Gpu::validation_problems() {
		return validation_problem_count().load(std::memory_order_relaxed);
	}

} // namespace colby::engine
