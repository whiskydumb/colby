// the single translation unit that instantiates VulkanMemoryAllocator.
// vma is header-only; every other engine file includes it without this macro.

#include <vulkan/vulkan.h>

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
