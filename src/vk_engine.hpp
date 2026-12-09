#pragma once
#include "vulkan/vulkan.hpp"

#ifndef ENG_USE_VK_DBG_UTILS
#define ENG_USE_VK_DBG_UTILS !NDEBUG
#endif

extern vk::Instance gVkInstance;
extern vk::PhysicalDevice gVkPhysicalDevice;
extern vk::Device gVkDevice;
extern vk::detail::DispatchLoaderDynamic gVkDLDI;
