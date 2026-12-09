#include "window.hpp"
#include "vk_engine.hpp"
#include "vulkan/vulkan.hpp"
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <format>

std::vector<std::weak_ptr<Window>> Window::gWindows;

Window::Window(const char *title, int w, int h) {
  static std::size_t wndId = 0;
  mId = wndId++;
  mSDLWindow = SDL_CreateWindow(title, w, h, SDL_WINDOW_VULKAN);
  SDL_PropertiesID props = SDL_GetWindowProperties(mSDLWindow);
  SDL_SetPointerProperty(props, "vk_engine.wrapper", this);
  VkSurfaceKHR cVkSurface;
  SDL_Vulkan_CreateSurface(mSDLWindow, static_cast<VkInstance>(gVkInstance),
                           nullptr, &cVkSurface);
  mSurface = cVkSurface;

  auto capabilities =
      gVkPhysicalDevice.getSurfaceCapabilities2KHR(mSurface, gVkDLDI);

  vk::SwapchainCreateInfoKHR swapchain_info(
      {}, mSurface,
      std::max(capabilities.surfaceCapabilities.minImageCount,
               static_cast<std::uint32_t>(3)),
      vk::Format::eB8G8R8A8Srgb, vk::ColorSpaceKHR::eSrgbNonlinear,
      vk::Extent2D(w, h), 1,
      vk::ImageUsageFlags::BitsType::eColorAttachment |
          vk::ImageUsageFlags::BitsType::eTransferDst,
      vk::SharingMode::eExclusive, 0, nullptr,
      vk::SurfaceTransformFlagBitsKHR::eIdentity,
      vk::CompositeAlphaFlagBitsKHR::eOpaque, vk::PresentModeKHR::eMailbox,
      vk::False, nullptr, nullptr);
  mSwapchain = gVkDevice.createSwapchainKHR(swapchain_info);
  mImages = gVkDevice.getSwapchainImagesKHR(mSwapchain);
  mImageReadySemaphores.reserve(mImages.size());
  for (size_t i = 0; i < mImages.size(); ++i) {
    mImageReadySemaphores.push_back(
        gVkDevice.createSemaphore(vk::SemaphoreCreateInfo()));
#if ENG_USE_VK_DBG_UTILS
    gVkDevice.setDebugUtilsObjectNameEXT(
        mImages[i], std::format("Wrapped SDL Window #{} Image #{}", mId, i),
        gVkDLDI);
    gVkDevice.setDebugUtilsObjectNameEXT(
        mImageReadySemaphores.back(),
        std::format("Wrapped SDL Window #{} Image #{} Ready Semaphore", mId, i),
        gVkDLDI);
#endif
  }
#if ENG_USE_VK_DBG_UTILS
  gVkDevice.setDebugUtilsObjectNameEXT(
      mSurface, std::format("Wrapped SDL Window #{} Surface", mId), gVkDLDI);
  gVkDevice.setDebugUtilsObjectNameEXT(
      mSwapchain, std::format("Wrapped SDL Window #{} Swapchain", mId),
      gVkDLDI);
#endif
}

Window::~Window() {
  for (const auto &semap : mImageReadySemaphores) {
    gVkDevice.destroy(semap);
  }
  gVkDevice.destroy(mSwapchain);
  SDL_Vulkan_DestroySurface(gVkInstance, mSurface, nullptr);
  SDL_DestroyWindow(mSDLWindow);
}

std::shared_ptr<Window> Window::create(const char *title, int w, int h) {
  auto wnd = std::shared_ptr<Window>(new Window(title, w, h));
  gWindows.push_back(wnd);
  return wnd;
}
