#pragma once
#include "SDL3/SDL_video.h"
#include "vulkan/vulkan.hpp"
#include <memory>

struct Window {
  static std::vector<std::weak_ptr<Window>> gWindows;
  std::size_t mId;
  SDL_Window *mSDLWindow;
  vk::SurfaceKHR mSurface;
  vk::SwapchainKHR mSwapchain;

  std::vector<vk::Image> mImages;
  std::vector<vk::Semaphore> mImageReadySemaphores;

  static std::shared_ptr<Window> create(const char *title, int w, int h);

  ~Window();
private:
  Window(const char *title, int w, int h);
};
