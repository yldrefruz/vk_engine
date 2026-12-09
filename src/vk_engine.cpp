#include "vk_engine.hpp"
#include "SDL3/SDL.h"
#include "SDL3/SDL_vulkan.h"
#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include "vulkan/vulkan_core.h"
#include "window.hpp"
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_oldnames.h>
#include <limits>
#include <optional>
#include <spdlog/common.h>

#if ENG_USE_VK_DBG_UTILS
vk::Bool32
vk_debug_utils_callback(vk::DebugUtilsMessageSeverityFlagBitsEXT sev,
                        vk::DebugUtilsMessageTypeFlagsEXT,
                        const vk::DebugUtilsMessengerCallbackDataEXT *data,
                        void *) {
  spdlog::level::level_enum level = spdlog::level::level_enum::debug;
  switch (sev) {
  case vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose:
    level = spdlog::level::level_enum::debug;
    break;
  default:
  case vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo:
    level = spdlog::level::level_enum::info;
    break;
  case vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning:
    level = spdlog::level::level_enum::warn;
    break;
  case vk::DebugUtilsMessageSeverityFlagBitsEXT::eError:
    level = spdlog::level::level_enum::err;
    break;
  }
  spdlog::log(level, "Vulkan Validation ({}): {}", data->pMessageIdName,
              data->pMessage);
  return vk::False;
}
#endif

static std::vector<const char *> INSTANCE_EXTENSIONS = {
    // VK_KHR_get_surface_capabilities2
    vk::KHRGetSurfaceCapabilities2ExtensionName,
    // VK_KHR_get_physical_device_properties2
    vk::KHRGetPhysicalDeviceProperties2ExtensionName,
};
static std::vector<const char *> INSTANCE_LAYERS = {};

static std::vector<const char *> DEVICE_EXTENSIONS = {
    vk::KHRSwapchainExtensionName,
};
static std::vector<const char *> DEVICE_LAYERS = {};

vk::Instance gVkInstance;
vk::PhysicalDevice gVkPhysicalDevice;
vk::Device gVkDevice;
vk::detail::DispatchLoaderDynamic gVkDLDI;
bool gIsRunningHeadless = false;
bool gRunning = true;
std::uint64_t gFrameIndex = 0;

struct QueueData {
  vk::Queue mVkQueue;
  /// The queue family's index
  std::size_t mQueueFamilyIndex = std::numeric_limits<std::size_t>::max();
  /// The indice of this specific queue in the queue family itself.
  std::size_t mInQueueFamilyIndex = 0;

  bool is_valid() const {
    return mQueueFamilyIndex != std::numeric_limits<std::size_t>::max() &&
           mInQueueFamilyIndex != std::numeric_limits<std::size_t>::max();
  }
};

QueueData gGraphicsQueue;
QueueData gPresentQueue;
QueueData gTransferQueue;
QueueData gComputeQueue;

/// returns the queue indices in the order graphics, present, transfer, compute.
/// std::numeric_limits<std::size_t>::max() represents an unavailable queue.
std::tuple<QueueData, QueueData, QueueData, QueueData>
select_queue_indices(vk::PhysicalDevice physDev, vk::SurfaceKHR surface) {
  auto props = physDev.getQueueFamilyProperties2();
  // we try to select one for each
  // to that end, we need to store indexes for each.
  // if possible select different queue indexes for each.
  std::vector<std::size_t> graphicQueueIndices, presentQueueIndices,
      computeQueueIndices, transferQueueIndices;
  std::tuple<QueueData, QueueData, QueueData, QueueData> returnValue;
  for (std::size_t propIdx = 0; propIdx < props.size(); ++propIdx) {
    const vk::QueueFamilyProperties2 &prop = props[propIdx];
    if ((prop.queueFamilyProperties.queueFlags &
         vk::QueueFlagBits::eGraphics) == vk::QueueFlagBits::eGraphics) {
      graphicQueueIndices.push_back(propIdx);
    }
    if (surface != nullptr && physDev.getSurfaceSupportKHR(propIdx, surface)) {
      presentQueueIndices.push_back(propIdx);
    }
    if ((prop.queueFamilyProperties.queueFlags &
         vk::QueueFlagBits::eTransfer)) {
      transferQueueIndices.push_back(propIdx);
    }
    if ((prop.queueFamilyProperties.queueFlags & vk::QueueFlagBits::eCompute) ==
        vk::QueueFlagBits::eCompute) {
      computeQueueIndices.push_back(propIdx);
    }
  }
  // The correct assignment is in this order generally:
  // 1. assign the graphics queue index, and remove it from others and put it at
  // the back of their list.
  // 2. assign the present queue index, do not remove this from others.
  // 3. assign the transfer queue index, remove it from others and put it at the
  // back of their list.
  // 4. assign the copy queue idnex, remove it from others and put it at the
  // back of their list.
  std::get<0>(returnValue).mQueueFamilyIndex = graphicQueueIndices.front();
  std::get<1>(returnValue).mQueueFamilyIndex = presentQueueIndices.front();
  auto shift_indice_back = [](std::vector<size_t> &vec, std::size_t value) {
    int removedCount = 0;
    for (auto iter = vec.begin(); iter != vec.end(); ++iter) {
      if ((*iter) == value) {
        vec.erase(iter);
        iter--;
        removedCount++;
      }
    }
    vec.insert(vec.end(), removedCount, value);
  };
  shift_indice_back(transferQueueIndices, graphicQueueIndices.front());
  shift_indice_back(computeQueueIndices, graphicQueueIndices.front());
  std::size_t transferQueueIndex = transferQueueIndices.front();
  std::get<2>(returnValue).mQueueFamilyIndex = transferQueueIndex;
  shift_indice_back(computeQueueIndices, transferQueueIndex);
  std::size_t computeQueueIndex = computeQueueIndices.back();
  std::get<3>(returnValue).mQueueFamilyIndex = computeQueueIndex;
  // If there is another space in the family for the compute queue after
  // transfer queue, utilize it.
  if (transferQueueIndex == computeQueueIndex &&
      props[transferQueueIndex].queueFamilyProperties.queueCount >
          (std::get<2>(returnValue).mInQueueFamilyIndex + 1)) {
    std::get<3>(returnValue).mInQueueFamilyIndex =
        (std::get<2>(returnValue).mInQueueFamilyIndex + 1);
  }
  return returnValue;
}

void select_physical_device(VkSurfaceKHR surface) {
  std::pair<std::uint64_t, vk::PhysicalDevice> bestScoredDevice = {0, nullptr};
  using QueueIndicesType = decltype(select_queue_indices(nullptr, surface));
  QueueIndicesType bestScoredDeviceQueues;
  for (const auto &physDev : gVkInstance.enumeratePhysicalDevices()) {
    const auto props = physDev.getProperties2();
    const auto memProps = physDev.getMemoryProperties2();
    if (props.properties.apiVersion < vk::ApiVersion13) {
      continue;
    }
    std::uint64_t score = 0;
    switch (props.properties.deviceType) {
    case vk::PhysicalDeviceType::eDiscreteGpu:
      score += 100'000;
      break;
    case vk::PhysicalDeviceType::eIntegratedGpu:
      score += 25'000;
      break;
    case vk::PhysicalDeviceType::eVirtualGpu:
      score += 10'000;
      break;
    case vk::PhysicalDeviceType::eCpu:
      score += 100;
      break;
    default:
    case vk::PhysicalDeviceType::eOther:
      break;
    }
    std::uint64_t deviceBytes = 0;
    for (std::uint32_t i = 0; i < memProps.memoryProperties.memoryHeapCount;
         ++i) {
      deviceBytes +=
          memProps.memoryProperties.memoryHeaps[i].size / (1024 * 1024);
    }
    score += deviceBytes;
    auto queueIndices = select_queue_indices(physDev, surface);
    // See if there is a presentation queue available.
    if (gIsRunningHeadless || std::get<1>(queueIndices).mInQueueFamilyIndex ==
                                  std::numeric_limits<std::size_t>::max()) {
      continue; // Invalid as we need at least one present capable queue.
    }
    // Check if the transfer queue is not graphics queue.
    if (std::get<2>(queueIndices).mQueueFamilyIndex !=
        std::get<0>(queueIndices).mQueueFamilyIndex) {
      score += 10'000;
    }
    // Check if the compute queue is not graphics queue.
    if (std::get<3>(queueIndices).mQueueFamilyIndex !=
        std::get<0>(queueIndices).mQueueFamilyIndex) {
      score += 5'000;
    }
    if (bestScoredDevice.first < score) {
      bestScoredDevice = std::make_pair(score, physDev);
      bestScoredDeviceQueues = queueIndices;
    }
  }
  gVkPhysicalDevice = bestScoredDevice.second;
  gGraphicsQueue = std::get<0>(bestScoredDeviceQueues);
  gPresentQueue = std::get<1>(bestScoredDeviceQueues);
  gTransferQueue = std::get<2>(bestScoredDeviceQueues);
  gComputeQueue = std::get<3>(bestScoredDeviceQueues);

  if (gVkPhysicalDevice == nullptr) {
    spdlog::critical("Could not select a valid physical device.");
  }
}

void create_device_and_queues() {
  std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
  std::unordered_map<std::size_t, std::vector<float>> priorities;
  auto reduce_queue = [&](const QueueData &data) {
    // See if there is a queue create info with the same family index.
    auto found = std::ranges::find_if(
        queueCreateInfos, [&](const vk::DeviceQueueCreateInfo &inf) -> bool {
          return inf.queueFamilyIndex == data.mQueueFamilyIndex;
        });
    if (found != queueCreateInfos.end()) {
      // Actually found a queue family with this index.
      const std::size_t oldCount = found->queueCount;
      std::size_t newCount = std::min(
          gVkPhysicalDevice.getQueueFamilyProperties2()[found->queueFamilyIndex]
              .queueFamilyProperties.queueCount,
          found->queueCount + 1);
      if (oldCount != newCount) {
        priorities[found->queueFamilyIndex].push_back(1);
      }
      found->setQueueCount(newCount);
      found->setPQueuePriorities(priorities[data.mQueueFamilyIndex].data());
    } else {
      // No queue family in the info vector, push this.
      priorities.insert({data.mQueueFamilyIndex, std::vector<float>({1.f})});
      vk::DeviceQueueCreateInfo info({}, data.mQueueFamilyIndex, 1,
                                     priorities[data.mQueueFamilyIndex].data());
      queueCreateInfos.push_back(std::move(info));
    }
  };
  reduce_queue(gGraphicsQueue);
  reduce_queue(gTransferQueue);
  reduce_queue(gComputeQueue);
  auto deviceFeatures =
      gVkPhysicalDevice
          .getFeatures2<vk::PhysicalDeviceFeatures2,
                        vk::PhysicalDeviceSynchronization2Features>();
  if (deviceFeatures.get<vk::PhysicalDeviceSynchronization2Features>()
          .synchronization2 == vk::False) {
    spdlog::critical(
        "This application requires vulkan's synchronization2 feature.");
    std::terminate();
  }
  vk::StructureChain<vk::PhysicalDeviceFeatures2KHR,
                     vk::PhysicalDeviceSynchronization2Features>
      devFeaturesNext;
  devFeaturesNext.get<vk::PhysicalDeviceSynchronization2Features>()
      .synchronization2 = vk::True;

  vk::DeviceCreateInfo createInfo(
      {}, queueCreateInfos, DEVICE_LAYERS, DEVICE_EXTENSIONS, nullptr,
      devFeaturesNext.get<vk::PhysicalDeviceFeatures2KHR>());
  gVkDevice = gVkPhysicalDevice.createDevice(createInfo);
  auto assign_queue = [&](QueueData &data) {
    data.mVkQueue =
        gVkDevice.getQueue(data.mQueueFamilyIndex, data.mInQueueFamilyIndex);
  };
  assign_queue(gGraphicsQueue);
  assign_queue(gPresentQueue);
  assign_queue(gTransferQueue);
  assign_queue(gComputeQueue);
}

void setup_vulkan_instance() {
  static const vk::ApplicationInfo appInfo(
      "vk_engine", vk::makeVersion(1, 0, 0), "vk_engine",
      vk::makeVersion(1, 0, 0), vk::ApiVersion13);
  std::uint32_t sdlInstanceExtensionsCount = 0;
  const char *const *sdlExts =
      SDL_Vulkan_GetInstanceExtensions(&sdlInstanceExtensionsCount);
  for (std::uint32_t i = 0; i < sdlInstanceExtensionsCount; ++i) {
    INSTANCE_EXTENSIONS.push_back(sdlExts[i]);
  }
  auto availableInstanceExtensions = vk::enumerateInstanceExtensionProperties();
  auto availableInstanceLayers = vk::enumerateInstanceLayerProperties();
#if ENG_USE_VK_DBG_UTILS
  auto debugUtilsInstanceExtension = std::ranges::find_if(
      availableInstanceExtensions, [](const vk::ExtensionProperties &props) {
        return strncmp(props.extensionName, vk::EXTDebugUtilsExtensionName,
                       std::min(strlen(vk::EXTDebugUtilsExtensionName),
                                props.extensionName.size())) == 0;
      });
  if (debugUtilsInstanceExtension != availableInstanceExtensions.end()) {
    INSTANCE_EXTENSIONS.push_back(vk::EXTDebugUtilsExtensionName);
  } else {
    spdlog::warn("VK_EXT_debug_utils is not found, debug utils is disabled. "
                 "This means that even if validation layers is enabled, the "
                 "messages will not be seen in the console");
  }

  auto validationLayersInstanceExtension = std::ranges::find_if(
      availableInstanceLayers, [](const vk::LayerProperties &props) {
        return strncmp(props.layerName, "VK_LAYER_KHRONOS_validation",
                       std::min(props.layerName.size(),
                                static_cast<size_t>(27))) == 0;
      });
  if (validationLayersInstanceExtension != availableInstanceLayers.end()) {
    INSTANCE_LAYERS.push_back("VK_LAYER_KHRONOS_validation");
  } else {
    spdlog::warn("VK_LAYER_HRONOS_validation is not found, validation layers "
                 "is disabled.");
  }
#endif
  vk::InstanceCreateInfo createInfo({}, &appInfo, INSTANCE_LAYERS,
                                    INSTANCE_EXTENSIONS);
#if ENG_USE_VK_DBG_UTILS
  if (debugUtilsInstanceExtension != availableInstanceExtensions.end()) {
    vk::DebugUtilsMessengerCreateInfoEXT dbgMessengerCreateInfo(
        {},
        vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eError |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning,
        vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
            vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
            vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
        vk_debug_utils_callback, nullptr);
    createInfo.pNext = &dbgMessengerCreateInfo;
  }
#endif
  gVkInstance = vk::createInstance(createInfo);
  gVkDLDI.init(gVkInstance, vkGetInstanceProcAddr);
}

struct FrameInFlight {
  vk::CommandBuffer mCmdBuffer;
  vk::CommandPool mCmdPool;
  /// A fence, when signalled a frame in flight is free. whn unsignalled it is
  /// under processing.
  vk::Fence mFrameReadyFence;

  FrameInFlight() {
    mCmdPool = gVkDevice.createCommandPool(vk::CommandPoolCreateInfo(
        vk::CommandPoolCreateFlags::BitsType::eResetCommandBuffer,
        gGraphicsQueue.mQueueFamilyIndex));
    mCmdBuffer = gVkDevice.allocateCommandBuffers(vk::CommandBufferAllocateInfo(
        mCmdPool, vk::CommandBufferLevel::ePrimary, 1))[0];
    mFrameReadyFence = gVkDevice.createFence(
        vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled));
  }
  ~FrameInFlight() {
    gVkDevice.waitIdle();
    std::array<vk::CommandBuffer, 1> cmdBuffers = {mCmdBuffer};
    gVkDevice.destroy(mFrameReadyFence);
    gVkDevice.freeCommandBuffers(mCmdPool, cmdBuffers);
    gVkDevice.destroy(mCmdPool);
  }
} *gFramesInFlight[3];

int main(int, char **) {
  SDL_SetAppMetadata("vkengine", "1.0.0", "com.yldrefruz.vkengine");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_CREATOR_STRING, "yldrefruz");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_COPYRIGHT_STRING,
                             "MIT licensed");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_URL_STRING,
                             "https://github.com/yldrefruz/vk_engine");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_TYPE_STRING, "game");
  SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS);

  setup_vulkan_instance();

  // Create a mandatory test window to check for swapchain present support.
  SDL_Window *testWindow = SDL_CreateWindow(
      "Root window", 800, 600, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
  VkSurfaceKHR surface = nullptr;
  SDL_Vulkan_CreateSurface(testWindow, gVkInstance, nullptr, &surface);
  select_physical_device(surface);
  SDL_Vulkan_DestroySurface(gVkInstance, surface, nullptr);
  SDL_DestroyWindow(testWindow);

  create_device_and_queues();
  gVkDLDI.init(gVkDevice);

  auto mainWindow = Window::create("vk_engine main", 1280, 720);

  for (int i = 0; i < 3; ++i) {
    gFramesInFlight[i] = new FrameInFlight();
  }

  while (gRunning) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT) {
        gRunning = false;
      }
    }
    const size_t frameInFlightIndex = gFrameIndex % 3;
    FrameInFlight &frameInFlight = *gFramesInFlight[frameInFlightIndex];
    (void)gVkDevice.waitForFences(1, &frameInFlight.mFrameReadyFence, vk::False,
                                  std::numeric_limits<std::uint64_t>::max());
    (void)gVkDevice.resetFences(1, &frameInFlight.mFrameReadyFence);
    frameInFlight.mCmdBuffer.reset();
    gVkDevice.resetCommandPool(frameInFlight.mCmdPool);
    frameInFlight.mCmdBuffer.begin(vk::CommandBufferBeginInfo());
    std::vector<vk::SemaphoreSubmitInfo> waitSemaphores;
    std::vector<vk::SwapchainKHR> presentSwapchains;
    std::vector<std::uint32_t> presentSwapchainImageIndices;

    for (std::weak_ptr<Window> window_weak : Window::gWindows) {
      std::shared_ptr<Window> window = window_weak.lock();
      if (window == nullptr) {
        continue;
      }
      uint32_t imgIndex =
          gVkDevice
              .acquireNextImage2KHR(vk::AcquireNextImageInfoKHR(
                  window->mSwapchain, std::numeric_limits<std::uint64_t>::max(),
                  window->mImageReadySemaphores[frameInFlightIndex], {}, 1,
                  nullptr))
              .value;
      waitSemaphores.push_back(vk::SemaphoreSubmitInfo(
          window->mImageReadySemaphores[frameInFlightIndex]));
      presentSwapchains.push_back(window->mSwapchain);
      vk::Image swapchainImage = window->mImages[imgIndex];
      presentSwapchainImageIndices.push_back(imgIndex);
      vk::ImageMemoryBarrier2 barrier(
          vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eNone,
          vk::PipelineStageFlagBits2::eClear,
          vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eUndefined,
          vk::ImageLayout::eTransferDstOptimal, VK_QUEUE_FAMILY_IGNORED,
          VK_QUEUE_FAMILY_IGNORED, swapchainImage,
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0,
                                    VK_REMAINING_MIP_LEVELS, 0,
                                    VK_REMAINING_ARRAY_LAYERS));

      frameInFlight.mCmdBuffer.pipelineBarrier2(
          vk::DependencyInfo({}, 0, nullptr, 0, nullptr, 1, &barrier));
      std::array<vk::ImageSubresourceRange, 1> clearSubresourceRange = {
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0,
                                    VK_REMAINING_MIP_LEVELS, 0,
                                    VK_REMAINING_ARRAY_LAYERS)};
      frameInFlight.mCmdBuffer.clearColorImage(
          swapchainImage, vk::ImageLayout::eTransferDstOptimal,
          vk::ClearColorValue(1.0f, 0.0f, 0.0f, 1.0f), clearSubresourceRange);

      barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
      barrier.newLayout = vk::ImageLayout::ePresentSrcKHR;
      barrier.srcStageMask = vk::PipelineStageFlagBits2::eClear;
      barrier.dstStageMask = vk::PipelineStageFlagBits2::eNone;
      barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
      barrier.dstAccessMask = vk::AccessFlagBits2::eNone;
      frameInFlight.mCmdBuffer.pipelineBarrier2(
          vk::DependencyInfo({}, 0, nullptr, 0, nullptr, 1, &barrier));
      // Render window contents.
    }
    frameInFlight.mCmdBuffer.end();
    std::array<vk::CommandBufferSubmitInfo, 1> cmdBufferSubmitInfo;
    cmdBufferSubmitInfo[0].setCommandBuffer(frameInFlight.mCmdBuffer);
    vk::SubmitInfo2 submitInfo({}, waitSemaphores, cmdBufferSubmitInfo, {});
    gGraphicsQueue.mVkQueue.submit2(submitInfo, frameInFlight.mFrameReadyFence);
    (void)gPresentQueue.mVkQueue.presentKHR(vk::PresentInfoKHR(
        0, nullptr, presentSwapchains.size(), presentSwapchains.data(),
        presentSwapchainImageIndices.data()));
  }
  for (int i = 0; i < 3; ++i) {
    delete gFramesInFlight[i];
  }
  mainWindow.reset();
  SDL_Quit();
  gVkDevice.destroy();
  gVkInstance.destroy();
  return 0;
}
