#include "vk_engine.hpp"
#include "SDL3/SDL_vulkan.h"
#include "spdlog/sinks/callback_sink.h"
#include "spdlog/spdlog.h"
#include "vk_mem_alloc.h"
#include "vulkan/vulkan.hpp"
#include "vulkan/vulkan_core.h"
#include "window.hpp"
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_oldnames.h>
#include <limits>
#include <spdlog/common.h>

#define VMA_IMPLEMENTATION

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
    vk::EXTDescriptorHeapExtensionName,
    vk::EXTDescriptorIndexingExtensionName,
    vk::KHRMaintenance5ExtensionName,
};
static std::vector<const char *> DEVICE_LAYERS = {};

vk::Instance gVkInstance;
vk::PhysicalDevice gVkPhysicalDevice;
vk::Device gVkDevice;
vk::detail::DispatchLoaderDynamic gVkDLDI;
VmaAllocator gVmaAllocator;
bool gIsRunningHeadless = false;
bool gRunning = true;
std::uint64_t gFrameIndex = 0;
DescriptorHeapManager gResourceHeapManager;
DescriptorHeapManager gSamplerHeapManager;
std::unordered_map<VkDescriptorType, DescriptorHeapManager::Partition *>
    gStagingDescriptorHeapPartitions;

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
  auto deviceFeatures = gVkPhysicalDevice.getFeatures2<
      vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceSynchronization2Features,
      vk::PhysicalDeviceBufferDeviceAddressFeatures>();
  if (deviceFeatures.get<vk::PhysicalDeviceSynchronization2Features>()
          .synchronization2 == vk::False) {
    spdlog::critical(
        "This application requires vulkan's synchronization2 feature.");
    std::terminate();
  }
  if (auto deviceAddrFeats =
          deviceFeatures.get<vk::PhysicalDeviceBufferDeviceAddressFeatures>();
      deviceAddrFeats.bufferDeviceAddress != vk::True) {
    spdlog::critical(
        "This appliation requires vulkan's buffer device address features");
  }
  vk::StructureChain<vk::PhysicalDeviceFeatures2KHR,
                     vk::PhysicalDeviceSynchronization2Features,
                     vk::PhysicalDeviceBufferDeviceAddressFeatures>
      devFeaturesNext;
  devFeaturesNext.get<vk::PhysicalDeviceSynchronization2Features>()
      .synchronization2 = vk::True;
  devFeaturesNext.get<vk::PhysicalDeviceBufferDeviceAddressFeatures>()
      .bufferDeviceAddress = vk::True;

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

void init_vma() {
  VmaAllocatorCreateInfo allocaInfo{
      .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
      .physicalDevice = gVkPhysicalDevice,
      .device = gVkDevice,
      .preferredLargeHeapBlockSize = 0,
      .pAllocationCallbacks = nullptr,
      .pDeviceMemoryCallbacks = nullptr,
      .pHeapSizeLimit = nullptr,
      .pVulkanFunctions = nullptr,
      .instance = gVkInstance,
      .vulkanApiVersion = VK_API_VERSION_1_3,
#if VMA_EXTERNAL_MEMORY
      .pTypeExternalMemoryHandleTypes = nullptr,
#endif
  };

  vmaCreateAllocator(&allocaInfo, &gVmaAllocator);
}

inline constexpr std::size_t
get_default_descriptor_count(VkDescriptorType descriptor) {
  auto mapper = [&]() -> std::size_t {
    switch (descriptor) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
      return 256;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return 0;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return 65'536;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      return 4'096;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      return 1'024;
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return 1'024;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      return 4'096;
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      return 16'384;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      return 1'024;
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return 1'024;
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return 64;
    case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 256;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return 4'096;
    case VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV:
      return 2'048;
    case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return 16'384;
    default:
    case VK_DESCRIPTOR_TYPE_MAX_ENUM:
    case VK_DESCRIPTOR_TYPE_TENSOR_ARM:
    case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM:
    case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV:
      return 0;
    }
  };
  return mapper() * FRAMES_IN_FLIGHT;
}

void allocate_descriptor_heaps() {
  auto queriedProps =
      gVkPhysicalDevice
          .getProperties2<vk::PhysicalDeviceProperties2,
                          vk::PhysicalDeviceDescriptorHeapPropertiesEXT>();
  auto heapProps =
      queriedProps.get<vk::PhysicalDeviceDescriptorHeapPropertiesEXT>();
  gSamplerHeapManager.mReservedSize = heapProps.minSamplerHeapReservedRange;
  gResourceHeapManager.mReservedSize = heapProps.minResourceHeapReservedRange;
  gStagingDescriptorHeapPartitions.insert({
      VK_DESCRIPTOR_TYPE_SAMPLER,
      gSamplerHeapManager.add_partition(
          heapProps.samplerHeapAlignment,
          gVkPhysicalDevice.getDescriptorSizeEXT(
              vk::DescriptorType(VK_DESCRIPTOR_TYPE_SAMPLER), gVkDLDI),
          get_default_descriptor_count(VK_DESCRIPTOR_TYPE_SAMPLER)),
  });
  auto toCreateHeaps = std::to_array({
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
  });
  for (const auto &toCreateHeap : toCreateHeaps) {
    gStagingDescriptorHeapPartitions.insert({
        toCreateHeap,
        gResourceHeapManager.add_partition(
            heapProps.samplerHeapAlignment,
            gVkPhysicalDevice.getDescriptorSizeEXT(
                vk::DescriptorType(toCreateHeap), gVkDLDI),
            get_default_descriptor_count(toCreateHeap)),
    });
  }
  gResourceHeapManager.finalize();
  gSamplerHeapManager.finalize();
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
} *gFramesInFlight[FRAMES_IN_FLIGHT];

int main(int, char **) {
  SDL_SetAppMetadata("vkengine", "1.0.0", "com.yldrefruz.vkengine");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_CREATOR_STRING, "yldrefruz");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_COPYRIGHT_STRING,
                             "MIT licensed");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_URL_STRING,
                             "https://github.com/yldrefruz/vk_engine");
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_TYPE_STRING, "game");
  std::shared_ptr<spdlog::sinks::sink> criticalCallback =
      std::make_unique<spdlog::sinks::callback_sink_mt>(
          [](const spdlog::details::log_msg &msg) {
            if (msg.level == spdlog::level::level_enum::critical) {
              std::terminate();
            }
          });
  spdlog::default_logger()->sinks().push_back(criticalCallback);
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
  init_vma();
  allocate_descriptor_heaps();

  /// Upload a very basic cube mesh to the gpu.

  auto mainWindow = Window::create("vk_engine main", 1280, 720);

  for (std::size_t i = 0; i < FRAMES_IN_FLIGHT; ++i) {
    gFramesInFlight[i] = new FrameInFlight();
  }
  while (gRunning) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT) {
        gRunning = false;
      }
    }
    const size_t frameInFlightIndex = gFrameIndex % FRAMES_IN_FLIGHT;
    FrameInFlight &frameInFlight = *gFramesInFlight[frameInFlightIndex];
    (void)gVkDevice.waitForFences(1, &frameInFlight.mFrameReadyFence, vk::False,
                                  std::numeric_limits<std::uint64_t>::max());
    (void)gVkDevice.resetFences(1, &frameInFlight.mFrameReadyFence);
    vk::CommandBuffer &cmdBuffer = frameInFlight.mCmdBuffer;
    cmdBuffer.reset();
    gVkDevice.resetCommandPool(frameInFlight.mCmdPool);
    cmdBuffer.begin(vk::CommandBufferBeginInfo());
    cmdBuffer.bindSamplerHeapEXT(
        vk::BindHeapInfoEXT(
            vk::DeviceAddressRangeEXT(
                gVkDevice.getBufferAddress(gSamplerHeapManager.mActualBuffer),
                gSamplerHeapManager.mActualBufferSize),
            0, gSamplerHeapManager.mReservedSize),
        gVkDLDI);
    cmdBuffer.bindResourceHeapEXT(
        vk::BindHeapInfoEXT(
            vk::DeviceAddressRangeEXT(
                gVkDevice.getBufferAddress(gResourceHeapManager.mActualBuffer),
                gResourceHeapManager.mActualBufferSize),
            0, gResourceHeapManager.mReservedSize),
        gVkDLDI);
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

      cmdBuffer.pipelineBarrier2(
          vk::DependencyInfo({}, 0, nullptr, 0, nullptr, 1, &barrier));
      std::array<vk::ImageSubresourceRange, 1> clearSubresourceRange = {
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0,
                                    VK_REMAINING_MIP_LEVELS, 0,
                                    VK_REMAINING_ARRAY_LAYERS)};
      cmdBuffer.clearColorImage(
          swapchainImage, vk::ImageLayout::eTransferDstOptimal,
          vk::ClearColorValue(1.0f, 0.0f, 0.0f, 1.0f), clearSubresourceRange);

      barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
      barrier.newLayout = vk::ImageLayout::ePresentSrcKHR;
      barrier.srcStageMask = vk::PipelineStageFlagBits2::eClear;
      barrier.dstStageMask = vk::PipelineStageFlagBits2::eNone;
      barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
      barrier.dstAccessMask = vk::AccessFlagBits2::eNone;
      cmdBuffer.pipelineBarrier2(
          vk::DependencyInfo({}, 0, nullptr, 0, nullptr, 1, &barrier));
      // Render window contents.
    }
    cmdBuffer.end();
    std::array<vk::CommandBufferSubmitInfo, 1> cmdBufferSubmitInfo;
    cmdBufferSubmitInfo[0].setCommandBuffer(cmdBuffer);
    vk::SubmitInfo2 submitInfo({}, waitSemaphores, cmdBufferSubmitInfo, {});
    gGraphicsQueue.mVkQueue.submit2(submitInfo, frameInFlight.mFrameReadyFence);
    (void)gPresentQueue.mVkQueue.presentKHR(vk::PresentInfoKHR(
        0, nullptr, presentSwapchains.size(), presentSwapchains.data(),
        presentSwapchainImageIndices.data()));
  }
  for (std::size_t i = 0; i < FRAMES_IN_FLIGHT; ++i) {
    delete gFramesInFlight[i];
  }
  mainWindow.reset();
  SDL_Quit();
  gResourceHeapManager.destroy();
  gSamplerHeapManager.destroy();
  vmaDestroyAllocator(gVmaAllocator);
  gVkDevice.destroy();
  gVkInstance.destroy();
  return 0;
}

void DescriptorHeapManager::destroy() {
  vmaUnmapMemory(gVmaAllocator, mVmaAllocationStaging);
  for (auto &partition : mPartitions) {
    vmaClearVirtualBlock(partition.mVirtualBlock);
    vmaDestroyVirtualBlock(partition.mVirtualBlock);
  }
  vmaDestroyBuffer(gVmaAllocator, mStagingBuffer, mVmaAllocationStaging);
  vmaDestroyBuffer(gVmaAllocator, mActualBuffer, mVmaAllocationActual);
}

void DescriptorHeapManager::finalize_staging() {
  std::size_t mBufferSize = 0;
  for (auto &partition : mPartitions) {
    // calculate the partition's size.
    partition.mElementStride =
        align_up(partition.mElementSize, partition.mElementAlignment);
    // align up the partition to its alignment.
    mBufferSize += align_up(partition.mElementStride * partition.mElementCount,
                            partition.mPartitionAlignment);
  }
  // Allocate a staging buffer.
  VkBufferCreateInfo bufferCreateInfo{
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .size = mBufferSize,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };
  VmaAllocationCreateInfo allocationCreateInfo{
      .flags = VMA_ALLOCATION_CREATE_STRATEGY_MIN_OFFSET_BIT |
               VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
      .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
      .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .preferredFlags = 0,
      .memoryTypeBits = std::numeric_limits<std::uint32_t>::max(),
      .pool = VK_NULL_HANDLE,
      .pUserData = nullptr,
      .priority = 1.f,
  };
  VmaAllocationInfo allocationInfo;
  VkBuffer buf;
  vmaCreateBuffer(gVmaAllocator, &bufferCreateInfo, &allocationCreateInfo, &buf,
                  &mVmaAllocationStaging, &allocationInfo);
  mStagingBuffer = buf;
  // Map the memory if it is a staging memory.
  vmaMapMemory(gVmaAllocator, mVmaAllocationStaging, &mStagingBufferStart);
  // Assign start of each partition.
  void *currentStart = mStagingBufferStart;
  for (auto &partition : mPartitions) {
    partition.mPartitionStart =
        align_up(currentStart, partition.mPartitionAlignment);
    currentStart = std::bit_cast<void *>(
        std::bit_cast<size_t>(currentStart) +
        align_up(partition.mElementStride * partition.mElementCount,
                 partition.mPartitionAlignment));
  }
}

void DescriptorHeapManager::finalize_actual() {
  std::size_t mBufferSize = mReservedSize;
  for (auto &partition : mPartitions) {
    // calculate the partition's size.
    partition.mElementStride =
        align_up(partition.mElementSize, partition.mElementAlignment);
    // align up the partition to its alignment.
    mBufferSize += align_up(partition.mElementStride * partition.mElementCount,
                            partition.mPartitionAlignment);
  }
  // Allocate a staging buffer.
  VkBufferCreateInfo bufferCreateInfo{
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .size = mBufferSize,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };

  VmaAllocationCreateInfo allocationCreateInfo{
      .flags = VMA_ALLOCATION_CREATE_STRATEGY_MIN_OFFSET_BIT,
      .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
      .requiredFlags = 0,
      .preferredFlags = 0,
      .memoryTypeBits = std::numeric_limits<std::uint32_t>::max(),
      .pool = VK_NULL_HANDLE,
      .pUserData = nullptr,
      .priority = 1.f,
  };
  mActualBufferSize = mBufferSize;
  VmaAllocationInfo allocationInfo;
  VkBuffer buf;
  vmaCreateBuffer(gVmaAllocator, &bufferCreateInfo, &allocationCreateInfo, &buf,
                  &mVmaAllocationActual, &allocationInfo);
  mActualBuffer = buf;
}
