#pragma once
#include "spdlog/spdlog.h"
#include "utils.hpp"
#include "vk_mem_alloc.h"
#include "vulkan/vulkan.hpp"
#include "vulkan/vulkan_core.h"
#include <unordered_map>

#ifndef ENG_USE_VK_DBG_UTILS
#define ENG_USE_VK_DBG_UTILS !NDEBUG
#endif

constexpr std::size_t FRAMES_IN_FLIGHT = 3;
constexpr std::size_t MAX_IMAGE_DESCRIPTOR_COUNT = 1'048'576;
constexpr std::size_t MAX_BUFFER_DESCRIPTOR_COUNT = 1'048'576;
constexpr std::size_t MAX_SAMPLER_COUNT = 1'024;

extern vk::Instance gVkInstance;
extern vk::PhysicalDevice gVkPhysicalDevice;
extern vk::Device gVkDevice;
extern vk::detail::DispatchLoaderDynamic gVkDLDI;

struct DescriptorHeapManager {
  struct Partition {
    struct Allocation {
      VmaVirtualAllocation mAllocation;
      Partition *mPartition;
      vk::HostAddressRangeEXT get_addr() const {
        VmaVirtualAllocationInfo info;
        vmaGetVirtualAllocationInfo(mPartition->mVirtualBlock, mAllocation,
                                    &info);
        return vk::HostAddressRangeEXT(
            std::bit_cast<void *>(
                std::bit_cast<std::size_t>(mPartition->mPartitionStart) +
                info.offset),
            info.size);
      };
    };
    VkDescriptorType mType;
    VmaVirtualBlock mVirtualBlock;
    std::size_t mElementAlignment;
    std::size_t mElementSize;
    std::size_t mElementCount;
    std::size_t mElementStride;
    /// Aligned start of the partition.
    void *mPartitionStart;
    std::size_t mPartitionAlignment;
    DescriptorHeapManager *mManager;

    Allocation allocate() {
      VmaVirtualAllocationCreateInfo info{
          .size = mElementSize,
          .alignment = mElementAlignment,
          .flags = VMA_VIRTUAL_ALLOCATION_CREATE_STRATEGY_MIN_OFFSET_BIT,
          .pUserData = nullptr,
      };
      VmaVirtualAllocation allocation;
      VkDeviceSize offset;
      if (vmaVirtualAllocate(mVirtualBlock, &info, &allocation, &offset) !=
          VK_SUCCESS) {
        spdlog::critical("Could not allocate descriptor for type {}. Required "
                         "size {}, alignment {}",
                         static_cast<int>(mType), mElementSize,
                         mElementAlignment);
      }
      mManager->mIsDirty = true;
      return Allocation{
          .mAllocation = allocation,
          .mPartition = this,
      };
    }
    void free(Allocation &allocation) {
      vmaVirtualFree(mVirtualBlock, allocation.mAllocation);
      allocation.mAllocation = nullptr;
      allocation.mPartition = nullptr;
      mManager->mIsDirty = true;
    }
  };
  std::vector<Partition> mPartitions;

  vk::Buffer mStagingBuffer;
  void *mStagingBufferStart;
  VmaAllocation mVmaAllocationStaging;

  vk::Buffer mActualBuffer;
  VmaAllocation mVmaAllocationActual;
  std::size_t mActualBufferSize;
  std::size_t mReservedSize;

  Partition *add_partition(std::size_t elementAlignment,
                           std::size_t elementSize, std::size_t elementCount,
                           std::size_t mPartitionAlignment = 1) {
    Partition part;
    part.mManager = this;
    part.mElementAlignment = elementAlignment;
    part.mElementSize = elementSize;
    part.mElementCount = elementCount;
    part.mElementStride = align_up(part.mElementSize, part.mElementAlignment);
    part.mPartitionAlignment = mPartitionAlignment;
    VmaVirtualBlockCreateInfo createInfo{
        .size = part.mElementStride * part.mElementCount,
        .flags = 0,
        .pAllocationCallbacks = nullptr,
    };

    vmaCreateVirtualBlock(&createInfo, &part.mVirtualBlock);
    mPartitions.push_back(std::move(part));
    return &mPartitions.back();
  }

  bool mIsDirty = true;
  void finalize() {
    if (mIsFinalized) {
      spdlog::critical("The descriptor heap manager is already finalized");
    }
    mIsFinalized = true;
    finalize_staging();
    finalize_actual();
  }

  void destroy();

private:
  bool mIsFinalized = false;
  void finalize_staging();
  void finalize_actual();
};

extern std::unordered_map<VkDescriptorType, DescriptorHeapManager::Partition *>
    gStagingDescriptorHeapPartitions;
