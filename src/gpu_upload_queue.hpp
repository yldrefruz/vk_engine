#pragma once

#include "vulkan/vulkan.hpp"
#include <queue>
struct GpuUploadQueue {
  struct QueueItem {
    void *mMem;
    std::size_t mMemSize;

  private:
    vk::Buffer mStagingBuffer;
    vk::Buffer mActualBuffer;
  };
  std::queue<QueueItem> mQueue;

  void doUpload();
};
