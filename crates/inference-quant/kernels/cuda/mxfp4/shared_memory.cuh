#pragma once

#include <cuda_runtime.h>
#include <mutex>

// Raises a kernel's dynamic shared memory limit to `bytes`. The limit is the whole process's, so lowering it could fail
// a launch another thread is about to make.
inline cudaError_t raise_shared_memory_limit(const void *kernel, size_t bytes) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  cudaFuncAttributes attributes;
  const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel);
  if (status != cudaSuccess ||
      static_cast<size_t>(attributes.maxDynamicSharedSizeBytes) >= bytes) {
    return status;
  }
  return cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(bytes));
}
