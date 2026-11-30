#pragma once

#include <stdexcept>

#include "ctranslate2/devices.h"

#define UNSUPPORTED_DEVICE_CASE(DEVICE)                       \
  case DEVICE: {                                              \
    throw std::runtime_error("unsupported device " #DEVICE);  \
    break;                                                    \
  }

#define DEVICE_CASE(DEVICE, STMT)               \
  case DEVICE: {                                \
    constexpr Device D = DEVICE;                \
    STMT;                                       \
    break;                                      \
  }

#define SINGLE_ARG(...) __VA_ARGS__

// The GPU cases are only emitted when the corresponding backend is compiled in.
// Otherwise the case throws, which also keeps the templates from being instantiated
// for a device that has no implementation.
#ifdef CT2_WITH_CUDA
#  define CT2_CUDA_CASE(STMTS) DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))
#else
#  define CT2_CUDA_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::CUDA)
#endif
#ifdef CT2_WITH_MPS
#  define CT2_MPS_CASE(STMTS) DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))
#else
#  define CT2_MPS_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::MPS)
#endif
#ifdef CT2_WITH_SYCL
#  define CT2_XPU_CASE(STMTS) DEVICE_CASE(Device::XPU, SINGLE_ARG(STMTS))
#else
#  define CT2_XPU_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::XPU)
#endif

#define DEVICE_DISPATCH(DEVICE, STMTS)                  \
  switch (DEVICE) {                                     \
    CT2_CUDA_CASE(SINGLE_ARG(STMTS))                    \
    CT2_MPS_CASE(SINGLE_ARG(STMTS))                     \
    CT2_XPU_CASE(SINGLE_ARG(STMTS))                     \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }

// Dispatch restricted to the GPU devices, for data types (fp16, bf16) that have no
// CPU kernels. Using this instead of hardcoding a single GPU device keeps
// primitives<Device::CPU> from being instantiated for those types.
#define GPU_DEVICE_DISPATCH(DEVICE, STMTS)              \
  switch (DEVICE) {                                     \
    CT2_CUDA_CASE(SINGLE_ARG(STMTS))                    \
    CT2_MPS_CASE(SINGLE_ARG(STMTS))                     \
    CT2_XPU_CASE(SINGLE_ARG(STMTS))                     \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }
