#include <stdexcept>

#include "ctranslate2/ops/awq/dequantize_awq.h"
#include "ctranslate2/ops/awq/gemm.h"
#include "ctranslate2/ops/awq/gemv.h"
#include "ctranslate2/ops/causal_depthwise_conv1d.h"
#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/dequantize_fp8.h"
#include "ctranslate2/ops/flash_attention.h"
#include "ctranslate2/ops/gated_delta_net.h"
#include "ctranslate2/ops/moe_topk.h"
#include "ctranslate2/ops/nccl_ops.h"
#include "ctranslate2/ops/snake.h"
#include "type_dispatch.h"

// No device code here, so this file is compiled without -fsycl (CMakeLists.txt).

namespace ctranslate2 {
  namespace ops {

    // Operations that the shared dispatch reaches on every device but that have no
    // XPU kernel yet. The specializations let the library link; calling one says so
    // instead of running CPU code on device memory.
#define XPU_NOT_IMPLEMENTED(NAME) \
    throw std::runtime_error(#NAME " is not implemented on the XPU device yet");

    template<>
    void FlashAttention::compute<Device::XPU>(StorageView&,
                                              StorageView&,
                                              StorageView&,
                                              StorageView&,
                                              StorageView*,
                                              StorageView*,
                                              StorageView*,
                                              bool,
                                              StorageView*,
                                              StorageView*,
                                              const bool,
                                              StorageView*,
                                              dim_t) const {
      XPU_NOT_IMPLEMENTED(FlashAttention)
    }

    // Tensor parallelism (NCCL) does not exist for the XPU.
    template <Device D, typename T>
    void ReduceAll::compute(const StorageView&, StorageView&) const {
      XPU_NOT_IMPLEMENTED(ReduceAll)
    }

    template <Device D, typename T>
    void GatherAll::compute(const StorageView&, StorageView&) const {
      XPU_NOT_IMPLEMENTED(GatherAll)
    }

#define DECLARE_COLLECTIVES(T)                                                  \
    template void ReduceAll::compute<Device::XPU, T>(const StorageView&,        \
                                                     StorageView&) const;       \
    template void GatherAll::compute<Device::XPU, T>(const StorageView&,        \
                                                     StorageView&) const;
    DECLARE_ALL_TYPES(DECLARE_COLLECTIVES)
#undef DECLARE_COLLECTIVES

    template <Device D, typename InT, typename OutT>
    void DequantizeAwq::dequantize(const StorageView&,
                                   const StorageView&,
                                   const StorageView&,
                                   StorageView&) const {
      XPU_NOT_IMPLEMENTED(DequantizeAwq)
    }

    template <Device D, typename In, typename Out>
    void GemmAwq::compute(const StorageView&,
                          const StorageView&,
                          const StorageView&,
                          const StorageView&,
                          StorageView&) const {
      XPU_NOT_IMPLEMENTED(GemmAwq)
    }

    template <Device D, typename In, typename Out>
    void GemvAwq::compute_gemv(const StorageView&,
                               const StorageView&,
                               const StorageView&,
                               const StorageView&,
                               StorageView&) const {
      XPU_NOT_IMPLEMENTED(GemvAwq)
    }

    template <Device D, typename In, typename Out>
    void GemvAwq::compute_gemv2(const StorageView&,
                                const StorageView&,
                                const StorageView&,
                                const StorageView&,
                                StorageView&) const {
      XPU_NOT_IMPLEMENTED(GemvAwq)
    }

    template void DequantizeAwq::dequantize<Device::XPU, int, float16_t>(
      const StorageView&, const StorageView&, const StorageView&, StorageView&) const;
    template void GemmAwq::compute<Device::XPU, float16_t, int>(
      const StorageView&, const StorageView&, const StorageView&, const StorageView&,
      StorageView&) const;
    template void GemvAwq::compute_gemv<Device::XPU, float16_t, int>(
      const StorageView&, const StorageView&, const StorageView&, const StorageView&,
      StorageView&) const;
    template void GemvAwq::compute_gemv2<Device::XPU, float16_t, int>(
      const StorageView&, const StorageView&, const StorageView&, const StorageView&,
      StorageView&) const;

    template<>
    void DequantizeFP8::compute<Device::XPU>(const StorageView&,
                                             const StorageView&,
                                             StorageView&) const {
      XPU_NOT_IMPLEMENTED(DequantizeFP8)
    }

    template<>
    void GatedDeltaNet::compute<Device::XPU, float>(const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    StorageView&,
                                                    StorageView&) const {
      XPU_NOT_IMPLEMENTED(GatedDeltaNet)
    }

    template<>
    void ConvTranspose1D::compute<Device::XPU, float>(const StorageView&,
                                                      const StorageView&,
                                                      const StorageView*,
                                                      StorageView&) const {
      XPU_NOT_IMPLEMENTED(ConvTranspose1D)
    }

    template<>
    void CausalDepthwiseConv1D::compute<Device::XPU, float>(const StorageView&,
                                                            const StorageView&,
                                                            const StorageView*,
                                                            StorageView&,
                                                            StorageView&) const {
      XPU_NOT_IMPLEMENTED(CausalDepthwiseConv1D)
    }

    template<>
    void Snake::compute<Device::XPU, float>(const StorageView&,
                                            const StorageView&,
                                            StorageView&) const {
      XPU_NOT_IMPLEMENTED(Snake)
    }

    template<>
    void MoeTopK::compute<Device::XPU, float>(const StorageView&,
                                              StorageView&,
                                              StorageView&) const {
      XPU_NOT_IMPLEMENTED(MoeTopK)
    }

#undef XPU_NOT_IMPLEMENTED

  }
}
