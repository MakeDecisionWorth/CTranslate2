#include <stdexcept>

#include "ctranslate2/ops/causal_depthwise_conv1d.h"
#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/dequantize_fp8.h"
#include "ctranslate2/ops/gated_delta_net.h"
#include "ctranslate2/ops/moe_topk.h"
#include "ctranslate2/ops/snake.h"

namespace ctranslate2 {
  namespace ops {

    // Operations that the shared dispatch reaches on every device but that have no
    // XPU kernel yet. The specializations let the library link; calling one says so
    // instead of running CPU code on device memory.
#define XPU_NOT_IMPLEMENTED(NAME) \
    throw std::runtime_error(#NAME " is not implemented on the XPU device yet");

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
