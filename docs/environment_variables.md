# Environment variables

Some environment variables can be configured to customize the execution. When using Python, these variables should be set before importing the `ctranslate2` module, e.g.:

```python
import os
os.environ["CT2_VERBOSE"] = "1"

import ctranslate2
```

```{note}
Boolean environment variables can be enabled with `"1"` or `"true"`.
```

## `CT2_ATTENTION_MAX_SCORES_BYTES`

The largest attention score tensor, in bytes, that is computed in one piece. Larger ones are computed for a block of queries at a time, which gives the same result.

By default there is no such limit, except on devices that cap the size of a single allocation: on the XPU it is a quarter of that cap, about 1 GiB. Setting the variable applies the limit on any device, which is mainly useful for testing.

## `CT2_CUDA_ALLOCATOR`

Allocating memory on the GPU with `cudaMalloc` is costly and is best avoided in high-performance code. For this reason CTranslate2 integrates caching allocators which enable a fast reuse of previously allocated buffers. The following allocators are integrated:

* `cuda_malloc_async` (default for CUDA >= 11.2)<br/>Uses the [asynchronous allocator with memory pools](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) introduced in CUDA 11.2.
* `cub_caching` (default for CUDA < 11.2)<br/>Uses the caching allocator from the [CUB project](https://github.com/NVIDIA/cub).

## `CT2_CUDA_ALLOW_BF16`

Allow using BF16 computation on GPU even if the device does not have efficient BF16 support.

## `CT2_CUDA_ALLOW_FP16`

Allow using FP16 computation on GPU even if the device does not have efficient FP16 support.

## `CT2_CUDA_TRUE_FP16_GEMM`

Allow using true FP16 computation in GEMM operations. When disabled, the computation or accumulation may use FP32 instead.

This flag is enabled by default, but some models may automatically disable it when they are known to work better with the increased precision.

## `CT2_CUDA_CACHING_ALLOCATOR_CONFIG`

The `cub_caching` allocator can be configured to tradeoff memory usage and speed. By default, CTranslate2 uses the following values which have been selected experimentally:

* `bin_growth = 4`
* `min_bin = 3`
* `max_bin = 12`
* `max_cached_bytes = 209715200` (200MB)

You can override these parameters with comma-separated values in the same order as the list above:

```bash
export CT2_CUDA_CACHING_ALLOCATOR_CONFIG=8,3,7,6291455
```

See the description of each parameter in the [allocator implementation](https://github.com/NVIDIA/cub/blob/main/cub/util_allocator.cuh).

## `CT2_FORCE_CPU_ISA`

Force CTranslate2 to select a specific instruction set architecture (ISA). Possible values are:

* `GENERIC`
* `AVX`
* `AVX2`
* `AVX512`

```{attention}
This does not impact backend libraries (such as Intel MKL) which usually have their own environment variables to configure ISA dispatching.
```

## `CT2_PACKED_GEMM`

Enable or disable the packed GEMM API for Intel MKL. Packed GEMM is enabled by default when using the MKL backend and improves decoding performance by pre-packing weight matrices at model load time. Set to `0` to disable it. See [Intel's article](https://software.intel.com/content/www/us/en/develop/articles/introducing-the-new-packed-apis-for-gemm.html) to learn more about packed GEMM.

## `CT2_USE_MKL`

Force CTranslate2 to use (or not) Intel MKL. By default, the runtime automatically decides whether to use Intel MKL or not based on the CPU vendor.

## `CT2_VERBOSE`

Configure the default logs verbosity:

* -3 = off
* -2 = critical
* -1 = error
* 0 = warning (default)
* 1 = info
* 2 = debug
* 3 = trace

```{tip}
The log level can also be controlled by API. See for example the Python function [`ctranslate2.set_log_level`](python/ctranslate2.set_log_level.rst).
```

## `CT2_XPU_BACKEND`

Select the SYCL backend used to run on Intel GPUs (`device="xpu"`):

* `opencl` (default)
* `level_zero`

Level Zero is about 15% faster, but on an Intel Arc (Alchemist) GPU some of its decodes have been observed to silently produce wrong output while the same GPU is hardware decoding or encoding video. Each wrong decode is a beam stuck in a repetition loop or a different transcript, with no error reported. This was seen with ffmpeg, a Discord stream and a Parsec session streaming that GPU, and video playing in a browser very likely counts too. With a video decoding on the same GPU, about one decode in 9 to 15 went wrong. A desktop, a game or screen capture without video decoding or encoding did not trigger it, and `opencl` on the same GPU under the same load produced no wrong decodes. A GPU that drives no display is at lower risk, but went wrong once under heavy video decoding as well. No Level Zero setting found avoids this at a usable speed, so use `level_zero` only when nothing else uses the GPU's video engine.

Device indices follow Level Zero's numbering with either backend, so `device_index` refers to the same GPU as in `torch.xpu`.

## `CT2_XPU_RECOVERY`

Recompute Whisper work that went wrong on an Intel GPU (`device="xpu"`), with either backend. On (`1`) by default; `0` turns it off.

Every wrong decode diagnosed on an Intel Arc GPU so far was a decoding step whose scores came out NaN or infinite, and computing the same input again gave the right result. So each beam or greedy search step's scores are checked on the GPU, along with the encoder output and the language probabilities. When one holds a NaN or +Inf, the whole `generate`, `encode` or `detect_language` call is computed again from its inputs. The kernels are deterministic, so the recomputed result is the one a clean run gives. The check adds one kernel per step and no extra synchronization.

A call is attempted `CT2_XPU_RECOVERY_ATTEMPTS` times (default 3), then once more with a wait after every launch, as `CT2_XPU_SYNC=1` does. That last result is returned whatever it holds, with a warning if it still failed the check.

With `CT2_XPU_RECOVERY_RECHECK` on (the default), a `generate` batch whose output contains a hypothesis that reached the length limit, or one block of up to 16 tokens repeated back to back over at least 24 tokens, is computed a second time. Whisper produces such output on its own too, so it is kept when the second computation gives the same tokens; when it does not, one of the two went wrong without a NaN, and the result of an attempt that waits after every launch is returned instead. Sampled generation is not rechecked, since it gives a different result every time.

Recomputations are logged at the info level (`CT2_VERBOSE=1`), with running totals, and each failed check at the debug level.

The test hooks `CT2_XPU_TEST_INJECT_NAN`, `CT2_XPU_TEST_INJECT_NAN_CHECK`, `CT2_XPU_TEST_SUSPECT` and `CT2_XPU_TEST_PERTURB` are described in `src/fault_recovery.h`.
