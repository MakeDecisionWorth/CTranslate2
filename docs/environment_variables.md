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

* `cuda_malloc_async` (default for NVIDIA CUDA >= 11.2)<br/>Uses the [asynchronous allocator with memory pools](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) introduced in CUDA 11.2.
* `cub_caching` (default for CUDA < 11.2 and HIP/ROCm)<br/>Uses the caching allocator from the [CUB project](https://github.com/NVIDIA/cub).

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

```{attention}
**Apple Metal (experimental).** The `CT2_MPS_*` variables below configure the experimental Apple Metal (MPS) backend. It is included in Apple Silicon Python wheels and can be enabled in source builds with `-DWITH_MPS=ON`. It remains an explicit runtime opt-in with `device="mps"`; `device="auto"` continues to select CPU. The variables and their defaults may change.
```

## `CT2_MPS_MAX_COMPUTE_OPS`

Set the maximum number of compute operations encoded before the current MPS
command buffer is committed without waiting. The default is `16`.

## `CT2_MPS_MAX_BLIT_OPS`

Set the maximum number of copy/blit operations encoded before the current MPS
command buffer is committed without waiting. The default is `64`.

## `CT2_MPS_MAX_INFLIGHT_COMMAND_BUFFERS`

Set the maximum number of unfinished MPS command buffers. The default is `8`,
which keeps useful CPU/GPU overlap while bounding Metal temporary resources on
unified-memory systems. Increasing this value can help large-memory devices,
but should be validated with cold, end-to-end inference rather than GEMM-only
benchmarks.

## `CT2_MPS_PROFILE`

Print aggregated MPS execution counters at process exit, including command
buffers, dispatches, synchronization points, GEMM paths, TopK calls, copies,
allocations, and buffer lookups. Profiling is disabled by default.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_MPS_LOG_GEMM`

Log each MPS GEMM shape, transpose and stride configuration, and selected
execution path. This option is intended for debugging and benchmarking.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_MPS_LOG_SYNC`

Log each MPS synchronization together with its reason and host-visible byte
count.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_FORCE_CPU_ISA`

Force CTranslate2 to select a specific instruction set architecture (ISA). Possible values are:

* `GENERIC`
* `AVX`
* `AVX2`
* `AVX512`

```{attention}
This does not impact backend libraries (such as Intel MKL) which usually have their own environment variables to configure ISA dispatching.
```

## `CT2_DRAMA3_CPU_MMAP`

Set to `1` to memory-map Drama3's byte-encoded expert weights from a local
checkpoint on Linux or macOS with `device="cpu"`. Default: `0`.
Requires `compute_type="default"` or `"float32"`. FP8 projections decode on demand;
standard quantized weights may allocate converted copies.

Mapped pages are reclaimable, but other weights and inference state still use
RAM. This does not set a memory limit. Performance depends on disk speed and
filesystem cache. Keep the checkpoint unchanged while loaded.

## `CT2_DRAMA3_GPU_EXPERT_CACHE_GB`

Limit Drama3's GPU expert weights and quantization scales in decimal GB
(e.g. `CT2_DRAMA3_GPU_EXPERT_CACHE_GB=8`). Unset, empty, or `0` means unlimited;
invalid values raise an error. Requires Linux, a local checkpoint, and
`device="cuda"` (CUDA or ROCm).

The budget is split equally across backbone layers, each with LRU eviction.
Each layer must fit its selected routed experts and shared expert; smaller
budgets raise an error. Cache size depends on compute type. Byte-encoded CPU experts are
memory-mapped; floating-point CPU weights remain resident.

This limits the expert cache, not total VRAM or RAM. Other weights, inference
state, temporary allocations, and allocator overhead require additional memory.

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

Level Zero is about 15% faster, but on Intel Arc (Alchemist) GPUs its results silently go wrong now and then while the same GPU's video engine goes in and out of use: hardware video decoding or encoding by ffmpeg, a Discord stream, a Parsec session or, very likely, a browser playing video. One instruction of a matrix-engine GEMM then runs with the wrong operands, so a tile of the GEMM's output comes out wrong (reported as [intel/compute-runtime#1070](https://github.com/intel/compute-runtime/issues/1070)). Without `CT2_XPU_RECOVERY`, up to one Whisper decode in two went wrong under small video streams. A desktop, a game or screen capture alone did not trigger it. `opencl` is hit about ten times less often, which is why it is the default; `CT2_XPU_RECOVERY` detects and recomputes the rest with either backend.

Device indices follow Level Zero's numbering with either backend, so `device_index` refers to the same GPU as in `torch.xpu`.

## `CT2_XPU_RECOVERY`

Recompute Whisper work that went wrong on an Intel GPU (`device="xpu"`), with either backend. On (`1`) by default; `0` turns it off.

The wrong results come from the GPU's matrix engines: now and then one instruction of a GEMM runs with the wrong operands, so one tile of its output comes out wrong, nearly always far out of range. Computing the same input again gives the right result. So every GEMM checks what it stores: a NaN or infinite value, which for float16 output includes one that overflowed, is flagged. A GEMM has to check its own output, because after a softmax a wrong attention score looks like an ordinary probability. Each beam or greedy search step's scores are also checked, along with the encoder output and the language probabilities. A decoding step that fails is computed again on its own, from the decoder state before it, up to `CT2_XPU_RECOVERY_STEP_RETRIES` times (default 3, `0` turns that off): a fault strikes about one GEMM launch in ten thousand, so the second try is nearly always clean. Anything else that is flagged, or a step still failing, has the whole `generate`, `encode` or `detect_language` call computed again from its inputs. The kernels are deterministic, so the recomputed result is the one a clean run gives. The checks add one kernel per step and no extra synchronization inside the work.

A call is attempted `CT2_XPU_RECOVERY_ATTEMPTS` times (default 3), then once more with a wait after every launch, as `CT2_XPU_SYNC=1` does. That last result is returned whatever it holds, with a warning if it still failed the check.

With `CT2_XPU_RECOVERY_RECHECK` on (the default), a `generate` batch whose output contains a hypothesis that reached the length limit, or one block of up to 16 tokens repeated back to back over at least 24 tokens, is computed a second time. Whisper produces such output on its own too, so it is kept when the second computation gives the same tokens; when it does not, one of the two went wrong without a NaN, and the result of an attempt that waits after every launch is returned instead. Sampled generation is not rechecked, since it gives a different result every time.

Recomputations are logged at the info level (`CT2_VERBOSE=1`), with running totals, and each failed check at the debug level.

The test hooks `CT2_XPU_TEST_INJECT_NAN`, `CT2_XPU_TEST_INJECT_NAN_CHECK`, `CT2_XPU_TEST_INJECT_GEMM`, `CT2_XPU_TEST_SUSPECT` and `CT2_XPU_TEST_PERTURB` are described in `src/fault_recovery.h`.

## `CT2_XPU_SYNC`

Wait for the GPU after every kernel launch on an Intel GPU (`device="xpu"`), when set to `1`. A device fault is asynchronous: the launch that caused it returns normally, and the error surfaces later at whichever unrelated call waits next. With this set, the failing launch itself throws, with its source location. It makes everything several times slower, so it is a debugging aid, like `CUDA_LAUNCH_BLOCKING=1`.
