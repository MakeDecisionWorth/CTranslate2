// The device side of fault_recovery.h.

#include "fault_recovery.h"

#include <algorithm>
#include <map>

#include "utils.h"

namespace ctranslate2 {
  namespace fault_recovery {
    namespace device {

      // One bit per row. Owned by the thread, per device: the flags are cleared after
      // each read, and two threads sharing them would clear each other's.
      struct Flags {
        uint32_t* words = nullptr;
        size_t capacity = 0;  // in words
      };

      static Flags& flags_for(dim_t rows) {
        static thread_local std::map<int, Flags> per_device;
        Flags& flags = per_device[xpu::get_device_index()];
        const size_t needed = std::max<size_t>(64, (static_cast<size_t>(rows) + 31) / 32);
        if (flags.capacity < needed) {
          auto& queue = xpu::get_queue();
          if (flags.words) {
            SYCL_CHECK(queue.wait_and_throw());
            ::sycl::free(flags.words, queue);
          }
          SYCL_CHECK(flags.words = ::sycl::malloc_device<uint32_t>(needed, queue));
          if (!flags.words)
            THROW_RUNTIME_ERROR("Failed to allocate the XPU fault flags");
          SYCL_CHECK(queue.memset(flags.words, 0, needed * sizeof (uint32_t)).wait());
          flags.capacity = needed;
        }
        return flags;
      }

      // The test is on the bits, not on the value: the SYCL sources build with the fast
      // floating point model, under which a NaN test on the value can be compiled away.
      // -Inf passes, because it is what suppressed tokens hold.
      template <typename Bits>
      static void enqueue_check(const Bits* data,
                                size_t rows,
                                size_t cols,
                                Bits abs_mask,
                                Bits inf_bits,
                                uint32_t* words) {
        const size_t n = rows * cols;
        SYCL_CHECK(xpu::get_queue().parallel_for(::sycl::range<1>(n), [=](::sycl::id<1> id) {
          const size_t i = id[0];
          const Bits raw = data[i];
          // A NaN of either sign, or +Inf exactly.
          if (Bits(raw & abs_mask) > inf_bits || raw == inf_bits) {
            const size_t row = i / cols;
            ::sycl::atomic_ref<uint32_t,
                               ::sycl::memory_order::relaxed,
                               ::sycl::memory_scope::device,
                               ::sycl::access::address_space::global_space>
              word(words[row / 32]);
            word.fetch_or(uint32_t(1) << (row % 32));
          }
        }));
      }

      void enqueue_check(const void* data, DataType dtype, dim_t rows, dim_t cols) {
        if (rows <= 0 || cols <= 0)
          return;
        uint32_t* words = flags_for(rows).words;
        const auto r = static_cast<size_t>(rows);
        const auto c = static_cast<size_t>(cols);
        switch (dtype) {
        case DataType::FLOAT16:
          enqueue_check(static_cast<const uint16_t*>(data), r, c,
                        uint16_t(0x7FFF), uint16_t(0x7C00), words);
          break;
        case DataType::BFLOAT16:
          enqueue_check(static_cast<const uint16_t*>(data), r, c,
                        uint16_t(0x7FFF), uint16_t(0x7F80), words);
          break;
        case DataType::FLOAT32:
          enqueue_check(static_cast<const uint32_t*>(data), r, c,
                        uint32_t(0x7FFFFFFF), uint32_t(0x7F800000), words);
          break;
        default:
          break;
        }
      }

      std::vector<dim_t> collect(dim_t rows) {
        std::vector<dim_t> flagged;
        if (rows <= 0)
          return flagged;
        Flags& flags = flags_for(rows);
        const size_t count = (static_cast<size_t>(rows) + 31) / 32;
        std::vector<uint32_t> host(count);
        auto& queue = xpu::get_queue();
        SYCL_CHECK(queue.memcpy(host.data(), flags.words, count * sizeof (uint32_t)).wait());
        bool any = false;
        for (size_t w = 0; w < count; ++w) {
          if (!host[w])
            continue;
          any = true;
          for (size_t b = 0; b < 32; ++b)
            if (host[w] & (uint32_t(1) << b))
              flagged.push_back(static_cast<dim_t>(w * 32 + b));
        }
        if (any)
          SYCL_CHECK(queue.memset(flags.words, 0, count * sizeof (uint32_t)));
        return flagged;
      }

      void inject_nan(void* data, DataType dtype) {
        auto& queue = xpu::get_queue();
        switch (dtype) {
        case DataType::FLOAT16:
        case DataType::BFLOAT16: {
          auto* p = static_cast<uint16_t*>(data);
          const uint16_t nan = dtype == DataType::FLOAT16 ? 0x7E00 : 0x7FC0;
          SYCL_CHECK(queue.single_task([=]() { p[0] = nan; }));
          break;
        }
        case DataType::FLOAT32: {
          auto* p = static_cast<uint32_t*>(data);
          SYCL_CHECK(queue.single_task([=]() { p[0] = 0x7FC00000u; }));
          break;
        }
        default:
          break;
        }
      }

      void push_forced_sync() {
        xpu::push_forced_sync();
      }

      void pop_forced_sync() {
        xpu::pop_forced_sync();
      }

    }
  }
}
