#pragma once

// Recovery from the silent wrong results an Intel Arc card can produce (see the
// CT2_XPU_BACKEND notes in src/xpu/utils.cc). The cause, found in 2026-11: a DPAS
// instruction of the XMX GEMM that sometimes runs with the wrong source operands, so one
// tile of a GEMM's output comes out wrong - nearly always far out of range, so that it is
// NaN or Inf once stored as float16. Running the same input again gives the right result.
// So a model that opts in wraps its work in run(), and two checks inside it watch for that:
//
// - Every XMX GEMM inside an attempt flags an output it stores as NaN or +-Inf (for
//   float16, also a value that overflowed on the way). Only the GEMM can see it: a bad
//   attention score is a -Inf or a huge finite value, which the softmax turns into a 0 or
//   a one-hot row that looks normal.
// - The searches inside check every step's scores for a NaN or +Inf, by batch item.
//
// Either throws FaultDetected, and run() computes it all again from the same inputs. The
// kernels are deterministic, so the recomputed result is the one a clean run gives.
//
// The flags are read back where a step already waits for its top-k, and once more when an
// attempt finishes, so they add no synchronization point inside the work. Work outside
// run() is not checked.
//
// CT2_XPU_RECOVERY=0 turns all of it off.

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ctranslate2/devices.h"
#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace fault_recovery {

    // Whether models on this device check and recompute: XPU only, unless disabled.
    bool enabled(Device device);

    // What one check found: whether the checked values held a NaN or +Inf, and in which
    // batch items when that is known; and the bits of the GEMM tilings that flagged an
    // output (device::gemm_fault_word). A GEMM fault cannot be traced to batch items, so
    // it concerns the whole batch.
    struct Finding {
      bool values = false;
      std::vector<dim_t> rows;
      uint32_t gemm = 0;
      bool empty() const {
        return !values && gemm == 0;
      }
    };

    class FaultDetected : public std::runtime_error {
    public:
      FaultDetected(const std::string& where, dim_t step, const Finding& finding);
      const std::vector<dim_t>& rows() const {
        return _finding.rows;
      }
      uint32_t gemm() const {
        return _finding.gemm;
      }
    private:
      Finding _finding;
    };

    // How the work inside an attempt is checked.
    enum class Mode {
      Checked,  // a fault throws FaultDetected
      Final,    // every launch waits for the previous one, and a fault is only recorded:
                // the last attempt, whose result is returned whatever it holds
    };

    // Marks the extent of one attempt on the calling thread. Clears the GEMM fault flags
    // on the way in.
    class Attempt {
    public:
      explicit Attempt(Mode mode);
      ~Attempt();
      Attempt(const Attempt&) = delete;
      Attempt& operator=(const Attempt&) = delete;

      // Reads the GEMM fault flags one last time, for GEMMs that ran after the last check,
      // and reports what they hold. Waits for the device. Call it when the work is done.
      void finish();

      // Whether a check failed during this attempt, and in which batch items, or in a
      // GEMM. Only Final attempts get to look, after finish().
      bool faulted() const {
        return _faulted;
      }
      const std::vector<dim_t>& rows() const {
        return _rows;
      }
      uint32_t gemm() const {
        return _gemm;
      }

      // A check failed: throws in Checked mode, records it in Final mode.
      void report(const std::string& where, dim_t step, const Finding& finding);

      static Attempt* current();

    private:
      Mode _mode;
      Attempt* _previous;
      bool _faulted = false;
      std::vector<dim_t> _rows;
      uint32_t _gemm = 0;
    };

    // Checks the steps of one search. Inert unless the calling thread is inside an
    // attempt and the scores live on an XPU device.
    class StepCheck {
    public:
      StepCheck(Device device, const char* where);
      // Enqueues the check of x, by rows of its first dimension. Nothing waits.
      void enqueue(dim_t step, StorageView& x);
      // Reads the flags of the last enqueue. Call it after the step's own wait. Row i is
      // reported as batch item batch_offset[i] when that is given.
      void collect(const std::vector<dim_t>* batch_offset = nullptr);
    private:
      Attempt* _attempt;
      const char* _where;
      size_t _search = 0;
      dim_t _step = -1;
      dim_t _rows = 0;
    };

    // Inside an attempt, checks x for a NaN or +Inf anywhere, reads the GEMM fault flags,
    // and reports either to the attempt. Waits for the result. Does nothing outside an
    // attempt or off the XPU.
    void check(const StorageView& x, const char* where);

    // The loop and length check on a finished hypothesis: "maxlen" when it reached
    // max_length, "repeat" when it repeats a block of tokens many times over, nullptr
    // otherwise. Either can be the model's own output, so it only decides whether the
    // batch is computed again and compared.
    const char* suspicion(const std::vector<size_t>& tokens, size_t max_length);

    // Whether suspicious batches are computed again (CT2_XPU_RECOVERY_RECHECK, default 1).
    bool recheck_enabled();

    // Checked attempts before the Final one (CT2_XPU_RECOVERY_ATTEMPTS, default 3).
    int checked_attempts();

    // Through spdlog at info level, so only CT2_VERBOSE >= 1 shows them; a result that
    // could not be recovered is a warning.
    void log_recovered(const std::string& message);
    void log_unrecovered(const std::string& message);
    void log_detail(const std::string& message);

    // What run() went through.
    struct Report {
      size_t attempts = 0;      // computations in all
      std::vector<dim_t> rows;  // batch items flagged in any of them (may repeat)
      bool gemm = false;        // a GEMM was flagged in any of them: the whole batch
      bool unrecovered = false; // the Final attempt was faulty too
    };

    // Runs fn in Checked attempts until one completes, then once in a Final attempt. what
    // names the work in the log. On a device where recovery is off, just calls fn.
    template <typename Result>
    Result run(Device device,
               const char* what,
               const std::function<Result()>& fn,
               Report* report = nullptr) {
      Report local;
      Report& r = report ? *report : local;
      if (!enabled(device)) {
        ++r.attempts;
        return fn();
      }
      const int attempts = checked_attempts();
      for (int attempt = 1; attempt <= attempts; ++attempt) {
        ++r.attempts;
        try {
          Attempt scope(Mode::Checked);
          Result result = fn();
          scope.finish();
          if (attempt > 1)
            log_recovered(std::string(what) + ": attempt " + std::to_string(attempt)
                          + " came out clean");
          return result;
        } catch (const FaultDetected& e) {
          r.rows.insert(r.rows.end(), e.rows().begin(), e.rows().end());
          r.gemm = r.gemm || e.gemm() != 0;
          log_detail(std::string(what) + ": attempt " + std::to_string(attempt) + ": "
                     + e.what());
        }
      }
      ++r.attempts;
      Attempt scope(Mode::Final);
      Result result = fn();
      scope.finish();
      r.rows.insert(r.rows.end(), scope.rows().begin(), scope.rows().end());
      r.gemm = r.gemm || scope.gemm() != 0;
      if (scope.faulted()) {
        r.unrecovered = true;
        log_unrecovered(std::string(what) + ": still faulty after "
                        + std::to_string(attempts + 1)
                        + " attempts, the last with a wait after every launch; returning it");
      } else {
        log_recovered(std::string(what) + ": recovered by the attempt that waits after"
                      " every launch");
      }
      return result;
    }

    // Test hooks, read from the environment. Searches, check() calls and GEMMs inside
    // attempts count from 1.
    //   CT2_XPU_TEST_INJECT_NAN=3,5      writes a NaN into row 0 of step 2 of searches 3, 5
    //   CT2_XPU_TEST_INJECT_NAN_CHECK=1  writes a NaN into what check() call 1 checks
    //   CT2_XPU_TEST_INJECT_GEMM=40      flags GEMM 40 as faulty (bit 31 of the GEMM word)
    //   CT2_XPU_TEST_SUSPECT=1           treats every finished batch as suspicious
    //   CT2_XPU_TEST_PERTURB=4           asks to change search 4's result (the model does)
    bool test_perturb_last_search();
    // Counts one GEMM inside an attempt; whether CT2_XPU_TEST_INJECT_GEMM lists it.
    bool test_inject_gemm();

    // The device side, in xpu/fault_check.cc.
    namespace device {
      // Sets the bit of every row of the rows x cols tensor at data that holds a NaN or
      // +Inf, in a flag buffer owned by the calling thread. Nothing waits.
      void enqueue_check(const void* data, DataType dtype, dim_t rows, dim_t cols);
      // Reads and clears the flags of the first rows rows (none when rows is 0) and the
      // GEMM fault word, with one wait.
      Finding collect(dim_t rows);
      // The device word, owned by the calling thread, in which an XMX GEMM sets its
      // tiling's bit when it stores a non-finite output. nullptr outside an attempt: the
      // GEMM then does not check. Each call counts as one GEMM for the test hook.
      uint32_t* gemm_fault_word();
      // Zeroes it. Nothing waits.
      void clear_gemm_fault_word();
      // The tilings named by the bits of a GEMM fault word, as "thin_r, medium".
      std::string describe_gemm(uint32_t bits);
      // Writes a NaN into the first element of data.
      void inject_nan(void* data, DataType dtype);
      // While a Final attempt runs, every launch waits for the previous one.
      void push_forced_sync();
      void pop_forced_sync();
    }

  }
}
