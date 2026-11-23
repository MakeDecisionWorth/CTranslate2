#pragma once

// Recovery from the silent wrong results an Intel Arc card can produce (see the
// CT2_XPU_BACKEND notes in src/xpu/utils.cc). Every such failure diagnosed so far was a
// decoding step whose scores came out NaN or +Inf in memory, and running the same input
// again gave the right result. So a model that opts in wraps its work in run(): the
// searches inside check every step's scores on the device, a step holding a NaN or +Inf
// throws FaultDetected, and run() computes it all again from the same inputs. The kernels
// are deterministic, so the recomputed result is the one a clean run gives.
//
// The check is one kernel per step, read back where the step already waits for its top-k,
// so it adds no synchronization point. Searches outside run() are not checked.
//
// CT2_XPU_RECOVERY=0 turns all of it off.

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

    class FaultDetected : public std::runtime_error {
    public:
      FaultDetected(const std::string& where, dim_t step, const std::vector<dim_t>& rows);
      // The batch items whose values were flagged, when known.
      const std::vector<dim_t>& rows() const {
        return _rows;
      }
    private:
      std::vector<dim_t> _rows;
    };

    // How the work inside an attempt is checked.
    enum class Mode {
      Checked,  // a fault throws FaultDetected
      Final,    // every launch waits for the previous one, and a fault is only recorded:
                // the last attempt, whose result is returned whatever it holds
    };

    // Marks the extent of one attempt on the calling thread.
    class Attempt {
    public:
      explicit Attempt(Mode mode);
      ~Attempt();
      Attempt(const Attempt&) = delete;
      Attempt& operator=(const Attempt&) = delete;

      // Whether a check failed during this attempt, and in which batch items. Only Final
      // attempts get to look.
      bool faulted() const {
        return _faulted;
      }
      const std::vector<dim_t>& rows() const {
        return _rows;
      }

      // A check failed: throws in Checked mode, records it in Final mode.
      void report(const std::string& where, dim_t step, const std::vector<dim_t>& rows);

      static Attempt* current();

    private:
      Mode _mode;
      Attempt* _previous;
      bool _faulted = false;
      std::vector<dim_t> _rows;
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

    // Inside an attempt, checks x for a NaN or +Inf anywhere and reports it to the
    // attempt. Waits for the result. Does nothing outside an attempt or off the XPU.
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
          if (attempt > 1)
            log_recovered(std::string(what) + ": attempt " + std::to_string(attempt)
                          + " came out clean");
          return result;
        } catch (const FaultDetected& e) {
          r.rows.insert(r.rows.end(), e.rows().begin(), e.rows().end());
          log_detail(std::string(what) + ": attempt " + std::to_string(attempt) + ": "
                     + e.what());
        }
      }
      ++r.attempts;
      Attempt scope(Mode::Final);
      Result result = fn();
      r.rows.insert(r.rows.end(), scope.rows().begin(), scope.rows().end());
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

    // Test hooks, read from the environment. Searches and check() calls inside attempts
    // count from 1.
    //   CT2_XPU_TEST_INJECT_NAN=3,5      writes a NaN into row 0 of step 2 of searches 3, 5
    //   CT2_XPU_TEST_INJECT_NAN_CHECK=1  writes a NaN into what check() call 1 checks
    //   CT2_XPU_TEST_SUSPECT=1           treats every finished batch as suspicious
    //   CT2_XPU_TEST_PERTURB=4           asks to change search 4's result (the model does)
    bool test_perturb_last_search();

    // The device side, in xpu/fault_check.cc.
    namespace device {
      // Sets the bit of every row of the rows x cols tensor at data that holds a NaN or
      // +Inf, in a flag buffer owned by the calling thread. Nothing waits.
      void enqueue_check(const void* data, DataType dtype, dim_t rows, dim_t cols);
      // Reads and clears the flags of the first rows rows, and returns the flagged ones.
      std::vector<dim_t> collect(dim_t rows);
      // Writes a NaN into the first element of data.
      void inject_nan(void* data, DataType dtype);
      // While a Final attempt runs, every launch waits for the previous one.
      void push_forced_sync();
      void pop_forced_sync();
    }

  }
}
