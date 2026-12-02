#include "fault_recovery.h"

#include <algorithm>
#include <atomic>
#include <sstream>

#include <spdlog/spdlog.h>

#include "env.h"

namespace ctranslate2 {
  namespace fault_recovery {

    bool enabled(Device device) {
      static const bool on = read_bool_from_env("CT2_XPU_RECOVERY", true);
      return on && device == Device::XPU;
    }

    bool recheck_enabled() {
      static const bool on = read_bool_from_env("CT2_XPU_RECOVERY_RECHECK", true);
      return on;
    }

    int checked_attempts() {
      static const int n = std::max(1, read_int_from_env("CT2_XPU_RECOVERY_ATTEMPTS", 3));
      return n;
    }

    static std::string describe(const std::string& where,
                                dim_t step,
                                const Finding& finding) {
      std::ostringstream s;
      s << (finding.values ? "NaN or +Inf in " : "found at ") << where;
      if (step >= 0)
        s << " at step " << step;
      if (!finding.rows.empty()) {
        s << ", rows {";
        for (size_t i = 0; i < finding.rows.size(); ++i)
          s << (i ? "," : "") << finding.rows[i];
        s << "}";
      }
      if (finding.gemm) {
        const std::string gemm = "a GEMM output went non-finite ("
          + device::describe_gemm(finding.gemm) + ")";
        return finding.values ? s.str() + ", and " + gemm : gemm + ", " + s.str();
      }
      return s.str();
    }

    FaultDetected::FaultDetected(const std::string& where,
                                 dim_t step,
                                 const Finding& finding)
      : std::runtime_error(describe(where, step, finding))
      , _finding(finding)
    {
    }

    // The counts every log line carries, so a run's totals are in its last line.
    static std::atomic<size_t> faults_seen{0};
    static std::atomic<size_t> recovered{0};
    static std::atomic<size_t> unrecovered{0};

    static std::string totals() {
      return " [faults seen " + std::to_string(faults_seen.load())
        + ", recovered " + std::to_string(recovered.load())
        + ", unrecovered " + std::to_string(unrecovered.load()) + "]";
    }

    void log_recovered(const std::string& message) {
      ++recovered;
      spdlog::info("XPU recovery: {}{}", message, totals());
    }

    void log_unrecovered(const std::string& message) {
      ++unrecovered;
      spdlog::warn("XPU recovery: {}{}", message, totals());
    }

    void log_detail(const std::string& message) {
      spdlog::debug("XPU recovery: {}", message);
    }

    static thread_local Attempt* t_attempt = nullptr;

    Attempt::Attempt(Mode mode)
      : _mode(mode)
      , _previous(t_attempt)
    {
      t_attempt = this;
      // A GEMM before this attempt - a previous one that threw, or work outside any -
      // must not count against it.
      device::clear_gemm_fault_word();
      if (_mode == Mode::Final)
        device::push_forced_sync();
    }

    Attempt::~Attempt() {
      if (_mode == Mode::Final)
        device::pop_forced_sync();
      t_attempt = _previous;
    }

    Attempt* Attempt::current() {
      return t_attempt;
    }

    void Attempt::finish() {
      Finding finding = device::collect(0);
      if (!finding.empty())
        report("the end of the attempt", -1, finding);
    }

    void Attempt::report(const std::string& where,
                         dim_t step,
                         const Finding& finding) {
      ++faults_seen;
      if (_mode == Mode::Checked)
        throw FaultDetected(where, step, finding);
      if (!_faulted)
        log_detail("final attempt: " + describe(where, step, finding));
      _faulted = true;
      _rows.insert(_rows.end(), finding.rows.begin(), finding.rows.end());
      _gemm |= finding.gemm;
    }

    // Test hooks.

    static std::vector<size_t> read_list_from_env(const char* var) {
      std::vector<size_t> values;
      std::stringstream s(read_string_from_env(var));
      std::string item;
      while (std::getline(s, item, ','))
        if (!item.empty())
          values.push_back(std::stoul(item));
      return values;
    }

    static bool listed(const std::vector<size_t>& list, size_t value) {
      return std::find(list.begin(), list.end(), value) != list.end();
    }

    static const std::vector<size_t>& inject_nan_searches() {
      static const auto list = read_list_from_env("CT2_XPU_TEST_INJECT_NAN");
      return list;
    }

    static const std::vector<size_t>& perturb_searches() {
      static const auto list = read_list_from_env("CT2_XPU_TEST_PERTURB");
      return list;
    }

    static bool test_force_suspect() {
      static const bool on = read_bool_from_env("CT2_XPU_TEST_SUSPECT", false);
      return on;
    }

    static std::atomic<size_t> searches{0};
    static thread_local size_t t_last_search = 0;

    bool test_perturb_last_search() {
      return t_last_search != 0 && listed(perturb_searches(), t_last_search);
    }

    StepCheck::StepCheck(Device device, const char* where)
      : _attempt(device == Device::XPU ? Attempt::current() : nullptr)
      , _where(where)
    {
      if (_attempt) {
        _search = ++searches;
        t_last_search = _search;
      }
    }

    void StepCheck::enqueue(dim_t step, StorageView& x) {
      if (!_attempt || x.empty())
        return;
      _step = step;
      _rows = x.rank() > 0 ? std::max<dim_t>(x.dim(0), 1) : 1;
      if (step == 2 && listed(inject_nan_searches(), _search))
        device::inject_nan(x.buffer(), x.dtype());
      device::enqueue_check(x.buffer(), x.dtype(), _rows, x.size() / _rows);
    }

    void StepCheck::collect(const std::vector<dim_t>* batch_offset) {
      if (!_attempt || _step < 0)
        return;
      Finding finding = device::collect(_rows);
      const dim_t step = _step;
      _step = -1;
      if (finding.empty())
        return;
      if (batch_offset)
        for (auto& row : finding.rows)
          if (row < static_cast<dim_t>(batch_offset->size()))
            row = (*batch_offset)[row];
      _attempt->report(_where, step, finding);
    }

    static const std::vector<size_t>& inject_nan_checks() {
      static const auto list = read_list_from_env("CT2_XPU_TEST_INJECT_NAN_CHECK");
      return list;
    }

    static std::atomic<size_t> gemms{0};

    bool test_inject_gemm() {
      static const auto list = read_list_from_env("CT2_XPU_TEST_INJECT_GEMM");
      return !list.empty() && listed(list, ++gemms);
    }

    static std::atomic<size_t> checks{0};

    void check(const StorageView& x, const char* where) {
      Attempt* attempt = Attempt::current();
      if (!attempt || x.device() != Device::XPU || x.empty())
        return;
      if (listed(inject_nan_checks(), ++checks))
        device::inject_nan(const_cast<void*>(x.buffer()), x.dtype());
      device::enqueue_check(x.buffer(), x.dtype(), 1, x.size());
      Finding finding = device::collect(1);
      // x is checked as a single row, which says nothing about batch items.
      finding.rows.clear();
      if (!finding.empty())
        attempt->report(where, -1, finding);
    }

    // True when some block of 1 to 16 tokens repeats back to back enough times to cover
    // at least 24 tokens (and at least 4 copies). Whisper's own loops look like that, and
    // so does a beam that a bad step steered into one.
    static bool has_loop(const std::vector<size_t>& tokens) {
      const size_t n = tokens.size();
      for (size_t period = 1; period <= 16 && 2 * period <= n; ++period) {
        const size_t copies = std::max<size_t>(4, (24 + period - 1) / period);
        const size_t needed = (copies - 1) * period;
        size_t run = 0;
        for (size_t i = period; i < n; ++i) {
          run = (tokens[i] == tokens[i - period]) ? run + 1 : 0;
          if (run >= needed)
            return true;
        }
      }
      return false;
    }

    const char* suspicion(const std::vector<size_t>& tokens, size_t max_length) {
      if (max_length > 0 && tokens.size() >= max_length)
        return "maxlen";
      if (has_loop(tokens) || test_force_suspect())
        return "repeat";
      return nullptr;
    }

#ifndef CT2_WITH_SYCL
    namespace device {
      void enqueue_check(const void*, DataType, dim_t, dim_t) {}
      Finding collect(dim_t) { return {}; }
      uint32_t* gemm_fault_word() { return nullptr; }
      void clear_gemm_fault_word() {}
      std::string describe_gemm(uint32_t) { return {}; }
      void inject_nan(void*, DataType) {}
      void push_forced_sync() {}
      void pop_forced_sync() {}
    }
#endif

  }
}
