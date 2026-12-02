#include "fault_recovery.h"

#include <algorithm>
#include <atomic>
#include <sstream>

#include <spdlog/spdlog.h>

#include "ctranslate2/ops/slide.h"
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

    int step_retries() {
      static const int n = std::max(0, read_int_from_env("CT2_XPU_RECOVERY_STEP_RETRIES", 3));
      return n;
    }

    void Finding::merge(const Finding& other) {
      values = values || other.values;
      rows.insert(rows.end(), other.rows.begin(), other.rows.end());
      gemm |= other.gemm;
      if (!gemm_first)
        gemm_first = other.gemm_first;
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
          + device::describe_gemm(finding.gemm, finding.gemm_first) + ")";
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

    void Attempt::record_step(const Finding& finding) {
      _step_rows.insert(_step_rows.end(), finding.rows.begin(), finding.rows.end());
      _step_gemm |= finding.gemm;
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

    bool StepCheck::collect(const std::vector<dim_t>* batch_offset,
                            const std::function<bool()>& undo) {
      if (!_attempt || _step < 0)
        return false;
      Finding finding = device::collect(_rows);
      const dim_t step = _step;
      _step = -1;

      if (finding.empty()) {
        if (_tries > 0) {
          log_recovered(std::string(_where) + ": step " + std::to_string(step)
                        + " came out clean when computed again (try "
                        + std::to_string(_tries + 1) + ")");
          _attempt->record_step(_retried);
          _tries = 0;
          _retried = Finding();
        }
        return false;
      }

      if (batch_offset)
        for (auto& row : finding.rows)
          if (row < static_cast<dim_t>(batch_offset->size()))
            row = (*batch_offset)[row];

      // The first flagging GEMM ran within this step, or none flagged.
      const bool in_step = (finding.gemm_first >> 8) == 0
        || (finding.gemm_first >> 8) > _gemms_before;
      // A Final attempt that already kept a failed step carries its bad values on in the
      // decoder state: later steps would fail again however often they are computed.
      if (in_step && !_attempt->faulted() && _tries < step_retries() && undo && undo()) {
        ++faults_seen;
        ++_tries;
        log_detail(describe(_where, step, finding) + "; computing the step again");
        _retried.merge(finding);
        return true;
      }

      // Out of tries, or the step cannot be undone: the attempt decides.
      finding.merge(_retried);
      _tries = 0;
      _retried = Finding();
      _attempt->report(_where, step, finding);
      return false;
    }

    void StepCheck::begin_step() {
      if (_attempt)
        _gemms_before = device::gemms_since_read();
    }

    void StepUndo::record(StepCheck& check,
                          const State& state,
                          const StorageView& ids,
                          const StorageView* scores) {
      _recorded = check.active();
      if (!_recorded)
        return;
      check.begin_step();
      _entries.clear();
      for (const auto& pair : state) {
        const StorageView& x = pair.second;
        _entries.emplace(pair.first, Entry{x.shape(), x.dtype(), x.device(),
                                           x.empty() ? nullptr : x.buffer()});
      }
      _ids = ids;
      _has_scores = scores != nullptr;
      if (scores)
        _scores = *scores;
    }

    // The axis along which x grew from the recorded shape, or -1 when it did not grow
    // along exactly one axis.
    static dim_t grown_axis(const Shape& before, const Shape& after) {
      if (before.size() != after.size())
        return -1;
      dim_t axis = -1;
      for (size_t i = 0; i < before.size(); ++i) {
        if (after[i] == before[i])
          continue;
        if (after[i] < before[i] || axis >= 0)
          return -1;
        axis = static_cast<dim_t>(i);
      }
      return axis;
    }

    bool StepUndo::restore(State& state, StorageView& ids, StorageView* scores) const {
      if (!_recorded || (scores != nullptr) != _has_scores)
        return false;

      // First decide, then change anything.
      struct Trim {
        StorageView* x;
        dim_t axis;
        dim_t size;  // what is kept along axis
      };
      std::vector<Trim> trims;
      std::vector<std::string> created;
      std::vector<std::pair<StorageView*, const Entry*>> emptied;
      for (auto& pair : state) {
        StorageView& x = pair.second;
        const auto it = _entries.find(pair.first);
        if (it == _entries.end()) {
          created.push_back(pair.first);
          continue;
        }
        const Entry& before = it->second;
        if (!before.buffer) {
          if (!x.empty())
            emptied.emplace_back(&x, &before);
          continue;
        }
        if (x.empty())
          return false;
        if (x.buffer() == before.buffer) {
          if (x.shape() != before.shape)
            return false;
          continue;
        }
        // A new buffer: only a cache with positions appended along one axis is undone.
        const dim_t axis = grown_axis(before.shape, x.shape());
        if (axis < 0 || x.dtype() != before.dtype || x.device() != before.device)
          return false;
        trims.push_back({&x, axis, before.shape[axis]});
      }
      for (const auto& pair : _entries)
        if (state.find(pair.first) == state.end())
          return false;  // the step removed an entry: nothing to rebuild it from

      // The old positions are a copy of the old contents, which the step did not write.
      for (const auto& trim : trims) {
        StorageView kept(trim.x->dtype(), trim.x->device());
        ops::Slide(trim.axis, 0, trim.size)(*trim.x, kept);
        *trim.x = std::move(kept);
      }
      for (auto& [x, before] : emptied)
        *x = StorageView(before->dtype, before->device);
      for (const auto& name : created)
        state.erase(name);

      ids = _ids;
      if (scores)
        *scores = _scores;
      return true;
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
      uint32_t* gemm_fault_word(uint32_t*) { return nullptr; }
      void clear_gemm_fault_word() {}
      uint32_t gemms_since_read() { return 0; }
      std::string describe_gemm(uint32_t, uint32_t) { return {}; }
      void inject_nan(void*, DataType) {}
      void push_forced_sync() {}
      void pop_forced_sync() {}
    }
#endif

  }
}
