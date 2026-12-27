// A small static work-sharing loop. Results never depend on the thread count: work is split into
// indexed chunks and each chunk writes only to its own output range.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace volsurf {

/// Calls ``body(begin, end)`` over [0, n) in blocks of ``grain`` on up to ``threads`` threads
/// (0 = all hardware threads). The first exception thrown by a block is rethrown to the caller.
template <class Body>
void parallel_for(std::size_t n, std::size_t grain, unsigned threads, Body&& body) {
  if (n == 0) return;
  grain = std::max<std::size_t>(grain, 1);
  if (threads == 0) threads = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t blocks = (n + grain - 1) / grain;
  const auto workers = static_cast<unsigned>(std::min<std::size_t>(threads, blocks));
  if (workers <= 1) {
    body(std::size_t{0}, n);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&]() {
    for (;;) {
      const std::size_t b = next.fetch_add(1, std::memory_order_relaxed);
      if (b >= blocks) return;
      try {
        body(b * grain, std::min(n, (b + 1) * grain));
      } catch (...) {
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) error = std::current_exception();
        next.store(blocks, std::memory_order_relaxed);
      }
    }
  };
  {
    std::vector<std::jthread> pool;
    pool.reserve(workers - 1);
    for (unsigned i = 1; i < workers; ++i) pool.emplace_back(work);
    work();
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace volsurf
