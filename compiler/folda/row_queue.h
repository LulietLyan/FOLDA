#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace folda {
class RowQueue {
  using Body = std::function<void(int, int)>;
  struct Job {
    Body body;
    int next = 0, rows = 0, worker_first = 0, requested = 0;
    uint64_t order = 0;
  } jobs[2];
  int grain;
  int cuts = 0;
  uint64_t sequence = 0;
  bool stop = false;
  std::mutex mutex;
  std::condition_variable posted, finished;
  std::thread worker;

  int execute(Job &job, std::unique_lock<std::mutex> &lock, bool background) {
    int first = job.next;
    int count = std::min(grain, job.rows - first);
    if (background)
      job.worker_first = first;
    job.next += count;
    lock.unlock();
    job.body(first, count);
    lock.lock();
    if (background) {
      job.worker_first = job.rows;
      if (job.requested && job.next >= job.requested)
        finished.notify_one();
    }
    return count;
  }

  void run() {
    std::unique_lock lock(mutex);
    while (!stop) {
      Job *oldest = nullptr;
      for (auto &job : jobs)
        if (job.next < job.rows && (!oldest || job.order < oldest->order))
          oldest = &job;
      if (oldest)
        execute(*oldest, lock, true);
      else
        posted.wait(lock);
    }
  }

public:
  explicit RowQueue(int chunk) : grain(chunk), worker([this] { run(); }) {
    if (grain <= 0)
      std::abort();
  }
  ~RowQueue() {
    {
      std::lock_guard lock(mutex);
      stop = true;
      posted.notify_one();
    }
    worker.join();
  }

  void submit(int bank, int rows, Body body) {
    std::lock_guard lock(mutex);
    if (bank < 0 || bank > 1 || jobs[bank].body || rows <= 0)
      std::abort();
    jobs[bank] = {std::move(body), 0, rows, rows, 0, ++sequence};
    posted.notify_one();
  }

  int join(int bank, bool assist, int stop) {
    std::unique_lock lock(mutex);
    if (bank < 0 || bank > 1 || !jobs[bank].body || stop <= 0 || stop > jobs[bank].rows)
      std::abort();
    auto &job = jobs[bank];
    int taken = 0;
    while (assist && job.next < stop)
      taken += execute(job, lock, false);
    job.requested = stop;
    finished.wait(lock, [&] { return std::min(job.next, job.worker_first) >= stop; });
    job.requested = 0;
    if (stop == job.rows)
      job.body = nullptr;
    return taken;
  }

  template <typename Consumer>
  int consume(int bank, int rows, bool assist, int stripe, Consumer read) {
    int taken = 0;
    for (int start = 0; start < rows;) {
      int stop = rows;
      {
        std::lock_guard lock(mutex);
        if (bank < 0 || bank > 1 || !jobs[bank].body || jobs[bank].rows != rows || stripe <= 0)
          std::abort();
        const auto &job = jobs[bank];
        int ready = std::min(job.next, job.worker_first);
        int boundary = ready / stripe * stripe;
        if (ready < rows && boundary > start) {
          stop = boundary;
          ++cuts;
        }
      }
      taken += join(bank, assist, stop);
      read(start, stop - start);
      start = stop;
    }
    return taken;
  }

  int take_cuts() { return std::exchange(cuts, 0); }
};
}
