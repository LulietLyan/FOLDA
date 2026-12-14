#pragma once
#include "matrix.h"
#include <dispatch/dispatch.h>
#include <cstdlib>

namespace folda::rows {
struct Step {
  int op, first, count, offset, bank;
};

__arm_new("za") __arm_locally_streaming
    __attribute__((noinline)) static inline void pack(int m, int k, float *x, float *tmp,
                                                      float *gain, float *scale) {
  transpose<true>(m, k, x, tmp, gain, scale);
}

// Workers own whole 16-row groups. A 4x4 transpose preserves each lane's
// operation sequence and writes the layout consumed by product<...,true>.
struct Pack {
  int count, k, lane, workers;
  float *x, *tmp, *gain, *scale;
  static void run(void *ptr) {
    auto &job = *static_cast<Pack *>(ptr);
    const int k = job.k;
    for (int r = 16 * job.lane; r < job.count; r += 16 * job.workers) {
      auto src = job.x + r * k;
      auto scales = job.scale + r;
      inverse_rms(16, k, src, scales);
      for (int h = 0; h < k; h += 4) {
        auto g = vld1q_f32(job.gain + h);
        for (int j = 0; j < 16; j += 4) {
          auto row = [&](int i) {
            return vmulq_f32(vmulq_n_f32(vld1q_f32(src + (i + j) * k + h), scales[i + j]), g);
          };
          auto a = vtrnq_f32(row(0), row(1));
          auto b = vtrnq_f32(row(2), row(3));
          auto dst = job.tmp + r * k + 16 * h + j;
          for (int l = 0; l < 2; ++l) {
            vst1q_f32(dst + 16 * l, vcombine_f32(vget_low_f32(a.val[l]), vget_low_f32(b.val[l])));
            vst1q_f32(dst + 16 * l + 32,
                      vcombine_f32(vget_high_f32(a.val[l]), vget_high_f32(b.val[l])));
          }
        }
      }
    }
  }
};

// Trusted row_graph.projections plans. Each of the two outstanding jobs
// owns its descriptors through its join, independently of scratch reuse.
inline void project(int m, int k, int n, int branches, int workers, int ne, Step *steps, float *x,
                    float *gain, float *weights, float *y, float *work) {
  if (m <= 0 || m % 16 || k <= 0 || k % 64 || n <= 0 || n % 64 || branches <= 0 || workers < 0 ||
      workers > 3 || svcntsw() != 16)
    std::abort();
  auto base = work + m;
  if (!ne) {
    int width = branches * n;
    normalize({m, k, width, x, weights, gain, y, nullptr, nullptr}, base, work);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, width, k, 1, base, k, weights, width,
                0, y, width);
    return;
  }
  dispatch_group_t groups[2];
  dispatch_queue_t lanes[3];
  Pack jobs[2][3];
  if (workers) {
    auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (auto &g : groups)
      g = dispatch_group_create();
    for (int w = 0; w < workers; ++w)
      lanes[w] = dispatch_queue_create_with_target("folda.pack", DISPATCH_QUEUE_SERIAL, queue);
  } else {
    inverse_rms(m, k, x, work);
  }
  for (int z = 0; z < ne; ++z) {
    auto [op, a, count, offset, bank] = steps[z];
    auto p = base + offset;
    if (op == -2) {
      dispatch_group_wait(groups[bank], DISPATCH_TIME_FOREVER);
    } else if (op >= 0) {
      product<true, false, true>(count, k, n, k, nullptr, weights + op * k * n,
                                 y + (op * m + a) * n, p);
    } else if (!workers) {
      pack(count, k, x + a * k, p, gain, work + a);
    } else {
      for (int w = 0; w < workers; ++w) {
        auto job = &jobs[bank][w];
        *job = {count, k, w, workers, x + a * k, p, gain, work + a};
        dispatch_group_async_f(groups[bank], lanes[w], job, Pack::run);
      }
    }
  }
  if (workers) {
    for (auto g : groups)
      dispatch_release(g);
    for (int w = 0; w < workers; ++w)
      dispatch_release(lanes[w]);
  }
}
} // namespace folda::rows
