#include "gemm.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <functional>
#include <limits>
#include <arm_neon.h>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifndef FOLDA_SME_PEAK_FLOPS_PER_NS
#define FOLDA_SME_PEAK_FLOPS_PER_NS 2500.0
#endif
#ifndef FOLDA_GEMV_PEAK_FLOPS_PER_NS
#define FOLDA_GEMV_PEAK_FLOPS_PER_NS 80.0
#endif
#ifndef FOLDA_NEON_PEAK_FLOPS_PER_NS
#define FOLDA_NEON_PEAK_FLOPS_PER_NS 600.0
#endif
#ifndef FOLDA_MEMORY_BANDWIDTH_BYTES_PER_NS
#define FOLDA_MEMORY_BANDWIDTH_BYTES_PER_NS 120.0
#endif
#ifndef FOLDA_KBLOCK_CACHE_BYTES
#define FOLDA_KBLOCK_CACHE_BYTES (512 * 1024)
#endif
#ifndef FOLDA_WORKING_SET_HALF_BYTES
#define FOLDA_WORKING_SET_HALF_BYTES (450 * 1024 * 1024)
#endif
#ifndef FOLDA_WORKING_SET_ALPHA
#define FOLDA_WORKING_SET_ALPHA 3.5
#endif
#ifndef FOLDA_DRAM_SATURATION_WORKERS
#define FOLDA_DRAM_SATURATION_WORKERS 3.75
#endif
#ifndef FOLDA_CORE_SATURATION_WORKERS
#define FOLDA_CORE_SATURATION_WORKERS 8.0
#endif
#ifndef FOLDA_TEAM_CONTENTION
#define FOLDA_TEAM_CONTENTION 0.20
#endif
#ifndef FOLDA_CACHE_OVERFLOW_STALL
#define FOLDA_CACHE_OVERFLOW_STALL 0.0
#endif
#ifndef FOLDA_REUSE_VISIT_STALL
#define FOLDA_REUSE_VISIT_STALL 0.005
#endif
#ifndef FOLDA_GEMV_M1_CHAIN_NS
#define FOLDA_GEMV_M1_CHAIN_NS 0.15
#endif
#ifndef FOLDA_GEMV_N1_CHAIN_NS
#define FOLDA_GEMV_N1_CHAIN_NS 4.0
#endif
#ifndef FOLDA_PACK_A_NS_PER_BYTE
#define FOLDA_PACK_A_NS_PER_BYTE 0.03
#endif
#ifndef FOLDA_LIVE_PEAK_FLOPS_PER_NS
#define FOLDA_LIVE_PEAK_FLOPS_PER_NS 80.0
#endif
#ifndef FOLDA_TEAM_WAKE_NS
#define FOLDA_TEAM_WAKE_NS 1500.0
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#ifdef FOLDA_BIND_TEAM
#include <sched.h>
#endif
#endif

static bool supports_sme() {
#ifdef __APPLE__
  int v = 0;
  size_t bytes = sizeof(v);
  return !sysctlbyname("hw.optional.arm.FEAT_SME", &v, &bytes, nullptr, 0) && v;
#elif defined(HWCAP2_SME) && defined(HWCAP2_SME_F32F32)
  const unsigned long required = HWCAP2_SME | HWCAP2_SME_F32F32;
  return (getauxval(AT_HWCAP2) & required) == required;
#else
  return false;
#endif
}

int folda_sme_lanes() {
  static const bool enabled = supports_sme();
  return enabled ? folda_streaming_width() : 0;
}

namespace {
int ceil_div(int x, int w) { return 1 + (x - 1) / w; }

// Destination is [panels, K, W]. Zero-fill the last panel only.
// M=1 GEMV only reads the live row. Keep a compact K vector instead of a
// padded 32-wide panel so decode does not write 31 unused rows on every call.
void pack_decode_row(float *out, const float *a, int lda, int k, int ta) {
  if (!ta) {
    if (lda == k) {
      std::memcpy(out, a, sizeof(float) * size_t(k));
      return;
    }
    for (int p = 0; p < k; ++p)
      out[p] = a[p];
    return;
  }
  for (int p = 0; p < k; ++p)
    out[p] = a[size_t(p) * lda];
}

void pack(float *out, const float *x, size_t stride, int d, int k, int w, bool rows) {
  for (int panel = 0; panel < ceil_div(d, w); ++panel) {
    int start = panel * w, r = std::min(w, d - start);
    auto base = x + (rows ? start * stride : start);
    if (r < w)
      std::fill_n(out, size_t(k) * w, 0.f);
    if (!rows) {
      for (int p = 0; p < k; ++p)
        std::memcpy(out + size_t(p) * w, base + p * stride, sizeof(float) * r);
    } else {
      int i = 0;
      for (; i + 4 <= r; i += 4) {
        int p = 0;
        for (; p + 4 <= k; p += 4) {
          auto src = base + i * stride + p;
          auto a = vld1q_f32(src), b = vld1q_f32(src + stride);
          auto c = vld1q_f32(src + 2 * stride), e = vld1q_f32(src + 3 * stride);
          auto ab = vzipq_f32(a, b), ce = vzipq_f32(c, e);
          auto dst = out + size_t(p) * w + i;
          for (int h = 0; h < 2; ++h) {
            auto u = ab.val[h], v = ce.val[h];
            vst1q_f32(dst + 2 * h * w, vcombine_f32(vget_low_f32(u), vget_low_f32(v)));
            vst1q_f32(dst + (2 * h + 1) * w, vcombine_f32(vget_high_f32(u), vget_high_f32(v)));
          }
        }
        for (; p < k; ++p)
          for (int j = i; j < i + 4; ++j)
            out[size_t(p) * w + j] = base[j * stride + p];
      }
      for (; i < r; ++i)
        for (int p = 0; p < k; ++p)
          out[size_t(p) * w + i] = base[i * stride + p];
    }
    out += size_t(k) * w;
  }
}

void neon(int k, int w, const float *a, const float *b, float *c, size_t ldc) {
  for (int i = 0; i < w; i += 8)
    for (int j = 0; j < w; j += 8) {
      float32x4_t lo[8] = {}, hi[8] = {};
      auto pa = a + i, pb = b + j;
      for (int p = 0; p < k; ++p, pa += w, pb += w) {
        auto u = vld1q_f32(pb), v = vld1q_f32(pb + 4);
#pragma clang loop unroll(full)
        for (int s = 0; s < 8; s += 4) {
          auto x = vld1q_f32(pa + s);
#define ROW(t)                                                                                     \
  lo[s + t] = vfmaq_laneq_f32(lo[s + t], u, x, t);                                                 \
  hi[s + t] = vfmaq_laneq_f32(hi[s + t], v, x, t)
          ROW(0);
          ROW(1);
          ROW(2);
          ROW(3);
#undef ROW
        }
      }
      for (int r = 0; r < 8; ++r) {
        vst1q_f32(c + (i + r) * ldc + j, lo[r]);
        vst1q_f32(c + (i + r) * ldc + j + 4, hi[r]);
      }
    }
}

static void store_scaled(float *dst, float sum, float alpha, float beta) {
  *dst = alpha * sum + (beta == 0.f ? 0.f : beta * *dst);
}

// Keep the same packed-panel contract for a non-SME device while avoiding
// padded vector work on a rectangular edge.  Full tiles use the vector
// microkernel above.  A tail is evaluated only over its valid rectangle.
void neon_rect(int k, int w, const float *a, const float *b, float *c,
               size_t ldc, int rows, int cols) {
  if (rows == w && cols == w) {
    neon(k, w, a, b, c, ldc);
    return;
  }
  int col = 0;
  for (; col + 4 <= cols; col += 4) {
    for (int r = 0; r < rows; ++r) {
      float32x4_t acc = vdupq_n_f32(0.f);
      const float *lhs = a + r;
      const float *rhs = b + col;
      for (int p = 0; p < k; ++p, lhs += w, rhs += w)
        acc = vfmaq_n_f32(acc, vld1q_f32(rhs), *lhs);
      vst1q_f32(c + size_t(r) * ldc + col, acc);
    }
  }
  for (; col < cols; ++col) {
    for (int r = 0; r < rows; ++r) {
      float sum = 0.f;
      for (int p = 0; p < k; ++p)
        sum += a[size_t(p) * w + r] * b[size_t(p) * w + col];
      c[size_t(r) * ldc + col] = sum;
    }
  }
}

// Live layout keeps the caller's row-major operands. It is the same FOLDA
// contract without 32-wide zero fill, so a short reduction or a narrow edge
// does not pay panel packing before the useful multiply.
void gemm_live(int m, int n, int k, int ta, const float *a, int lda, int tb,
               const float *b, int ldb, float *c, int ldc, float alpha,
               float beta, int workers, int id) {
  if (workers < 1)
    workers = 1;
  const int i0 = int(int64_t(m) * id / workers);
  const int i1 = int(int64_t(m) * (id + 1) / workers);
  auto aval = [&](int i, int p) -> float {
    return ta ? a[size_t(p) * lda + i] : a[size_t(i) * lda + p];
  };
  auto bval = [&](int p, int j) -> float {
    return tb ? b[size_t(j) * ldb + p] : b[size_t(p) * ldb + j];
  };
  const bool nn = !ta && !tb;
  const bool direct = alpha == 1.f && beta == 0.f;
  for (int i = i0; i < i1;) {
    if (nn && i + 4 <= i1) {
      int j = 0;
      for (; j + 8 <= n; j += 8) {
        float32x4_t c00 = vdupq_n_f32(0.f), c01 = vdupq_n_f32(0.f);
        float32x4_t c10 = vdupq_n_f32(0.f), c11 = vdupq_n_f32(0.f);
        float32x4_t c20 = vdupq_n_f32(0.f), c21 = vdupq_n_f32(0.f);
        float32x4_t c30 = vdupq_n_f32(0.f), c31 = vdupq_n_f32(0.f);
        const float *a0 = a + size_t(i) * lda;
        const float *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
        for (int p = 0; p < k; ++p) {
          const float *bp = b + size_t(p) * ldb + j;
          float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4);
          c00 = vfmaq_n_f32(c00, b0, a0[p]);
          c01 = vfmaq_n_f32(c01, b1, a0[p]);
          c10 = vfmaq_n_f32(c10, b0, a1[p]);
          c11 = vfmaq_n_f32(c11, b1, a1[p]);
          c20 = vfmaq_n_f32(c20, b0, a2[p]);
          c21 = vfmaq_n_f32(c21, b1, a2[p]);
          c30 = vfmaq_n_f32(c30, b0, a3[p]);
          c31 = vfmaq_n_f32(c31, b1, a3[p]);
        }
        float *d0 = c + size_t(i) * ldc + j;
        float *d1 = d0 + ldc, *d2 = d1 + ldc, *d3 = d2 + ldc;
        if (direct) {
          vst1q_f32(d0, c00);
          vst1q_f32(d0 + 4, c01);
          vst1q_f32(d1, c10);
          vst1q_f32(d1 + 4, c11);
          vst1q_f32(d2, c20);
          vst1q_f32(d2 + 4, c21);
          vst1q_f32(d3, c30);
          vst1q_f32(d3 + 4, c31);
        } else {
          float tmp[8];
          auto store_row = [&](float *dst, float32x4_t lo, float32x4_t hi) {
            vst1q_f32(tmp, lo);
            vst1q_f32(tmp + 4, hi);
            for (int t = 0; t < 8; ++t)
              store_scaled(dst + t, tmp[t], alpha, beta);
          };
          store_row(d0, c00, c01);
          store_row(d1, c10, c11);
          store_row(d2, c20, c21);
          store_row(d3, c30, c31);
        }
      }
      for (; j + 4 <= n; j += 4) {
        float32x4_t c0 = vdupq_n_f32(0.f), c1 = vdupq_n_f32(0.f);
        float32x4_t c2 = vdupq_n_f32(0.f), c3 = vdupq_n_f32(0.f);
        const float *a0 = a + size_t(i) * lda;
        const float *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
        for (int p = 0; p < k; ++p) {
          const float32x4_t bv = vld1q_f32(b + size_t(p) * ldb + j);
          c0 = vfmaq_n_f32(c0, bv, a0[p]);
          c1 = vfmaq_n_f32(c1, bv, a1[p]);
          c2 = vfmaq_n_f32(c2, bv, a2[p]);
          c3 = vfmaq_n_f32(c3, bv, a3[p]);
        }
        float *d0 = c + size_t(i) * ldc + j;
        float *d1 = d0 + ldc, *d2 = d1 + ldc, *d3 = d2 + ldc;
        if (direct) {
          vst1q_f32(d0, c0);
          vst1q_f32(d1, c1);
          vst1q_f32(d2, c2);
          vst1q_f32(d3, c3);
        } else {
          float tmp[4];
          auto store_row = [&](float *dst, float32x4_t acc) {
            vst1q_f32(tmp, acc);
            for (int t = 0; t < 4; ++t)
              store_scaled(dst + t, tmp[t], alpha, beta);
          };
          store_row(d0, c0);
          store_row(d1, c1);
          store_row(d2, c2);
          store_row(d3, c3);
        }
      }
      for (; j < n; ++j) {
        for (int r = 0; r < 4; ++r) {
          float sum = 0.f;
          const float *ar = a + size_t(i + r) * lda;
          for (int p = 0; p < k; ++p)
            sum += ar[p] * b[size_t(p) * ldb + j];
          store_scaled(c + size_t(i + r) * ldc + j, sum, alpha, beta);
        }
      }
      i += 4;
      continue;
    }
    int j = 0;
    if (nn) {
      const float *ar = a + size_t(i) * lda;
      for (; j + 4 <= n; j += 4) {
        float32x4_t acc = vdupq_n_f32(0.f);
        for (int p = 0; p < k; ++p)
          acc = vfmaq_n_f32(acc, vld1q_f32(b + size_t(p) * ldb + j), ar[p]);
        float *dst = c + size_t(i) * ldc + j;
        if (direct) {
          vst1q_f32(dst, acc);
        } else {
          float tmp[4];
          vst1q_f32(tmp, acc);
          for (int t = 0; t < 4; ++t)
            store_scaled(dst + t, tmp[t], alpha, beta);
        }
      }
    }
    for (; j < n; ++j) {
      float sum = 0.f;
      for (int p = 0; p < k; ++p)
        sum += aval(i, p) * bval(p, j);
      store_scaled(c + size_t(i) * ldc + j, sum, alpha, beta);
    }
    ++i;
  }
}

// Packed GEMV keeps the FOLDA panel layout and stays off the SME streaming
// path. Decode-like shapes are bandwidth-bound, so the inner loop uses NEON
// FMAs across a packed panel instead of a scalar stride-w reduction.
void gemv_packed(int m, int n, int k, int w, const float *a, const float *b,
                 float *c, size_t ldc, float alpha, float beta, int workers,
                 int id) {
  if (workers < 1)
    workers = 1;
  if (m == 1) {
    const int panels = (n + w - 1) / w;
    const int first = int(int64_t(panels) * id / workers);
    const int last = int(int64_t(panels) * (id + 1) / workers);
    const float *x = a;
    const bool direct = alpha == 1.f && beta == 0.f;
    for (int panel = first; panel < last; ++panel) {
      const int cols = std::min(w, n - panel * w);
      const float *rhs = b + size_t(panel) * k * w;
      float32x4_t acc[8];
      for (int t = 0; t < 8; ++t)
        acc[t] = vdupq_n_f32(0.f);
      int p = 0;
      for (; p + 4 <= k; p += 4) {
        __builtin_prefetch(rhs + size_t(p + 8) * w);
        for (int u = 0; u < 4; ++u) {
          const float xv = x[p + u];
          const float *bp = rhs + size_t(p + u) * w;
          for (int t = 0; t < 8; ++t)
            acc[t] = vfmaq_n_f32(acc[t], vld1q_f32(bp + 4 * t), xv);
        }
      }
      for (; p < k; ++p) {
        const float xv = x[p];
        const float *bp = rhs + size_t(p) * w;
        for (int t = 0; t < 8; ++t)
          acc[t] = vfmaq_n_f32(acc[t], vld1q_f32(bp + 4 * t), xv);
      }
      if (direct && cols == w) {
        for (int t = 0; t < 8; ++t)
          vst1q_f32(c + panel * w + 4 * t, acc[t]);
      } else {
        float tmp[32];
        for (int t = 0; t < 8; ++t)
          vst1q_f32(tmp + 4 * t, acc[t]);
        for (int col = 0; col < cols; ++col)
          store_scaled(c + panel * w + col, tmp[col], alpha, beta);
      }
    }
    return;
  }
  if (n == 1) {
    const int panels = (m + w - 1) / w;
    const int first = int(int64_t(panels) * id / workers);
    const int last = int(int64_t(panels) * (id + 1) / workers);
    const float *y = b;
    const bool direct = alpha == 1.f && beta == 0.f;
    for (int panel = first; panel < last; ++panel) {
      const int rows = std::min(w, m - panel * w);
      const float *lhs = a + size_t(panel) * k * w;
      int r = 0;
      for (; r + 8 <= rows; r += 8) {
        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
        for (int p = 0; p < k; ++p) {
          const float yv = y[size_t(p) * w];
          const float *lp = lhs + size_t(p) * w + r;
          __builtin_prefetch(lp + w);
          acc0 = vfmaq_n_f32(acc0, vld1q_f32(lp), yv);
          acc1 = vfmaq_n_f32(acc1, vld1q_f32(lp + 4), yv);
        }
        float *dst = c + size_t(panel * w + r) * ldc;
        if (direct && ldc == 1) {
          vst1q_f32(dst, acc0);
          vst1q_f32(dst + 4, acc1);
        } else {
          float tmp[8];
          vst1q_f32(tmp, acc0);
          vst1q_f32(tmp + 4, acc1);
          for (int t = 0; t < 8; ++t)
            store_scaled(c + size_t(panel * w + r + t) * ldc, tmp[t], alpha,
                         beta);
        }
      }
      for (; r + 4 <= rows; r += 4) {
        float32x4_t acc = vdupq_n_f32(0.f);
        for (int p = 0; p < k; ++p)
          acc = vfmaq_n_f32(acc, vld1q_f32(lhs + size_t(p) * w + r),
                            y[size_t(p) * w]);
        if (direct && ldc == 1) {
          vst1q_f32(c + panel * w + r, acc);
        } else {
          float tmp[4];
          vst1q_f32(tmp, acc);
          for (int t = 0; t < 4; ++t)
            store_scaled(c + size_t(panel * w + r + t) * ldc, tmp[t], alpha,
                         beta);
        }
      }
      for (; r < rows; ++r) {
        float sum = 0.f;
        for (int p = 0; p < k; ++p)
          sum += lhs[size_t(p) * w + r] * y[size_t(p) * w];
        store_scaled(c + size_t(panel * w + r) * ldc, sum, alpha, beta);
      }
    }
    return;
  }
  for (int i = 0; i < m; ++i) {
    const int aip = i / w, ai = i % w;
    const float *lhs = a + size_t(aip) * k * w + ai;
    for (int j = 0; j < n; ++j) {
      const int bjp = j / w, bj = j % w;
      const float *rhs = b + size_t(bjp) * k * w + bj;
      float sum = 0.f;
      for (int p = 0; p < k; ++p)
        sum += lhs[size_t(p) * w] * rhs[size_t(p) * w];
      store_scaled(c + size_t(i) * ldc + j, sum, alpha, beta);
    }
  }
}

// Compute one output tile, optionally reducing K in cache-sized blocks. The
// accumulator remains private to the worker and is written to C once, so a
// K-block plan changes the resident working set without changing the output
// lifecycle contract.
void compute_tile(int k, int k_block, int w, bool sme, const float *lhs,
                  const float *rhs, float *dst, size_t ldc, int rows, int cols,
                  float alpha, float beta, float *tmp, float *acc) {
  const bool edge = rows < w || cols < w;
  const bool direct = rows == w && cols == w && alpha == 1.f && beta == 0.f;
  if (k_block <= 0 || k_block >= k) {
    if (sme && edge && alpha == 1.f && beta == 0.f)
      folda_outer_rect(k, lhs, rhs, dst, int(ldc), rows, cols);
    else if (sme)
      folda_outer(k, lhs, rhs, direct ? dst : tmp, direct ? int(ldc) : w);
    else
      neon_rect(k, w, lhs, rhs, direct ? dst : tmp, direct ? ldc : w, rows, cols);
    if (!direct && !(sme && edge && alpha == 1.f && beta == 0.f))
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
          auto &v = dst[size_t(r) * ldc + c];
          v = alpha * tmp[r * w + c] + (beta == 0.f ? 0.f : beta * v);
        }
    return;
  }

  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      acc[r * w + c] = 0.f;
  for (int k0 = 0; k0 < k; k0 += k_block) {
    const int depth = std::min(k_block, k - k0);
    const float *aa = lhs + size_t(k0) * w;
    const float *bb = rhs + size_t(k0) * w;
    if (sme && edge)
      folda_outer_rect(depth, aa, bb, tmp, w, rows, cols);
    else if (sme)
      folda_outer(depth, aa, bb, tmp, w);
    else
      neon_rect(depth, w, aa, bb, tmp, w, rows, cols);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        acc[r * w + c] += tmp[r * w + c];
  }
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      auto &v = dst[size_t(r) * ldc + c];
      v = alpha * acc[r * w + c] + (beta == 0.f ? 0.f : beta * v);
    }
}
} // namespace

struct WorkerTeam {
  std::mutex mutex;
  std::condition_variable start, done;
  std::vector<std::thread> threads;
  std::function<void(int)> job;
  size_t epoch = 0;
  int active = 0;
  int finished = 0;
  bool stopping = false;

  ~WorkerTeam() {
    shutdown();
  }

  void ensure(int count) {
    if (count <= 0)
      return;
    std::unique_lock<std::mutex> lock(mutex);
    while (int(threads.size()) < count - 1) {
      int id = int(threads.size()) + 1;
      threads.emplace_back([this, id] { worker(id); });
    }
  }

  void run(int count, std::function<void(int)> fn) {
    ensure(count);
    {
      std::unique_lock<std::mutex> lock(mutex);
      job = std::move(fn);
      active = count;
      finished = 0;
      ++epoch;
      start.notify_all();
    }
    // Preserve the original execution contract. The caller is worker 0 and
    // persistent background workers own IDs 1..count-1.
    std::function<void(int)> local;
    {
      std::unique_lock<std::mutex> lock(mutex);
      local = job;
    }
    if (local)
      local(0);
    {
      std::unique_lock<std::mutex> lock(mutex);
      ++finished;
      if (finished == active)
        done.notify_one();
      done.wait(lock, [this, count] { return finished == count; });
      active = 0;
      job = nullptr;
    }
  }

  void worker(int id) {
    size_t seen = 0;
    for (;;) {
      std::function<void(int)> local;
      {
        std::unique_lock<std::mutex> lock(mutex);
        start.wait(lock, [this, &seen] { return stopping || epoch > seen; });
        if (stopping)
          return;
        seen = epoch;
        if (id < active)
          local = job;
      }
      if (local)
        local(id);
      if (local) {
        std::unique_lock<std::mutex> lock(mutex);
        ++finished;
        if (finished == active)
          done.notify_one();
      }
    }
  }

  void shutdown() {
    {
      std::unique_lock<std::mutex> lock(mutex);
      if (stopping)
        return;
      stopping = true;
      start.notify_all();
    }
    for (auto &thread : threads)
      if (thread.joinable())
        thread.join();
    threads.clear();
  }
};

struct FoldaGemm {
  int m, n, k, w, mr, nr;
  std::vector<float> a, b;
  const float *b_raw = nullptr;
  int b_ld = 0, b_tb = 0;
  WorkerTeam team;
  int cached_max_workers = 0, cached_lifecycle = -1;
  int cached_workers = 0, cached_matrix = 0, cached_axis = 0, cached_parts = 0;
  int cached_k_block = 0;
  bool init(int rows, int cols, int depth, int tb, const float *x, int ld, bool bank = false) {
    if (rows <= 0 || cols <= 0 || depth <= 0 || unsigned(tb) > 1 || !x || ld < (tb ? depth : cols))
      return false;
    m = rows;
    n = cols;
    k = depth;
    w = std::max(8, 2 * folda_sme_lanes());
    mr = ceil_div(m, w);
    nr = ceil_div(n, w);
    if (size_t(mr) * nr > INT32_MAX)
      return false;
    if (!bank)
      a.resize(size_t(mr) * k * w);
    b.resize(size_t(nr) * k * w);
    pack(b.data(), x, ld, n, k, w, tb);
    b_raw = x;
    b_ld = ld;
    b_tb = tb;
    return true;
  }
};

FoldaGemm *folda_pack(int m, int n, int k, int tb, const float *b, int ldb) {
  try {
    auto plan = std::make_unique<FoldaGemm>();
    if (plan->init(m, n, k, tb, b, ldb))
      return plan.release();
  } catch (...) {
  }
  return nullptr;
}
FoldaGemm *folda_bank_nn(int m, int n, int k, const float *b, int ldb) {
  try {
    auto plan = std::make_unique<FoldaGemm>();
    if (plan->init(m, n, k, 0, b, ldb, true))
      return plan.release();
  } catch (...) {
  }
  return nullptr;
}

FoldaGemm *folda_bank(int m, int n, int k, const float *weight) {
  try {
    auto plan = std::make_unique<FoldaGemm>();
    if (plan->init(m, n, k, 1, weight, k, true))
      return plan.release();
  } catch (...) {
  }
  return nullptr;
}
void folda_free(FoldaGemm *plan) { delete plan; }

namespace {
struct Restore {
  int m, n, q, d;
  const double *decoder;
  const float *bias;
  float *output;

  void rows(const float *z, int start, int count, int base = 0) const {
    for (int h = 0; h < q; ++h) {
      int index[8], terms = 0;
      double weights[8];
      for (int j = 0; j < n / d; ++j) {
        auto scale = decoder[h * (n / d) + j];
        if (scale != 0.) {
          index[terms] = j * d;
          weights[terms++] = scale;
        }
      }
      auto offset = bias + h * d;
      for (int i = start; i < start + count; ++i) {
        auto dst = output + (size_t(h) * m + i) * d;
        auto src = z + size_t(i - base) * n;
        if (terms == 1 && weights[0] == 1.) {
          for (int l = 0; l < d; ++l)
            dst[l] = src[index[0] + l] + offset[l];
        } else {
          for (int l = 0; l < d; ++l) {
            double value = offset[l];
            for (int j = 0; j < terms; ++j)
              value += weights[j] * src[index[j] + l];
            dst[l] = float(value);
          }
        }
      }
    }
  }
};

int execute(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc, float alpha,
            float beta, int workers, int matrix, int axis, int parts, const Restore *restore,
            float *external = nullptr, int pitch = 0, int k_block = 0) {
  if (!plan || !a || !c || unsigned(ta) > 1 || workers < 1 || workers > 64 ||
      unsigned(matrix) > unsigned(workers) || unsigned(axis) > 7)
    return -1;
  auto &g = *plan;
  int w = g.w, total = g.mr * g.nr;
  if (axis != 7 && g.a.empty() != (external != nullptr))
    return -1;
  if (k_block < 0)
    return -1;
  if (k_block > g.k)
    k_block = g.k;
  if (axis != 7 && !external && g.a.size() < size_t(g.mr) * g.k * w)
    return -1;
  bool stream = axis == 4;
  if (stream && (!external || !restore || (matrix && matrix != workers)))
    return -1;
  auto left = external ? external : g.a.data();
  if (lda < (ta ? g.m : g.k) || ldc < g.n)
    return -1;
  if (axis == 7) {
    if (!g.b_raw || g.b_ld < (g.b_tb ? g.k : g.n))
      return -1;
    auto run_live = [&](int id) {
      gemm_live(g.m, g.n, g.k, ta, a, lda, g.b_tb, g.b_raw, g.b_ld, c, ldc,
                alpha, beta, workers, id);
    };
    if (workers == 1) {
      run_live(0);
    } else {
      try {
        g.team.run(workers, run_live);
      } catch (...) {
        return -3;
      }
    }
    if (restore)
      restore->rows(c, 0, g.m);
    return 0;
  }
  if (!external && axis != 2 && !stream) {
    if (axis == 6 && g.m == 1)
      pack_decode_row(left, a, lda, g.k, ta);
    else
      pack(left, a, lda, g.m, g.k, w, !ta);
  }
  if (axis == 6) {
    if (external) {
      if (g.m == 1)
        pack_decode_row(left, a, lda, g.k, ta);
      else
        pack(left, a, lda, g.m, g.k, w, !ta);
    }
    if (workers == 1) {
      gemv_packed(g.m, g.n, g.k, w, left, g.b.data(), c, ldc, alpha, beta, 1, 0);
    } else {
      try {
        g.team.run(workers, [&](int id) {
          gemv_packed(g.m, g.n, g.k, w, left, g.b.data(), c, ldc, alpha, beta,
                      workers, id);
        });
      } catch (...) {
        return -3;
      }
    }
    if (restore)
      restore->rows(c, 0, g.m);
    return 0;
  }
  // Restore a row panel as soon as it is complete under exclusive ownership.
  const bool local = axis == 2 || (workers == 1 && axis == 0);
  std::atomic<int64_t> next(0);
#if defined(__linux__) && defined(FOLDA_BIND_TEAM)
  // This pool uses only CPUs in the caller's allocation. Keep the calling
  // thread's affinity intact across calls, including partial launch failure.
  cpu_set_t original;
  int cpus[64], found = 0;
  if (sched_getaffinity(0, sizeof(original), &original))
    return -4;
  for (int i = 0; i < CPU_SETSIZE && found < workers; ++i)
    if (CPU_ISSET(i, &original))
      cpus[found++] = i;
  if (found < workers)
    return -4;
  std::atomic<bool> failed(false);
#endif
  auto run = [&](int id) {
#if defined(__linux__) && defined(FOLDA_BIND_TEAM)
    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(cpus[id], &target);
    if (sched_setaffinity(0, sizeof(target), &target)) {
      failed = true;
      return;
    }
#endif
    bool sme = id < matrix;
    int rank = sme ? id : id - matrix, count = sme ? matrix : workers - matrix;
    int base = sme ? 0 : parts, length = sme ? parts : total - parts;
    int first = base + int(int64_t(length) * rank / count);
    int last = base + int(int64_t(length) * (rank + 1) / count);
    // Keep tile scratch per worker instead of placing a fixed architectural
    // bound on the stack. The vectors are thread-local and therefore reused
    // by the persistent WorkerTeam after their first allocation.
    thread_local std::vector<float> tmp_storage, acc_storage;
    const size_t scratch = size_t(w) * w;
    if (tmp_storage.size() < scratch)
      tmp_storage.resize(scratch);
    if (acc_storage.size() < scratch)
      acc_storage.resize(scratch);
    float *tmp = tmp_storage.data();
    float *acc = acc_storage.data();
    if (axis == 2 || stream) {
      first = int(int64_t(g.mr) * id / workers) * g.nr;
      last = int(int64_t(g.mr) * (id + 1) / workers) * g.nr;
    }
    if (axis == 5) {
      // B-stationary topology. A worker owns a range of N panels and walks
      // all M panels while the packed B panel remains hot in the cache.
      int jfirst = int(int64_t(g.nr) * id / workers);
      int jlast = int(int64_t(g.nr) * (id + 1) / workers);
      for (int j = jfirst; j < jlast; ++j) {
        int cols = std::min(w, g.n - j * w);
        auto rhs = g.b.data() + size_t(j) * w * (pitch ? pitch : g.k);
        for (int i = 0; i < g.mr; ++i) {
          int rows = std::min(w, g.m - i * w);
          auto lhs = external ? left + size_t(id) * w * g.k
                              : left + size_t(i) * w * g.k;
          if (external)
            pack(lhs, a + size_t(i) * w * (ta ? 1 : lda), lda, rows, g.k, w, !ta);
          auto dst = c + size_t(i) * w * ldc + j * w;
          compute_tile(g.k, k_block, w, sme, lhs, rhs, dst, ldc, rows, cols,
                       alpha, beta, tmp, acc);
        }
      }
      return;
    }
    for (int t = first;;) {
      if (axis == 3) {
        auto ticket = next.fetch_add(1, std::memory_order_relaxed);
        if (ticket >= total)
          break;
        t = int(ticket);
      } else if (t >= last)
        break;
      int i = axis == 1 ? t % g.mr : t / g.nr, j = axis == 1 ? t / g.mr : t % g.nr;
      ++t;
      int rows = std::min(w, g.m - i * w), cols = std::min(w, g.n - j * w);
      auto lhs = left + size_t((axis == 2 || stream) ? id : i) * w * g.k;
      if ((axis == 2 || stream) && !j)
        pack(lhs, a + size_t(i) * w * (ta ? 1 : lda), lda, rows, g.k, w, !ta);
      auto rhs = g.b.data() + size_t(j) * w * (pitch ? pitch : g.k);
      auto panel = c + size_t(stream ? id : i) * w * ldc;
      auto dst = panel + j * w;
      compute_tile(g.k, k_block, w, sme, lhs, rhs, dst, ldc, rows, cols,
                   alpha, beta, tmp, acc);
      if (restore && (local || stream) && j == g.nr - 1)
        restore->rows(panel, i * w, rows, i * w);
    }
  };
  try {
    g.team.run(workers, run);
  } catch (...) {
    return -3;
  }
#if defined(__linux__) && defined(FOLDA_BIND_TEAM)
  if (sched_setaffinity(0, sizeof(original), &original) || failed)
    return -4;
#endif
  if (restore && !local && !stream)
    restore->rows(c, 0, g.m);
  return 0;
}
} // namespace

namespace {

// Live microkernel topology follows the NEON vector width. An 8-wide group
// is used when N admits it; otherwise a 4-wide group or a scalar remainder.
int64_t live_issued_flops(int m, int n, int k) {
  int64_t issued = 0;
  int i = 0;
  for (; i + 4 <= m; i += 4) {
    const int cols8 = n / 8;
    const int rem = n % 8;
    const int cols4 = rem / 4;
    const int cols1 = rem % 4;
    issued += int64_t(2) * 4 * 8 * cols8 * k;
    issued += int64_t(2) * 4 * 4 * cols4 * k;
    issued += int64_t(2) * 4 * cols1 * k;
  }
  const int rows = m - i;
  if (rows) {
    const int cols4 = n / 4;
    const int cols1 = n % 4;
    issued += int64_t(2) * rows * 4 * cols4 * k;
    issued += int64_t(2) * rows * cols1 * k;
  }
  return issued;
}

double live_vector_peak(int m, int n) {
  const int width = n >= 8 ? 8 : (n >= 4 ? 4 : 1);
  const int rows = m >= 4 ? 4 : m;
  return FOLDA_LIVE_PEAK_FLOPS_PER_NS * double(rows) / 4.0 * double(width) / 8.0;
}

// Shape-level physical price used by the native selector. The constants are
// M4 calibration priors. A later device profile can replace them without
// changing the candidate set or the FOLDA dataflow contract.
double physical_schedule_cost(int m, int n, int k, int tile, int lanes,
                              int p, int candidate_axis, int k_block, int sme,
                              int lifecycle) {
  const int64_t mt = (m + tile - 1) / tile;
  const int64_t nt = (n + tile - 1) / tile;
  const int64_t tiles = mt * nt;
  const int64_t output = int64_t(m) * n * 4;
  int64_t issued = 0;
  if (candidate_axis == 6) {
    issued = int64_t(2) * m * n * k;
  } else if (candidate_axis == 7) {
    issued = live_issued_flops(m, n, k);
  } else if (sme && lanes) {
    for (int i = 0; i < m; i += tile) {
      const int rows = std::min(tile, m - i);
      const int rg = rows <= lanes ? 1 : 2;
      for (int j = 0; j < n; j += tile) {
        const int cols = std::min(tile, n - j);
        const int cg = cols <= lanes ? 1 : 2;
        issued += int64_t(2) * rg * cg * lanes * lanes * k;
      }
    }
  } else {
    issued = int64_t(2) * mt * tile * nt * tile * k;
  }

  const int64_t cache = FOLDA_KBLOCK_CACHE_BYTES;
  // Compulsory DRAM traffic. Loop order changes reuse, not the unique
  // bytes that must cross the shared memory roof at least once.
  const int64_t unique =
      ((candidate_axis == 6 && m == 1) ? int64_t(k) * 4 : int64_t(m) * k * 4) +
      int64_t(n) * k * 4 + output;

  const double peak = (candidate_axis == 7)
                          ? live_vector_peak(m, n)
                          : ((sme && lanes) ? FOLDA_SME_PEAK_FLOPS_PER_NS
                                            : FOLDA_NEON_PEAK_FLOPS_PER_NS);
  const double gemv_peak = FOLDA_GEMV_PEAK_FLOPS_PER_NS;
  const double bandwidth = FOLDA_MEMORY_BANDWIDTH_BYTES_PER_NS;     // bytes/ns
  // Multi-ceiling roofline: SME, NEON and GEMV keep distinct compute
  // peaks, while DRAM bandwidth is shared. The saturating team size is a
  // continuous function of the live working set, not a shape-class roof.
  const double fit = 1.0 / (1.0 + std::pow(double(unique) /
                                           FOLDA_WORKING_SET_HALF_BYTES,
                                           FOLDA_WORKING_SET_ALPHA));
  const double sat = FOLDA_DRAM_SATURATION_WORKERS +
      (FOLDA_CORE_SATURATION_WORKERS - FOLDA_DRAM_SATURATION_WORKERS) * fit;
  const double raw_workers = p / (1.0 + 0.10 * std::max(0, p - 1));
  const double sat_workers = sat / (1.0 + 0.10 * std::max(0.0, sat - 1.0));
  const double compute_workers = std::min(raw_workers, sat_workers);
  const int kb = k_block > 0 ? std::min(k, k_block) : k;
  const int k_parts = (k + kb - 1) / kb;
  const int64_t full_panel = int64_t(tile) * k * 4;
  const int64_t block_panel = int64_t(tile) * kb * 4;
  const double intra = std::max(0.0, double(block_panel - cache) / double(cache));
  const double inter = std::max(0.0, double(full_panel - cache) /
                                         double(std::max(cache, full_panel)));
  int visits = 1;
  if (candidate_axis == 2)
    visits = int(mt);
  else if (candidate_axis == 5)
    visits = int(nt);
  else if (candidate_axis == 3)
    visits = int(mt * nt);
  const double reuse = 1.0 + FOLDA_CACHE_OVERFLOW_STALL * intra +
      FOLDA_REUSE_VISIT_STALL * inter * std::sqrt(std::max(0, visits - 1));
  const double compute = double(issued) /
      ((candidate_axis == 6 ? gemv_peak : peak) * compute_workers) * reuse;
  const double memory_workers = std::min(sat, 1.0 + 0.8 * std::max(0, p - 1));
  const double memory = double(unique) / (bandwidth * memory_workers);
  const double tile_issue = double(tiles) * 14.0 / std::max(1, p);
  // Extra workers pay a measured wakeup and join. Short work therefore stays
  // on one core unless the saved roof exceeds that team cost.
  const double launch = 420.0 + (180.0 + FOLDA_TEAM_WAKE_NS) * std::max(0, p - 1) +
                        tile_issue;
  const double streaming =
      (sme && lanes && candidate_axis != 6 && candidate_axis != 7) ? 80.0 * p
                                                                  : 0.0;
  double pack = 0.0;
  if (candidate_axis != 7) {
    const double pack_bytes =
        (candidate_axis == 6 && m == 1) ? double(k) * 4.0
                                        : double(mt) * tile * k * 4.0;
    pack = pack_bytes * FOLDA_PACK_A_NS_PER_BYTE;
  }
  (void)lifecycle;
  const double k_overhead = k_parts > 1 ? double(k_parts - 1) * tiles * 8.0 : 0.0;
  double chain = 0.0;
  if (candidate_axis == 6) {
    const int panels = m == 1 ? int(nt) : int(mt);
    const int waves = (panels + p - 1) / p;
    const double tau = m == 1 ? FOLDA_GEMV_M1_CHAIN_NS : FOLDA_GEMV_N1_CHAIN_NS;
    chain = double(waves) * k * tau;
  }
  const double roof = std::max(compute, std::max(memory, chain));
  const double contention = FOLDA_TEAM_CONTENTION * roof *
                            std::max(0.0, double(p) - sat);
  return roof + launch + streaming + k_overhead + contention + pack;
}

} // namespace

int folda_choose_schedule_ex(int m, int n, int k, int max_workers, int lifecycle,
                             int *workers, int *matrix, int *axis, int *parts,
                             int *k_block) {
  if (m < 1 || n < 1 || k < 1 || max_workers < 1 || max_workers > 64 ||
      !workers || !matrix || !axis || !parts || lifecycle < 0 || lifecycle > 2)
    return -1;
  const int lanes = folda_sme_lanes();
  const int tile = std::max(8, 2 * lanes);
  const int mr = ceil_div(m, tile);
  const int nr = ceil_div(n, tile);
  const int max_tiles = std::max(1, mr * nr);
  const int budget = std::min(max_workers, std::min(64, max_tiles));
  double best = std::numeric_limits<double>::infinity();
  int best_workers = 1, best_matrix = lanes ? 1 : 0;
  int best_axis = lanes ? 2 : 0;
  int best_k_block = 0;
  auto consider = [&](int p, int a, int matrix_workers, int kb) {
    if (p < 1 || p > budget || matrix_workers < 0 || matrix_workers > p)
      return;
    const double score = physical_schedule_cost(m, n, k, tile, lanes, p, a, kb,
                                                matrix_workers > 0, lifecycle);
    if (score < best) {
      best = score;
      best_workers = p;
      best_matrix = matrix_workers;
      best_axis = a;
      best_k_block = kb;
    }
  };
  // GEMV, NEON and SME are legal members of one candidate product. The
  // unified price decides among them. Domain checks below are capability
  // and layout legality, not performance gates.
  if (m == 1 || n == 1) {
    const int gemv_budget = std::min(budget, m == 1 ? nr : mr);
    for (int p = 1; p <= gemv_budget; ++p)
      consider(p, 6, 0, 0);
  }
  // Live layout is the serial direct path. Parallel work stays on the packed
  // panel team, where SME streaming and panel reuse can amortize the team.
  // The live microkernel vectorizes across N, so N=1 stays on the packed
  // GEMV or rectangular candidates.
  if (n > 1)
    consider(1, 7, 0, 0);
  const bool k_split = int64_t(tile) * k * 4 > FOLDA_KBLOCK_CACHE_BYTES;
  for (int p = 1; p <= budget; ++p) {
    if (lanes) {
      if (p <= mr)
        consider(p, 2, p, 0);
      if (p <= nr)
        consider(p, 5, p, 0);
      if (k_split) {
        if (p <= mr)
          consider(p, 2, p, std::min(k, 1024));
        if (p <= nr)
          consider(p, 5, p, std::min(k, 1024));
      }
    }
    if (p <= mr)
      consider(p, 2, 0, 0);
    if (p <= nr)
      consider(p, 5, 0, 0);
    if (k_split) {
      if (p <= mr)
        consider(p, 2, 0, std::min(k, 1024));
      if (p <= nr)
        consider(p, 5, 0, std::min(k, 1024));
    }
    if (!lanes) {
      consider(p, p == 1 ? 0 : 3, 0, 0);
      if (k_split)
        consider(p, p == 1 ? 0 : 3, 0, std::min(k, 1024));
    }
  }
  *workers = best_workers;
  *matrix = best_matrix;
  *axis = best_axis;
  *parts = 0;
  if (k_block)
    *k_block = best_k_block;
  (void)lifecycle;
  return 0;
}

int folda_choose_schedule(int m, int n, int k, int max_workers, int lifecycle,
                          int *workers, int *matrix, int *axis, int *parts) {
  return folda_choose_schedule_ex(m, n, k, max_workers, lifecycle, workers,
                                  matrix, axis, parts, nullptr);
}

int folda_execute_auto(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                       float alpha, float beta, int max_workers, int lifecycle) {
  if (!plan)
    return -1;
  int workers = 0, matrix = 0, axis = 0, parts = 0, k_block = 0;
  if (plan->cached_max_workers == max_workers &&
      plan->cached_lifecycle == lifecycle && plan->cached_workers > 0) {
    workers = plan->cached_workers;
    matrix = plan->cached_matrix;
    axis = plan->cached_axis;
    parts = plan->cached_parts;
    k_block = plan->cached_k_block;
  } else {
    int status = folda_choose_schedule_ex(plan->m, plan->n, plan->k, max_workers,
                                          lifecycle, &workers, &matrix, &axis,
                                          &parts, &k_block);
    if (status)
      return status;
    plan->cached_max_workers = max_workers;
    plan->cached_lifecycle = lifecycle;
    plan->cached_workers = workers;
    plan->cached_matrix = matrix;
    plan->cached_axis = axis;
    plan->cached_parts = parts;
    plan->cached_k_block = k_block;
  }
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts,
                 nullptr, nullptr, 0, k_block);
}

int folda_execute(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc, float alpha,
                  float beta, int workers, int matrix, int axis, int parts) {
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts, nullptr);
}

int folda_execute_kblock(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                         float alpha, float beta, int workers, int matrix, int axis, int parts,
                         int k_block) {
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts,
                 nullptr, nullptr, 0, k_block);
}

int folda_execute_external(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                            float alpha, float beta, int workers, int matrix, int axis,
                            int parts, float *workspace, long long elements) {
  if (!plan || !plan->a.empty() || !workspace ||
      (axis != 2 && axis != 5 && axis != 6) || workers < 1)
    return -1;
  size_t need = size_t(axis == 6 ? plan->mr : workers) * size_t(plan->w) * size_t(plan->k);
  if (elements < 0 || size_t(elements) < need)
    return -5;
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts,
                 nullptr, workspace, 0, 0);
}

static int folda_execute_external_kblock(
    FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
    float alpha, float beta, int workers, int matrix, int axis, int parts,
    float *workspace, long long elements, int k_block) {
  if (!plan || !plan->a.empty() || !workspace ||
      (axis != 2 && axis != 5 && axis != 6) || workers < 1)
    return -1;
  size_t need = size_t(axis == 6 ? plan->mr : workers) * size_t(plan->w) * size_t(plan->k);
  if (elements < 0 || size_t(elements) < need)
    return -5;
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts,
                 nullptr, workspace, 0, k_block);
}

int folda_execute_auto_external(FoldaGemm *plan, int ta, const float *a, int lda, float *c,
                                int ldc, float alpha, float beta, int max_workers,
                                int lifecycle, float *workspace, long long elements) {
  if (!plan)
    return -1;
  int workers = 0, matrix = 0, axis = 0, parts = 0, k_block = 0;
  int status = folda_choose_schedule_ex(plan->m, plan->n, plan->k, max_workers, lifecycle,
                                        &workers, &matrix, &axis, &parts, &k_block);
  if (status)
    return status;
  return folda_execute_external_kblock(plan, ta, a, lda, c, ldc, alpha, beta,
                                       workers, matrix, axis, parts, workspace,
                                       elements, k_block);
}

int folda_heads(FoldaGemm *plan, const float *x, float *scratch, float *output, int q, int d,
                const double *decoder, const float *bias, int workers, int matrix, int axis,
                int parts) {
  if (!plan || !output || !decoder || !bias || q < 1 || q > 8 || d < 1 || plan->n % d ||
      plan->n / d > q || int64_t(q) * d > INT32_MAX)
    return -1;
  Restore restore{plan->m, plan->n, q, d, decoder, bias, output};
  return execute(plan, 0, x, plan->k, scratch, plan->n, 1, 0, workers, matrix, axis, parts,
                 &restore);
}

int folda_arena(FoldaGemm *plan, const float *x, float *workspace, long long elements,
                float *output, int q, int d, const double *decoder, const float *bias, int workers,
                int matrix, int axis, int parts) {
  if (!plan || !workspace || !output || !decoder || !bias || q < 1 || q > 8 || d < 1 ||
      !plan->a.empty() || workers < 1 || workers > 64 || elements < 0 || plan->n % d ||
      plan->n / d > q || int64_t(q) * d > INT32_MAX)
    return -1;
  int w = plan->w;
  // Axis 2 and 5 pack A into one panel per worker. Axis 4 streams the same
  // private slices. Other packed axes keep one panel per M tile.
  size_t panels = (axis == 2 || axis == 4 || axis == 5) ? size_t(workers)
                                                       : size_t(plan->mr);
  size_t a = panels * size_t(w) * size_t(plan->k);
  size_t z = (axis == 4 ? size_t(workers) * w : size_t(plan->m)) * plan->n;
  if (a + z > size_t(elements))
    return -5;
  Restore restore{plan->m, plan->n, q, d, decoder, bias, output};
  return execute(plan, 0, x, plan->k, workspace + a, plan->n, 1, 0, workers, matrix, axis, parts,
                 &restore, workspace);
}

int folda_prefix(FoldaGemm *plan, int rows, int n, int k, const float *a, float *c) {
  if (!plan || rows < 1 || rows > plan->m || plan->n != n || plan->k != k)
    return -1;
  const int m = plan->m, mr = plan->mr;
  plan->m = rows;
  plan->mr = ceil_div(rows, plan->w);
  int status = folda_execute(plan, 0, a, k, c, n, 1.f, 0.f, 1, folda_sme_lanes() != 0, 0, 0);
  plan->m = m;
  plan->mr = mr;
  return status;
}

int folda_repack(FoldaGemm **plan, int n, int k, int tb, const float *b, int ldb) {
  if (!plan)
    return -1;
  try {
    if (!*plan)
      *plan = new FoldaGemm;
    if ((*plan)->init(1, n, k, tb, b, ldb, true))
      return 0;
  } catch (...) {
  }
  delete *plan;
  *plan = nullptr;
  return -1;
}

int folda_rectangle(FoldaGemm *plan, int rows, int n, int k, const float *a, float *c) {
  if (!plan || rows < 1 || n < 1 || n > plan->n || k < 1 || k > plan->k)
    return -1;
  // A view of the prefix has fewer panels and/or a shorter reduction.
  // Move the buffers back after the synchronous call, without copying B.
  FoldaGemm view;
  view.m = rows;
  view.n = n;
  view.k = k;
  view.w = plan->w;
  view.mr = ceil_div(rows, view.w);
  view.nr = ceil_div(n, view.w);
  if (size_t(view.mr) * view.nr > INT32_MAX)
    return -1;
  try {
    plan->a.resize(size_t(view.mr) * k * view.w);
  } catch (...) {
    return -3;
  }
  view.a.swap(plan->a);
  view.b.swap(plan->b);
  view.b_raw = plan->b_raw;
  view.b_ld = plan->b_ld;
  view.b_tb = plan->b_tb;
  int status = execute(&view, 0, a, k, c, n, 1.f, 0.f, 1, folda_sme_lanes() != 0, 0, 0, nullptr,
                       nullptr, plan->k);
  view.a.swap(plan->a);
  view.b.swap(plan->b);
  return status;
}

int folda_mm(int m, int n, int k, int ta, int tb, const float *a, int lda, const float *b, int ldb,
             float *c, int ldc, float alpha, float beta, int engine) {
  thread_local FoldaGemm g;
  if (engine < -1 || engine > 1)
    return -1;
  try {
    if (!g.init(m, n, k, tb, b, ldb))
      return -1;
  } catch (...) {
    return -3;
  }
  if (engine < 0)
    engine = folda_sme_lanes() != 0;
  return folda_execute(&g, ta, a, lda, c, ldc, alpha, beta, 1, engine, 0, 0);
}
