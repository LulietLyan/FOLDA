#include "gemm.h"
#include <algorithm>
#include <atomic>
#include <arm_neon.h>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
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
} // namespace

struct FoldaGemm {
  int m, n, k, w, mr, nr;
  std::vector<float> a, b;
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
            float *external = nullptr, int pitch = 0) {
  if (!plan || !a || !c || unsigned(ta) > 1 || workers < 1 || workers > 64 ||
      unsigned(matrix) > unsigned(workers) || unsigned(axis) > 4)
    return -1;
  auto &g = *plan;
  int w = g.w, total = g.mr * g.nr;
  if (g.a.empty() != (external != nullptr))
    return -1;
  if (!external && g.a.size() < size_t(g.mr) * g.k * w)
    return -1;
  bool stream = axis == 4;
  if (stream && (!external || !restore || (matrix && matrix != workers)))
    return -1;
  auto left = external ? external : g.a.data();
  if (lda < (ta ? g.m : g.k) || ldc < g.n)
    return -1;
  if (matrix && 2 * folda_sme_lanes() != w)
    return -2;
  if (!matrix || axis == 3)
    parts = 0;
  else if (matrix == workers)
    parts = total;
  else if (axis != 3 && (parts < 1 || parts >= total))
    return -1;
  if (axis == 2 && matrix != workers)
    return -1;
  if ((axis == 2 || stream) && workers > g.mr)
    return -1;
  if (axis != 2 && !stream)
    pack(left, a, lda, g.m, g.k, w, !ta);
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
    alignas(64) float tmp[128 * 128]; // architectural SVL <= 2048 bits
    if (axis == 2 || stream) {
      first = int(int64_t(g.mr) * id / workers) * g.nr;
      last = int(int64_t(g.mr) * (id + 1) / workers) * g.nr;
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
      auto lhs = left + size_t(stream ? id : i) * w * g.k;
      // A row-panel is private in this schedule. The same worker packs
      // it just before use, so other workers can compute concurrently.
      if ((axis == 2 || stream) && !j)
        pack(lhs, a + size_t(i) * w * (ta ? 1 : lda), lda, rows, g.k, w, !ta);
      auto rhs = g.b.data() + size_t(j) * w * (pitch ? pitch : g.k);
      auto panel = c + size_t(stream ? id : i) * w * ldc;
      auto dst = panel + j * w;
      bool direct = rows == w && cols == w && alpha == 1 && beta == 0;
      auto out = direct ? dst : tmp;
      if (sme)
        folda_outer(g.k, lhs, rhs, out, direct ? ldc : w);
      else
        neon(g.k, w, lhs, rhs, out, direct ? ldc : w);
      if (!direct)
        for (int r = 0; r < rows; ++r)
          for (int s = 0; s < cols; ++s) {
            auto &v = dst[size_t(r) * ldc + s];
            v = alpha * tmp[r * w + s] + (beta == 0 ? 0.f : beta * v);
          }
      if (restore && (local || stream) && j == g.nr - 1)
        restore->rows(panel, i * w, rows, i * w);
    }
  };
  std::thread pool[63];
  int used = 0;
  try {
    for (int i = 1; i < workers; ++i) {
      pool[used] = std::thread(run, i);
      ++used;
    }
  } catch (...) {
    for (int i = 0; i < used; ++i)
      pool[i].join();
    return -3;
  }
  run(0);
  for (int i = 0; i < used; ++i)
    pool[i].join();
#if defined(__linux__) && defined(FOLDA_BIND_TEAM)
  if (sched_setaffinity(0, sizeof(original), &original) || failed)
    return -4;
#endif
  if (restore && !local && !stream)
    restore->rows(c, 0, g.m);
  return 0;
}
} // namespace

int folda_execute(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc, float alpha,
                  float beta, int workers, int matrix, int axis, int parts) {
  return execute(plan, ta, a, lda, c, ldc, alpha, beta, workers, matrix, axis, parts, nullptr);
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
  size_t a = size_t(axis == 4 ? workers : plan->mr) * w * plan->k;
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
