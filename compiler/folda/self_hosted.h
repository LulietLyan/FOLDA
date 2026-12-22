#pragma once

// Self-hosted Arm primitives.  This header deliberately has no BLAS or
// platform math dependency.  The optimized GEMM implementation is supplied
// by folda/gemm.cpp and folda/gemm_sme.cpp.  The scalar fallbacks keep the
// generated compiler path linkable when SME is unavailable.
#include "gemm.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <thread>

#ifndef FOLDA_SELF_WORKERS
#define FOLDA_SELF_WORKERS 10
#endif
#ifndef FOLDA_SELF_CACHE_ENTRIES
#define FOLDA_SELF_CACHE_ENTRIES 4
#endif

namespace folda {

struct SelfGemmEntry {
    const float *b = nullptr;
    int m = 0, k = 0, n = 0;
    FoldaGemm *plan = nullptr;
};

struct SelfGemmCache {
    static_assert(FOLDA_SELF_CACHE_ENTRIES > 0,
                  "FOLDA_SELF_CACHE_ENTRIES must be positive");
    SelfGemmEntry entries[FOLDA_SELF_CACHE_ENTRIES];
    unsigned next = 0;

    void clear() {
        for (auto &entry : entries) {
            if (entry.plan) {
                folda_free(entry.plan);
            }
            entry = {};
        }
        next = 0;
    }

    ~SelfGemmCache() {
        clear();
    }

    FoldaGemm *find(const float *b, int m, int k, int n) {
        for (auto &entry : entries)
            if (entry.plan && entry.b == b && entry.m == m && entry.k == k && entry.n == n)
                return entry.plan;
        auto &entry = entries[next++ % FOLDA_SELF_CACHE_ENTRIES];
        if (entry.plan)
            folda_free(entry.plan);
        entry = {b, m, k, n, folda_pack(m, n, k, 0, b, n)};
        return entry.plan;
    }
};

inline SelfGemmCache &self_gemm_cache() {
    static thread_local SelfGemmCache cache;
    return cache;
}

inline void self_clear_gemm_cache() {
    self_gemm_cache().clear();
}

inline int self_workers(int m, int n, int k) {
    static_assert(FOLDA_SELF_WORKERS > 0, "FOLDA_SELF_WORKERS must be positive");
    const int lanes = folda_sme_lanes();
    const int tile = std::max(8, 2 * lanes);
    const int64_t mt = (int64_t(m) + tile - 1) / tile;
    const int64_t nt = (int64_t(n) + tile - 1) / tile;
    const int64_t tiles = mt * nt;
    const unsigned hardware = std::thread::hardware_concurrency();
    const int budget = hardware ? std::min(FOLDA_SELF_WORKERS, int(hardware))
                                : FOLDA_SELF_WORKERS;
    return std::max(1, std::min(budget,
                                int(std::min<int64_t>(64, tiles))));
}

inline void self_mm(int m, int k, int n, const float *a, const float *b, float *c) {
    // The B pointer is a frozen-weight identity in the generated plan.  A
    // bounded cache turns that lifecycle contract into one-time packing while
    // retaining dynamic packing as the correctness fallback.
    const int workers = self_workers(m, n, k);
    auto *plan = self_gemm_cache().find(b, m, k, n);
    // The native selector chooses active workers and tile ownership from the
    // shape. The cache only owns the frozen B lifecycle.
    int status = plan ? folda_execute_auto(plan, 0, a, k, c, n, 1.f, 0.f,
                                           workers, 1)
                      : -1;
    if (status && folda_mm(m, n, k, 0, 0, a, k, b, n, c, n,
                           1.f, 0.f, -1))
        std::abort();
}

inline void self_sgemm_nn(int m, int n, int k, const float *a, int lda,
                          const float *b, int ldb, float *c, int ldc) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.f;
            for (int h = 0; h < k; ++h)
                sum += a[i * lda + h] * b[h * ldb + j];
            c[i * ldc + j] = sum;
        }
}

inline void self_sgemm_nt(int m, int n, int k, const float *a, int lda,
                          const float *b, int ldb, float *c, int ldc) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.f;
            for (int h = 0; h < k; ++h)
                sum += a[i * lda + h] * b[j * ldb + h];
            c[i * ldc + j] = sum;
        }
}

inline void self_gemv_t(int k, int n, const float *x, const float *w, float *y) {
    for (int j = 0; j < n; ++j) {
        float sum = 0.f;
        for (int h = 0; h < k; ++h)
            sum += x[h] * w[h * n + j];
        y[j] = sum;
    }
}

inline void self_transpose(int rows, int cols, const float *x, int ldx,
                           float *y, int ldy) {
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            y[j * ldy + i] = x[i * ldx + j];
}

inline float self_sum_squares(const float *x, int n) {
    float sum = 0.f;
    for (int i = 0; i < n; ++i)
        sum += x[i] * x[i];
    return sum;
}

inline void self_softmax_scaled(float *x, int n, float scale, float *inverse_sum) {
    if (n <= 0)
        std::abort();
    float maximum = *std::max_element(x, x + n);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp((x[i] - maximum) * scale);
        sum += x[i];
    }
    *inverse_sum = 1.f / sum;
}

}  // namespace folda
