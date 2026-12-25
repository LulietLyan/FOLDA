#include "gemm.h"
#include <algorithm>
#include <arm_neon.h>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

void folda_outer_f16(int k_pairs, const __fp16 *a, const __fp16 *b, float *c,
                     int ldc, int rows, int cols);

namespace {

int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Pair-packed panel: [k_pair][lane][even, odd]. Width is the FP32 tile span.
void pack_pairs(__fp16 *out, const __fp16 *src, int ld, int lanes, int k, int width) {
    const int pairs = ceil_div(k, 2);
    std::fill_n(out, size_t(pairs) * width * 2, __fp16(0));
    for (int lane = 0; lane < lanes; ++lane) {
        const __fp16 *row = src + size_t(lane) * ld;
        for (int p = 0; p < k; ++p)
            out[(size_t(p / 2) * width + lane) * 2 + (p & 1)] = row[p];
    }
}

void gemm_neon(int m, int n, int k, const __fp16 *a, int lda, const __fp16 *b, int ldb,
               float *c, int ldc) {
    for (int i = 0; i < m; ++i) {
        const __fp16 *ar = a + size_t(i) * lda;
        for (int j = 0; j < n; ++j) {
            const __fp16 *br = b + size_t(j) * ldb;
            float32x4_t acc = vdupq_n_f32(0.f);
            int p = 0;
            for (; p + 8 <= k; p += 8) {
                float16x8_t ah = vld1q_f16(reinterpret_cast<const float16_t *>(ar + p));
                float16x8_t bh = vld1q_f16(reinterpret_cast<const float16_t *>(br + p));
                acc = vfmlalq_low_f16(acc, ah, bh);
                acc = vfmlalq_high_f16(acc, ah, bh);
            }
            float sum = vaddvq_f32(acc);
            for (; p < k; ++p)
                sum += float(ar[p]) * float(br[p]);
            c[size_t(i) * ldc + j] = sum;
        }
    }
}

struct Team {
    int workers = 0;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable start, done;
    std::function<void(int)> job;
    int pending = 0;
    int finished = 0;
    bool stop = false;
    uint64_t epoch = 0;

    void launch(int count, std::function<void(int)> work) {
        if (count <= 1) {
            work(0);
            return;
        }
        ensure(count);
        {
            std::lock_guard<std::mutex> lock(mu);
            job = work;
            pending = count - 1;
            finished = 0;
            ++epoch;
        }
        start.notify_all();
        work(0);
        std::unique_lock<std::mutex> lock(mu);
        done.wait(lock, [&] { return finished == pending; });
    }

    void ensure(int count) {
        if (workers == count)
            return;
        shutdown();
        workers = count;
        for (int i = 1; i < count; ++i)
            threads.emplace_back([this, i] { loop(i); });
    }

    void loop(int id) {
        uint64_t seen = 0;
        while (true) {
            std::function<void(int)> work;
            {
                std::unique_lock<std::mutex> lock(mu);
                start.wait(lock, [&] { return stop || epoch != seen; });
                if (stop)
                    return;
                seen = epoch;
                work = job;
            }
            work(id);
            std::lock_guard<std::mutex> lock(mu);
            if (++finished == pending)
                done.notify_one();
        }
    }

    void shutdown() {
        if (threads.empty()) {
            workers = 0;
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
            ++epoch;
        }
        start.notify_all();
        for (auto &thread : threads)
            thread.join();
        threads.clear();
        workers = 0;
        stop = false;
    }

    ~Team() { shutdown(); }
};

}  // namespace

struct FoldaGemmF16 {
    int m = 0, n = 0, k = 0, width = 32, pairs = 0, panels = 0;
    int sme = 0;
    std::vector<__fp16> weight;   // original [N,K], kept only for the NEON fallback
    std::vector<__fp16> packed;   // pair-packed B panels
    Team team;
};

extern "C" FoldaGemmF16 *folda_bank_f16(int m, int n, int k, const void *weight) {
    if (m <= 0 || n <= 0 || k <= 0 || !weight)
        return nullptr;
    try {
        auto plan = new FoldaGemmF16();
        plan->m = m;
        plan->n = n;
        plan->k = k;
        plan->width = 32;
        plan->pairs = ceil_div(k, 2);
        plan->panels = ceil_div(n, plan->width);
        plan->sme = folda_f16_sme() != 0;
        const auto *src = static_cast<const __fp16 *>(weight);
        if (!plan->sme)
            plan->weight.assign(src, src + size_t(n) * k);
        plan->packed.resize(size_t(plan->panels) * plan->pairs * plan->width * 2);
        for (int panel = 0; panel < plan->panels; ++panel) {
            int start = panel * plan->width;
            int lanes = std::min(plan->width, n - start);
            pack_pairs(plan->packed.data() + size_t(panel) * plan->pairs * plan->width * 2,
                       src + size_t(start) * k, k, lanes, k, plan->width);
        }
        return plan;
    } catch (...) {
        return nullptr;
    }
}

extern "C" void folda_free_f16(FoldaGemmF16 *plan) { delete plan; }

extern "C" long long folda_f16_workspace_bytes(int m, int n, int k, int workers) {
    if (m <= 0 || n <= 0 || k <= 0 || workers <= 0)
        return -1;
    const int pairs = ceil_div(k, 2);
    const long long packed = 2LL * workers * pairs * 32 * 2;
    const long long z = 4LL * m * n;
    return packed + z;
}

static void restore_rows(const float *z, __fp16 *output, int m, int n, int q, int d,
                         const double *decoder, const float *bias, int start, int count) {
    for (int h = 0; h < q; ++h) {
        int index[8], terms = 0;
        double scales[8];
        for (int j = 0; j < n / d; ++j) {
            double scale = decoder[h * (n / d) + j];
            if (scale != 0.) {
                index[terms] = j * d;
                scales[terms++] = scale;
            }
        }
        const float *offset = bias + h * d;
        for (int i = start; i < start + count; ++i) {
            __fp16 *dst = output + (size_t(h) * m + i) * d;
            const float *src = z + size_t(i) * n;
            if (terms == 1 && scales[0] == 1.) {
                for (int l = 0; l < d; ++l)
                    dst[l] = __fp16(src[index[0] + l] + offset[l]);
            } else {
                for (int l = 0; l < d; ++l) {
                    double value = offset[l];
                    for (int t = 0; t < terms; ++t)
                        value += scales[t] * src[index[t] + l];
                    dst[l] = __fp16(value);
                }
            }
        }
    }
}

// Packed GEMV reads the pair-packed B panels already owned by the bank.
// Each worker owns a range of N panels and accumulates FP32 dots.
static void gemv_pairs(int n, int k, int width, int pairs, const __fp16 *x,
                       const __fp16 *packed, float *z, int workers, int id) {
    const int panels = ceil_div(n, width);
    const int first = int(int64_t(panels) * id / workers);
    const int last = int(int64_t(panels) * (id + 1) / workers);
    for (int panel = first; panel < last; ++panel) {
        const int cols = std::min(width, n - panel * width);
        const __fp16 *rhs = packed + size_t(panel) * pairs * width * 2;
        float32x4_t acc[8];
        for (int t = 0; t < 8; ++t)
            acc[t] = vdupq_n_f32(0.f);
        for (int pair = 0; pair < pairs; ++pair) {
            const int p = pair * 2;
            const float even = float(x[p]);
            const float odd = p + 1 < k ? float(x[p + 1]) : 0.f;
            const __fp16 *bp = rhs + size_t(pair) * width * 2;
            for (int lane = 0; lane < width; lane += 8) {
                const float16x8x2_t b = vld2q_f16(
                    reinterpret_cast<const float16_t *>(bp + lane * 2));
                const int t = lane / 4;
                acc[t] = vfmaq_n_f32(acc[t], vcvt_f32_f16(vget_low_f16(b.val[0])), even);
                acc[t + 1] = vfmaq_n_f32(acc[t + 1], vcvt_f32_f16(vget_high_f16(b.val[0])), even);
                acc[t] = vfmaq_n_f32(acc[t], vcvt_f32_f16(vget_low_f16(b.val[1])), odd);
                acc[t + 1] = vfmaq_n_f32(acc[t + 1], vcvt_f32_f16(vget_high_f16(b.val[1])), odd);
            }
        }
        float tmp[32];
        for (int t = 0; t < 8; ++t)
            vst1q_f32(tmp + 4 * t, acc[t]);
        for (int col = 0; col < cols; ++col)
            z[panel * width + col] = tmp[col];
    }
}

static void multiply_rows(FoldaGemmF16 *plan, int m, const __fp16 *input,
                          __fp16 *apack, float *z, __fp16 *output, int q, int d,
                          const double *decoder, const float *bias,
                          int workers, bool sme) {
    const int n = plan->n, k = plan->k, width = plan->width;
    const int row_panels = ceil_div(m, width);
    const int use = std::max(1, std::min(workers, row_panels));
    plan->team.launch(use, [&](int id) {
        __fp16 *local = apack + size_t(id) * plan->pairs * width * 2;
        for (int panel = id; panel < row_panels; panel += use) {
            const int row0 = panel * width;
            const int rows = std::min(width, m - row0);
            if (sme) {
                pack_pairs(local, input + size_t(row0) * k, k, rows, k, width);
                for (int bp = 0; bp < plan->panels; ++bp) {
                    const int col0 = bp * width;
                    const int cols = std::min(width, n - col0);
                    const __fp16 *bpanel =
                        plan->packed.data() + size_t(bp) * plan->pairs * width * 2;
                    folda_outer_f16(plan->pairs, local, bpanel, z + size_t(row0) * n + col0,
                                    n, rows, cols);
                }
            } else {
                gemm_neon(rows, n, k, input + size_t(row0) * k, k,
                          plan->weight.data(), k, z + size_t(row0) * n, n);
            }
            restore_rows(z, output, m, n, q, d, decoder, bias, row0, rows);
        }
    });
}

static void multiply_cols(FoldaGemmF16 *plan, int m, const __fp16 *input,
                          __fp16 *apack, float *z, int workers) {
    const int n = plan->n, k = plan->k, width = plan->width;
    const int row_panels = ceil_div(m, width);
    const int use = std::max(1, std::min(workers, plan->panels));
    plan->team.launch(use, [&](int id) {
        __fp16 *local = apack + size_t(id) * plan->pairs * width * 2;
        const int first = int(int64_t(plan->panels) * id / use);
        const int last = int(int64_t(plan->panels) * (id + 1) / use);
        for (int bp = first; bp < last; ++bp) {
            const int col0 = bp * width;
            const int cols = std::min(width, n - col0);
            const __fp16 *bpanel =
                plan->packed.data() + size_t(bp) * plan->pairs * width * 2;
            for (int panel = 0; panel < row_panels; ++panel) {
                const int row0 = panel * width;
                const int rows = std::min(width, m - row0);
                pack_pairs(local, input + size_t(row0) * k, k, rows, k, width);
                folda_outer_f16(plan->pairs, local, bpanel, z + size_t(row0) * n + col0,
                                n, rows, cols);
            }
        }
    });
}

static int arena_rows(FoldaGemmF16 *plan, int m, const void *x, void *workspace,
                      long long bytes, void *output, int q, int d,
                      const double *decoder, const float *bias, int workers,
                      int matrix, int axis, int parts) {
    if (!plan || !x || !workspace || !output || !decoder || !bias || workers < 1 ||
        workers > 64 || matrix < 0 || matrix > workers || parts != 0 ||
        m < 1 || m > plan->m || q < 1 || q > 8 || d < 1 ||
        plan->n % d || plan->n / d > q)
        return -1;
    if (axis != 2 && axis != 5 && axis != 6)
        return -1;
    if (axis == 6 && m != 1)
        return -1;
    if (axis == 5 && (matrix < 1 || !plan->sme || folda_f16_sme() == 0))
        return -1;
    const long long need = folda_f16_workspace_bytes(m, plan->n, plan->k, workers);
    if (need < 0 || bytes < need)
        return -5;
    const int n = plan->n, k = plan->k, width = plan->width;
    auto *base = static_cast<char *>(workspace);
    auto *apack = reinterpret_cast<__fp16 *>(base);
    auto *z = reinterpret_cast<float *>(base + size_t(workers) * plan->pairs * width * 2 * 2);
    const auto *input = static_cast<const __fp16 *>(x);
    const bool sme = matrix > 0 && plan->sme && folda_f16_sme() != 0;
    if (axis != 6 && !sme && plan->weight.empty())
        return -6;
    if (axis == 6) {
        const int use = std::max(1, std::min(workers, plan->panels));
        plan->team.launch(use, [&](int id) {
            gemv_pairs(n, k, width, plan->pairs, input, plan->packed.data(), z, use, id);
        });
    } else if (axis == 5) {
        multiply_cols(plan, m, input, apack, z, workers);
        restore_rows(z, static_cast<__fp16 *>(output), m, n, q, d, decoder, bias, 0, m);
    } else {
        multiply_rows(plan, m, input, apack, z, static_cast<__fp16 *>(output),
                      q, d, decoder, bias, workers, sme);
        return 0;
    }
    if (axis == 6)
        restore_rows(z, static_cast<__fp16 *>(output), m, n, q, d, decoder, bias, 0, m);
    return 0;
}

extern "C" int folda_arena_f16(FoldaGemmF16 *plan, const void *x, void *workspace,
                               long long bytes, void *output, int q, int d,
                               const double *decoder, const float *bias, int workers,
                               int matrix, int axis, int parts) {
    if (!plan)
        return -1;
    return arena_rows(plan, plan->m, x, workspace, bytes, output, q, d, decoder, bias,
                      workers, matrix, axis, parts);
}

extern "C" int folda_linear_f16(FoldaGemmF16 *plan, int rows, const void *x, void *workspace,
                                long long bytes, void *output, const float *bias, int workers) {
    if (!plan || rows < 1)
        return -1;
    const double decoder = 1.0;
    std::vector<float> zero;
    if (!bias) {
        zero.assign(plan->n, 0.f);
        bias = zero.data();
    }
    const int axis = rows == 1 ? 6 : 2;
    const int matrix = axis == 6 ? 0 : (plan->sme && folda_f16_sme() ? workers : 0);
    return arena_rows(plan, rows, x, workspace, bytes, output, 1, plan->n, &decoder, bias,
                      workers, matrix, axis, 0);
}
