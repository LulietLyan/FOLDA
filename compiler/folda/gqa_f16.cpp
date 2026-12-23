#include "gemm.h"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int kQueryTile = 32;
constexpr int kKeyTile = 64;
constexpr float kMasked = -1.0e4f;

int ceil_div(int a, int b) { return (a + b - 1) / b; }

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

Team g_team;
std::mutex g_mu;

float half_to_float(__fp16 value) { return float(value); }

__fp16 float_to_half(float value) { return __fp16(value); }

void load_half_row(const __fp16 *src, float *dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t packed = vld1q_f16(reinterpret_cast<const float16_t *>(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(packed)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(packed)));
    }
    for (; i < n; ++i)
        dst[i] = half_to_float(src[i]);
}

void store_half_row(const float *src, __fp16 *dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(reinterpret_cast<float16_t *>(dst + i), vcombine_f16(lo, hi));
    }
    for (; i < n; ++i)
        dst[i] = float_to_half(src[i]);
}

// C[M,N] = A[M,K] * B[N,K]^T. Scores stay in FP32.
void gemm_nt(int m, int n, int k, const float *a, const float *b, float *c, int ldc) {
    for (int i = 0; i < m; ++i) {
        const float *ar = a + size_t(i) * k;
        for (int j = 0; j < n; ++j) {
            const float *br = b + size_t(j) * k;
            float32x4_t acc = vdupq_n_f32(0.f);
            int p = 0;
            for (; p + 4 <= k; p += 4)
                acc = vfmaq_f32(acc, vld1q_f32(ar + p), vld1q_f32(br + p));
            float sum = vaddvq_f32(acc);
            for (; p < k; ++p)
                sum += ar[p] * br[p];
            c[size_t(i) * ldc + j] = sum;
        }
    }
}

// C[M,N] += A[M,K] * B[K,N]. N is the head width.
void gemm_nn_acc(int m, int n, int k, const float *a, int lda, const float *b, float *c, int ldc) {
    for (int i = 0; i < m; ++i) {
        float *cr = c + size_t(i) * ldc;
        const float *ar = a + size_t(i) * lda;
        for (int p = 0; p < k; ++p) {
            float32x4_t scale = vdupq_n_f32(ar[p]);
            const float *br = b + size_t(p) * n;
            int j = 0;
            for (; j + 4 <= n; j += 4) {
                float32x4_t cv = vld1q_f32(cr + j);
                cv = vfmaq_f32(cv, scale, vld1q_f32(br + j));
                vst1q_f32(cr + j, cv);
            }
            for (; j < n; ++j)
                cr[j] += ar[p] * br[j];
        }
    }
}

void scale_row(float *row, int n, float scale) {
    float32x4_t vs = vdupq_n_f32(scale);
    int i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(row + i, vmulq_f32(vld1q_f32(row + i), vs));
    for (; i < n; ++i)
        row[i] *= scale;
}

struct Scratch {
    std::vector<float> query;
    std::vector<float> key;
    std::vector<float> value;
    std::vector<float> score;
    std::vector<float> prob;
    std::vector<float> accum;
    std::vector<float> maximum;
    std::vector<float> denom;

    void ensure(int heads, int dim) {
        query.resize(size_t(heads) * kQueryTile * dim);
        key.resize(size_t(kKeyTile) * dim);
        value.resize(size_t(kKeyTile) * dim);
        score.resize(size_t(heads) * kQueryTile * kKeyTile);
        prob.resize(size_t(heads) * kQueryTile * kKeyTile);
        accum.resize(size_t(heads) * kQueryTile * dim);
        maximum.resize(size_t(heads) * kQueryTile);
        denom.resize(size_t(heads) * kQueryTile);
    }
};

void attend_group(int query_tokens, int kv_tokens, int heads, int kv_heads, int dim,
                  int group, int first_query, const __fp16 *q, const __fp16 *k,
                  const __fp16 *v, const __fp16 *mask, __fp16 *out, float scale,
                  Scratch &scratch) {
    const int group_size = heads / kv_heads;
    const int live = std::min(kQueryTile, query_tokens - first_query);
    const int q_stride = heads * dim;
    const int kv_stride = kv_heads * dim;
    scratch.ensure(group_size, dim);

    for (int local = 0; local < group_size; ++local) {
        int head = group * group_size + local;
        float *qtile = scratch.query.data() + size_t(local) * kQueryTile * dim;
        float *acc = scratch.accum.data() + size_t(local) * kQueryTile * dim;
        for (int row = 0; row < live; ++row) {
            const __fp16 *src = q + size_t(first_query + row) * q_stride + head * dim;
            load_half_row(src, qtile + size_t(row) * dim, dim);
            std::fill_n(acc + size_t(row) * dim, dim, 0.f);
            scratch.maximum[size_t(local) * kQueryTile + row] = -std::numeric_limits<float>::infinity();
            scratch.denom[size_t(local) * kQueryTile + row] = 0.f;
        }
    }

    const int visible = kv_tokens - query_tokens + first_query + live;
    for (int key0 = 0; key0 < visible; key0 += kKeyTile) {
        const int keys = std::min(kKeyTile, visible - key0);
        bool skip = true;
        for (int row = 0; row < live && skip; ++row) {
            const __fp16 *mask_row = mask + size_t(first_query + row) * kv_tokens + key0;
            for (int col = 0; col < keys; ++col) {
                if (half_to_float(mask_row[col]) > kMasked) {
                    skip = false;
                    break;
                }
            }
        }
        if (skip)
            continue;

        for (int col = 0; col < keys; ++col) {
            const __fp16 *ks = k + size_t(key0 + col) * kv_stride + group * dim;
            const __fp16 *vs = v + size_t(key0 + col) * kv_stride + group * dim;
            load_half_row(ks, scratch.key.data() + size_t(col) * dim, dim);
            load_half_row(vs, scratch.value.data() + size_t(col) * dim, dim);
        }

        for (int local = 0; local < group_size; ++local) {
            float *qtile = scratch.query.data() + size_t(local) * kQueryTile * dim;
            float *scores = scratch.score.data() + size_t(local) * kQueryTile * kKeyTile;
            float *probs = scratch.prob.data() + size_t(local) * kQueryTile * kKeyTile;
            float *acc = scratch.accum.data() + size_t(local) * kQueryTile * dim;
            gemm_nt(live, keys, dim, qtile, scratch.key.data(), scores, kKeyTile);
            for (int row = 0; row < live; ++row) {
                float *score_row = scores + size_t(row) * kKeyTile;
                float *prob_row = probs + size_t(row) * kKeyTile;
                const __fp16 *mask_row = mask + size_t(first_query + row) * kv_tokens + key0;
                float tile_max = -std::numeric_limits<float>::infinity();
                for (int col = 0; col < keys; ++col) {
                    float value = score_row[col] * scale + half_to_float(mask_row[col]);
                    if (half_to_float(mask_row[col]) <= kMasked)
                        value = -std::numeric_limits<float>::infinity();
                    score_row[col] = value;
                    tile_max = std::max(tile_max, value);
                }
                float &running_max = scratch.maximum[size_t(local) * kQueryTile + row];
                float &running_sum = scratch.denom[size_t(local) * kQueryTile + row];
                float *acc_row = acc + size_t(row) * dim;
                if (!(tile_max > -std::numeric_limits<float>::infinity())) {
                    std::fill_n(prob_row, keys, 0.f);
                    continue;
                }
                float next_max = std::max(running_max, tile_max);
                if (next_max > running_max) {
                    float rescale = std::isfinite(running_max) ? std::exp(running_max - next_max) : 0.f;
                    scale_row(acc_row, dim, rescale);
                    running_sum *= rescale;
                    running_max = next_max;
                }
                float row_sum = 0.f;
                for (int col = 0; col < keys; ++col) {
                    float weight = std::isfinite(score_row[col]) ? std::exp(score_row[col] - running_max) : 0.f;
                    prob_row[col] = weight;
                    row_sum += weight;
                }
                running_sum += row_sum;
            }
            gemm_nn_acc(live, dim, keys, probs, kKeyTile, scratch.value.data(), acc, dim);
        }
    }

    for (int local = 0; local < group_size; ++local) {
        int head = group * group_size + local;
        float *acc = scratch.accum.data() + size_t(local) * kQueryTile * dim;
        for (int row = 0; row < live; ++row) {
            float denom = scratch.denom[size_t(local) * kQueryTile + row];
            float inv = denom == 0.f ? 0.f : 1.f / denom;
            scale_row(acc + size_t(row) * dim, dim, inv);
            __fp16 *dst = out + size_t(first_query + row) * q_stride + head * dim;
            store_half_row(acc + size_t(row) * dim, dst, dim);
        }
    }
}

}  // namespace

extern "C" int folda_gqa_f16(int query_tokens, int kv_tokens, int heads, int kv_heads,
                             int dim, const void *query, const void *key, const void *value,
                             const void *mask, void *output, float scale, int workers) {
    if (query_tokens < 1 || kv_tokens < query_tokens || heads < 1 || kv_heads < 1 ||
        dim < 1 || heads % kv_heads || !query || !key || !value || !mask || !output ||
        workers < 1 || workers > 64 || !(scale > 0.f))
        return -1;

    const auto *q = static_cast<const __fp16 *>(query);
    const auto *k = static_cast<const __fp16 *>(key);
    const auto *v = static_cast<const __fp16 *>(value);
    const auto *m = static_cast<const __fp16 *>(mask);
    auto *out = static_cast<__fp16 *>(output);
    const int tiles = ceil_div(query_tokens, kQueryTile);
    const int tasks = kv_heads * tiles;
    const int use = std::max(1, std::min(workers, tasks));

    std::lock_guard<std::mutex> lock(g_mu);
    std::vector<Scratch> scratch(use);
    g_team.launch(use, [&](int id) {
        for (int task = id; task < tasks; task += use) {
            int group = task / tiles;
            int tile = task % tiles;
            attend_group(query_tokens, kv_tokens, heads, kv_heads, dim, group,
                         tile * kQueryTile, q, k, v, m, out, scale, scratch[id]);
        }
    });
    return 0;
}
