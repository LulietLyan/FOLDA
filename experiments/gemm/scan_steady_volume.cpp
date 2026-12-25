// Steady-window GEMM volume scan for Apple M4.
// Accelerate uses BLAS_THREADING_MULTI_THREADED.
// MpGEMM uses dispatch_row_sgemm.
// Timing driver is compiled at -O0. FOLDA kernels are compiled separately at -O2.
// Each shape keeps a short stable window and is capped at 5000 ms after pack.
#include "folda/gemm.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "smegemm.h"
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/time.h>
#include <vector>

static volatile float sink = 0.0f;
static const double kPointBudgetMs = 5000.0;

static double now_ms() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static double median_copy(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static bool window_stable(const std::vector<double>& v, int width, double rel) {
  if ((int)v.size() < width) return false;
  double lo = v[v.size() - width], hi = lo, sum = 0.0;
  for (int i = (int)v.size() - width; i < (int)v.size(); ++i) {
    lo = std::min(lo, v[i]);
    hi = std::max(hi, v[i]);
    sum += v[i];
  }
  double mid = sum / width;
  if (mid <= 0.0) return false;
  return (hi - lo) / mid <= rel;
}

static void fill_data(float* x, size_t n, uint32_t seed) {
  for (size_t i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    x[i] = (static_cast<int>(seed >> 8) % 2001 - 1000) / 1000.0f;
  }
}

static double max_abs_sample(const float* x, const float* y, size_t n) {
  double e = 0.0;
  size_t stride = n > 2000000 ? (n / 2000000 + 1) : 1;
  for (size_t i = 0; i < n; i += stride)
    e = std::max(e, std::abs(static_cast<double>(x[i]) - static_cast<double>(y[i])));
  return e;
}

static double max_rel_sample(const float* ref, const float* got, size_t n) {
  double e = 0.0;
  size_t stride = n > 2000000 ? (n / 2000000 + 1) : 1;
  for (size_t i = 0; i < n; i += stride) {
    double den = std::abs(static_cast<double>(ref[i]));
    if (den < 1e-6) den = 1e-6;
    e = std::max(e, std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i])) / den);
  }
  return e;
}

typedef void (*gemm_fn)(void*);

struct Steady {
  double median_ms;
  double p5_ms;
  double p95_ms;
  int samples;
  int reps;
  double window_ms;
  int warmed;
};

static Steady from_one(double ms) {
  Steady out{};
  if (ms < 0.02) ms = 0.02;
  out.median_ms = out.p5_ms = out.p95_ms = ms;
  out.samples = 1;
  out.reps = 1;
  out.window_ms = ms;
  out.warmed = 0;
  return out;
}

static Steady finish_samples(const std::vector<double>& meas, int reps, int warmed,
                             double window_ms) {
  Steady out{};
  std::vector<double> sorted = meas;
  std::sort(sorted.begin(), sorted.end());
  out.samples = (int)meas.size();
  out.reps = reps;
  out.warmed = warmed;
  out.window_ms = window_ms;
  out.median_ms = median_copy(meas);
  out.p5_ms = sorted[(size_t)std::floor(0.05 * (sorted.size() - 1))];
  out.p95_ms = sorted[(size_t)std::ceil(0.95 * (sorted.size() - 1))];
  return out;
}

static double timed_call(gemm_fn fn, void* ctx) {
  double t0 = now_ms();
  fn(ctx);
  sink += 1.0f;
  double ms = now_ms() - t0;
  if (ms < 0.02) ms = 0.02;
  return ms;
}

static Steady time_steady(gemm_fn fn, void* ctx, double deadline_ms, double prior_ms) {
  double probe = prior_ms > 0.0 ? prior_ms : timed_call(fn, ctx);
  if (probe < 0.02) probe = 0.02;

  // Keep the already-run sample when another full call would pass the point cap.
  double remain = deadline_ms - now_ms();
  if (remain < std::max(0.20, probe * 0.90)) return from_one(probe);

  int reps = (int)std::ceil(0.8 / probe);
  if (reps < 1) reps = 1;
  if (reps > 2000) reps = 2000;
  // Shrink a batched sample so it cannot consume the remaining budget alone.
  if (reps > 1 && probe * (double)reps > remain * 0.45) {
    reps = std::max(1, (int)std::floor((remain * 0.45) / probe));
  }

  auto one_sample = [&]() {
    double a = now_ms();
    for (int r = 0; r < reps; ++r) fn(ctx);
    sink += 1.0f;
    return (now_ms() - a) / (double)reps;
  };

  std::vector<double> warm;
  warm.reserve(8);
  double warm_start = now_ms();
  while (true) {
    if (now_ms() >= deadline_ms) break;
    warm.push_back(one_sample());
    double elapsed = now_ms() - warm_start;
    if (probe >= 8.0) break;
    if ((int)warm.size() >= 2 && elapsed >= 8.0 && window_stable(warm, 2, 0.10)) break;
    if ((int)warm.size() >= 2 && elapsed >= 12.0) break;
    if ((int)warm.size() >= 6) break;
  }

  std::vector<double> meas;
  meas.reserve(16);
  double meas_start = now_ms();
  int need = 5;
  if (probe >= 400.0) need = 1;
  else if (probe >= 40.0) need = 2;
  else if (probe >= 8.0) need = 3;
  while (true) {
    if (now_ms() >= deadline_ms && !meas.empty()) break;
    if (now_ms() >= deadline_ms && meas.empty()) {
      meas.push_back(probe);
      break;
    }
    meas.push_back(one_sample());
    double elapsed = now_ms() - meas_start;
    if ((int)meas.size() >= need) {
      if (probe >= 8.0) break;
      if (elapsed >= 16.0 &&
          (window_stable(meas, std::min(4, (int)meas.size()), 0.10) || elapsed >= 28.0))
        break;
    }
    if ((int)meas.size() >= 16) break;
    if (now_ms() + std::max(0.20, probe * (double)reps) > deadline_ms) break;
  }
  if (meas.empty()) meas.push_back(probe);
  return finish_samples(meas, reps, (int)warm.size(), now_ms() - meas_start);
}

struct AccCtx {
  int m, n, k;
  float *a, *b, *c;
};
struct MpCtx {
  int m, n, k;
  float *a, *b, *c;
};
struct FoldaCtx {
  FoldaGemm* plan;
  int m, n, k;
  const float* a;
  float* c;
  int workers;
};

static void call_acc(void* p) {
  auto* c = static_cast<AccCtx*>(p);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c->m, c->n, c->k, 1.0f,
              c->a, c->k, c->b, c->n, 0.0f, c->c, c->n);
}
static void call_row(void* p) {
  auto* c = static_cast<MpCtx*>(p);
  dispatch_row_sgemm(c->m, c->n, c->k, c->a, c->b, c->c);
}
static void call_folda(void* p) {
  auto* c = static_cast<FoldaCtx*>(p);
  folda_execute_auto(c->plan, 0, c->a, c->k, c->c, c->n, 1.0f, 0.0f, c->workers, 1);
}

static bool already_done(const std::string& path, int m, int n, int k) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    int a = 0, b = 0, c = 0;
    if (std::sscanf(line.c_str(), "%d,%d,%d,", &a, &b, &c) == 3 && a == m && b == n &&
        c == k)
      return true;
  }
  return false;
}

int main(int argc, char** argv) {
  const std::string out_path = argc > 1 ? argv[1] : "results/gemm/steady_volume.csv";
  const int mode_smoke = argc > 2 && std::string(argv[2]) == "smoke";
  const int mode_directed = argc > 2 && std::string(argv[2]) == "directed";
  const int workers_budget = 10;
  unsetenv("VECLIB_MAXIMUM_THREADS");
  BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);

  FILE* out = std::fopen(out_path.c_str(), "a+");
  if (!out) {
    std::perror(out_path.c_str());
    return 2;
  }
  std::fseek(out, 0, SEEK_END);
  if (std::ftell(out) == 0) {
    std::fprintf(out,
                 "m,n,k,status,working_bytes,flops,"
                 "acc_ms,acc_p5,acc_p95,acc_samples,acc_reps,acc_window_ms,"
                 "row_ms,row_p5,row_p95,row_samples,row_reps,row_window_ms,"
                 "disp_ms,disp_p5,disp_p95,disp_samples,disp_reps,disp_window_ms,"
                 "folda_ms,folda_p5,folda_p95,folda_samples,folda_reps,folda_window_ms,"
                 "pct_row,pct_disp,pct_folda,"
                 "err_row_abs,err_row_rel,err_disp_abs,err_disp_rel,err_folda_abs,err_folda_rel,"
                 "ok_row,ok_disp,ok_folda,workers,schedule_matrix,schedule_axis,schedule_parts,schedule_k_block\n");
    std::fflush(out);
  }

  const int dims[] = {1,    2,    4,    8,    16,   32,   64,  128,
                      256,  512,  1024, 2048, 4096, 8192, 16384};
  struct Shape {
    int m, n, k;
    unsigned long long flops;
  };
  std::vector<Shape> shapes;
  if (mode_smoke) {
    shapes = {{1, 1, 4096, 2ull * 1 * 1 * 4096},
              {1, 256, 512, 2ull * 1 * 256 * 512},
              {2, 256, 512, 2ull * 2 * 256 * 512},
              {1, 4096, 4096, 2ull * 1 * 4096 * 4096},
              {128, 1, 4096, 2ull * 128 * 1 * 4096},
              {2048, 2048, 2048, 2ull * 2048 * 2048 * 2048},
              {4096, 4096, 4096, 2ull * 4096 * 4096 * 4096},
              {8192, 8192, 8192, 2ull * 8192 * 8192 * 8192},
              {128, 4096, 8192, 2ull * 128 * 4096 * 8192}};
  } else if (mode_directed) {
    shapes = {{1, 1, 4096, 2ull * 1 * 1 * 4096},
              {1, 256, 512, 2ull * 1 * 256 * 512},
              {1, 512, 512, 2ull * 1 * 512 * 512},
              {1, 4096, 4096, 2ull * 1 * 4096 * 4096},
              {2, 256, 512, 2ull * 2 * 256 * 512},
              {16, 1, 4096, 2ull * 16 * 1 * 4096},
              {32, 1, 4096, 2ull * 32 * 1 * 4096},
              {64, 1, 4096, 2ull * 64 * 1 * 4096},
              {128, 1, 4096, 2ull * 128 * 1 * 4096},
              {256, 256, 256, 2ull * 256 * 256 * 256},
              {2048, 2048, 2048, 2ull * 2048 * 2048 * 2048},
              {4096, 4096, 4096, 2ull * 4096 * 4096 * 4096},
              {8192, 8192, 8192, 2ull * 8192 * 8192 * 8192},
              {128, 4096, 8192, 2ull * 128 * 4096 * 8192},
              {16384, 2048, 16384, 2ull * 16384 * 2048 * 16384},
              {16384, 4096, 16384, 2ull * 16384 * 4096 * 16384}};
  } else {
    for (int m : dims)
      for (int n : dims)
        for (int k : dims)
          shapes.push_back({m, n, k, 2ull * (unsigned long long)m * n * k});
    std::sort(shapes.begin(), shapes.end(), [](const Shape& a, const Shape& b) {
      if (a.flops != b.flops) return a.flops < b.flops;
      if (a.m != b.m) return a.m < b.m;
      if (a.n != b.n) return a.n < b.n;
      return a.k < b.k;
    });
  }

  const unsigned long long max_working_bytes = 10ull * 1024ull * 1024ull * 1024ull;
  int nfail = 0;
  for (const auto& s : shapes) {
    if (already_done(out_path, s.m, s.n, s.k)) {
      std::fprintf(stderr, "skip %d %d %d\n", s.m, s.n, s.k);
      continue;
    }
    size_t na = (size_t)s.m * (size_t)s.k;
    size_t nb = (size_t)s.k * (size_t)s.n;
    size_t nc = (size_t)s.m * (size_t)s.n;
    unsigned long long bytes =
        (unsigned long long)(na + nb + 3ull * nc + nb + na) * sizeof(float);
    if (bytes > max_working_bytes) {
      std::fprintf(out, "%d,%d,%d,skipped_memory,%llu,%llu\n", s.m, s.n, s.k, bytes,
                   s.flops);
      std::fflush(out);
      std::fprintf(stderr, "skip-memory %d %d %d bytes=%llu\n", s.m, s.n, s.k, bytes);
      ++nfail;
      continue;
    }

    float* a = (float*)std::malloc(na * sizeof(float));
    float* b = (float*)std::malloc(nb * sizeof(float));
    float* ca = (float*)std::malloc(nc * sizeof(float));
    float* cr = (float*)std::malloc(nc * sizeof(float));
    float* cf = (float*)std::malloc(nc * sizeof(float));
    if (!a || !b || !ca || !cr || !cf) {
      std::fprintf(out, "%d,%d,%d,alloc_failed,%llu,%llu\n", s.m, s.n, s.k, bytes,
                   s.flops);
      std::fflush(out);
      std::free(a);
      std::free(b);
      std::free(ca);
      std::free(cr);
      std::free(cf);
      ++nfail;
      continue;
    }

    fill_data(a, na, 19417u + (uint32_t)s.m + 17u * (uint32_t)s.k);
    fill_data(b, nb, 19447u + (uint32_t)s.n + 13u * (uint32_t)s.k);
    std::memset(ca, 0, nc * sizeof(float));
    std::memset(cr, 0, nc * sizeof(float));
    std::memset(cf, 0, nc * sizeof(float));

    FoldaGemm* plan = folda_pack(s.m, s.n, s.k, 0, b, s.n);
    if (!plan) {
      std::fprintf(out, "%d,%d,%d,pack_failed,%llu,%llu\n", s.m, s.n, s.k, bytes,
                   s.flops);
      std::fflush(out);
      std::free(a);
      std::free(b);
      std::free(ca);
      std::free(cr);
      std::free(cf);
      ++nfail;
      continue;
    }
    int chosen_workers = 0, chosen_matrix = 0, chosen_axis = 0, chosen_parts = 0;
    int chosen_k_block = 0;
    if (folda_choose_schedule_ex(s.m, s.n, s.k, workers_budget, 1, &chosen_workers,
                                 &chosen_matrix, &chosen_axis, &chosen_parts,
                                 &chosen_k_block)) {
      std::fprintf(out, "%d,%d,%d,schedule_failed,%llu,%llu\n", s.m, s.n, s.k, bytes,
                   s.flops);
      std::fflush(out);
      folda_free(plan);
      std::free(a);
      std::free(b);
      std::free(ca);
      std::free(cr);
      std::free(cf);
      ++nfail;
      continue;
    }

    AccCtx acc{s.m, s.n, s.k, a, b, ca};
    MpCtx row{s.m, s.n, s.k, a, b, cr};
    FoldaCtx folda{plan, s.m, s.n, s.k, a, cf, workers_budget};

    double point_t0 = now_ms();
    double deadline = point_t0 + kPointBudgetMs;

    double acc0 = timed_call(call_acc, &acc);
    double row0 = timed_call(call_row, &row);
    double folda0 = timed_call(call_folda, &folda);

    double err_row_abs = max_abs_sample(ca, cr, nc);
    double err_row_rel = max_rel_sample(ca, cr, nc);
    double err_disp_abs = 0.0;
    double err_disp_rel = 0.0;
    double err_folda_abs = max_abs_sample(ca, cf, nc);
    double err_folda_rel = max_rel_sample(ca, cf, nc);
    int ok_row = (err_row_abs <= 2e-3 * std::sqrt((double)s.k) || err_row_rel <= 2e-3);
    int ok_disp = 1;
    int ok_folda =
        (err_folda_abs <= 2e-3 * std::sqrt((double)s.k) || err_folda_rel <= 2e-3);

    auto method_deadline = [&](int left) {
      double now = now_ms();
      if (now >= deadline) return now;
      return now + (deadline - now) / (double)left;
    };

    Steady t_acc = time_steady(call_acc, &acc, method_deadline(3), acc0);
    Steady t_row = time_steady(call_row, &row, method_deadline(2), row0);
    Steady t_disp{};
    Steady t_folda = time_steady(call_folda, &folda, method_deadline(1), folda0);
    double point_ms = now_ms() - point_t0;

    double pct_row = t_row.median_ms > 0.0 ? 100.0 * t_acc.median_ms / t_row.median_ms : 0.0;
    double pct_disp = 0.0;
    double pct_folda =
        t_folda.median_ms > 0.0 ? 100.0 * t_acc.median_ms / t_folda.median_ms : 0.0;

    std::fprintf(
        out,
        "%d,%d,%d,ok,%llu,%llu,"
        "%.8f,%.8f,%.8f,%d,%d,%.4f,"
        "%.8f,%.8f,%.8f,%d,%d,%.4f,"
        "%.8f,%.8f,%.8f,%d,%d,%.4f,"
        "%.8f,%.8f,%.8f,%d,%d,%.4f,"
        "%.6f,%.6f,%.6f,"
        "%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,"
        "%d,%d,%d,%d,%d,%d,%d,%d\n",
        s.m, s.n, s.k, bytes, s.flops, t_acc.median_ms, t_acc.p5_ms, t_acc.p95_ms,
        t_acc.samples, t_acc.reps, t_acc.window_ms, t_row.median_ms, t_row.p5_ms,
        t_row.p95_ms, t_row.samples, t_row.reps, t_row.window_ms, t_disp.median_ms,
        t_disp.p5_ms, t_disp.p95_ms, t_disp.samples, t_disp.reps, t_disp.window_ms,
        t_folda.median_ms, t_folda.p5_ms, t_folda.p95_ms, t_folda.samples,
        t_folda.reps, t_folda.window_ms, pct_row, pct_disp, pct_folda, err_row_abs,
        err_row_rel, err_disp_abs, err_disp_rel, err_folda_abs, err_folda_rel, ok_row,
        ok_disp, ok_folda, chosen_workers, chosen_matrix, chosen_axis, chosen_parts,
        chosen_k_block);
    std::fflush(out);
    std::fprintf(stderr,
                 "done %d %d %d acc=%.4f row=%.4f folda=%.4f pct_row=%.2f "
                 "pct_folda=%.2f ok=%d/%d/%d sched=%d/%d/%d/k%d point_ms=%.1f\n",
                 s.m, s.n, s.k, t_acc.median_ms, t_row.median_ms, t_folda.median_ms,
                 pct_row, pct_folda, ok_row, ok_disp, ok_folda, chosen_workers,
                 chosen_matrix, chosen_axis, chosen_k_block, point_ms);

    folda_free(plan);
    std::free(a);
    std::free(b);
    std::free(ca);
    std::free(cr);
    std::free(cf);
    if (!ok_row || !ok_folda) ++nfail;
  }

  std::fclose(out);
  if (sink == 1234567.0f) std::fprintf(stderr, "sink %f\n", sink);
  return nfail ? 2 : 0;
}
