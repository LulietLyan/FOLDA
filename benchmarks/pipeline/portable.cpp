#include "folda/row_queue.h"
#ifdef FOLDA_NATIVE
#include "folda/gemm.h"
#include <cstdlib>
#elif defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#else
#include <cblas.h>
#endif
#include <cmath>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
#ifdef SCIPY_BLAS
#define cblas_sgemm scipy_cblas_sgemm
#endif

using folda::RowQueue;
#if defined(__APPLE__) && !defined(FOLDA_NATIVE)
EXPORT int set_blas_mode(int limit) {
  auto mode = limit == 1 ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED;
  BLASSetThreading(mode);
  return BLASGetThreading() == mode;
}
#elif !defined(FOLDA_NATIVE)
static_assert(sizeof(blasint) == 4);
#endif

static void multiply_rows(bool tb,int m,int n,int k,const float *a,int lda,
                          const float *b,int ldb,float *c,int ldc) {
#ifdef FOLDA_NATIVE
  // All descriptors here are compiler-generated. Never retry a failed call via BLAS.
  if (folda_mm(m,n,k,0,tb,a,lda,b,ldb,c,ldc,1.f,0.f,-1)) std::abort();
#else
  cblas_sgemm(CblasRowMajor,CblasNoTrans,tb ? CblasTrans : CblasNoTrans,
              m,n,k,1.f,a,lda,b,ldb,0.f,c,ldc);
#endif
}

EXPORT RowQueue *create_queue(int grain) { return new RowQueue(grain); }
EXPORT void destroy_queue(RowQueue *queue) { delete queue; }
EXPORT int take_cuts(RowQueue *queue) { return queue->take_cuts(); }

struct Step {
  int op, first, count, offset, bank;
};

static int projection(RowQueue *queue, int assist, int stripe, int width, int columns, int branches,
                   int events, const Step *steps, const float *input, const float *gain,
                   const float *weights, float *output, float *work, void *plan) {
  int taken = 0;
  int stride = columns * branches;
  auto multiply = [&](const Step &reader, int first, int count) {
#ifdef FOLDA_NATIVE
    if (plan) {
      if (branches!=1 || reader.op ||
          folda_prefix(static_cast<FoldaGemm *>(plan),count,stride,width,
                       work + reader.offset + first * width,output + (reader.first + first) * stride))
        std::abort();
      return;
    }
#else
    (void)plan;
#endif
    multiply_rows(false, count, columns, width, work + reader.offset + first * width, width,
                weights + reader.op * columns,
                stride, output + (reader.first + first) * stride + reader.op * columns, stride);
  };
  for (int index = 0; index < events; ++index) {
    const auto step = steps[index];
    auto packed = work + step.offset;
    if (step.op == -1) {
      auto normalize = [=](int first, int count) {
        for (int row = first; row < first + count; ++row) {
          auto source = input + (step.first + row) * width;
          auto dest = packed + row * width;
          float sum = 0;
          for (int col = 0; col < width; ++col)
            sum += source[col] * source[col];
          float scale = 1.f / std::sqrt(sum / width + 1e-6f);
          for (int col = 0; col < width; ++col)
            dest[col] = source[col] * scale * gain[col];
        }
      };
      if (queue)
        queue->submit(step.bank, step.count, normalize);
      else
        normalize(0, step.count);
    } else if (step.op == -2 && stripe) {
      taken += queue->consume(step.bank, step.count, assist, stripe, [&](int first, int count) {
        for (int branch = 1; branch <= branches; ++branch)
          multiply(steps[index + branch], first, count);
      });
      index += branches;
    } else if (step.op == -2) {
      taken += queue->join(step.bank, assist, step.count);
    } else {
      multiply(step, 0, step.count);
    }
  }
  return taken;
}

EXPORT int project(RowQueue *queue, int assist, int stripe, int width, int columns, int branches,
                   int events, const Step *steps, const float *input, const float *gain,
                   const float *weights, float *output, float *work) {
  return projection(queue,assist,stripe,width,columns,branches,events,steps,input,gain,
                    weights,output,work,nullptr);
}

#ifdef FOLDA_NATIVE
EXPORT int project_packed(RowQueue *queue, int assist, int width, int columns, int events,
                          const Step *steps, const float *input, const float *gain,
                          FoldaGemm *plan, float *output, float *work) {
  if (!plan) return -1;
  return projection(queue,assist,0,width,columns,1,events,steps,input,gain,nullptr,output,work,plan);
}
#endif

struct Tile {
  int start, rows, lo, hi;
};
struct Range {
  int lo, hi;
};
struct Event {
  int op, tile, first, rows, offset;
};

#ifdef FOLDA_NATIVE
struct PrefixPanels {
  FoldaGemm *key=nullptr, *value=nullptr;
  PrefixPanels() = default;
  PrefixPanels(const PrefixPanels &) = delete;
  PrefixPanels &operator=(const PrefixPanels &) = delete;
  ~PrefixPanels() { folda_free(key); folda_free(value); }

  // Read K[token,dim] and V[dim,token] directly from the two ggml cache views.
  void pack(int n,int dim,const float *k,int ldk,const float *v,int ldv) {
    if (folda_repack(&key,n,dim,1,k,ldk) || folda_repack(&value,dim,n,1,v,ldv))
      std::abort();
  }
};
#else
struct PrefixPanels;
#endif

static int run_attention(RowQueue *queue, int assist, int stripe, int dim, int events, const Event *steps,
                     const Tile *tiles, const Range *ranges, const float *query, const float *key,
                     const float *value, float *output, float *work, float *scales, PrefixPanels *panels) {
  int taken = 0;
  float scale = 1.f / std::sqrt(float(dim));
  for (int index = 0; index < events; ++index) {
    const auto step = steps[index];
    const auto tile = tiles[step.tile];
    int width = tile.hi - tile.lo;
    int bank = step.tile % 2;
    auto raw = work + step.offset;
    auto multiply = [&](int start, int count) {
      int first = tile.start + start;
      auto dest = output + first * dim;
#ifdef FOLDA_NATIVE
      if (panels) {
        if (folda_rectangle(panels->value,count,dim,width,raw+start*width,dest)) std::abort();
      } else
#endif
      multiply_rows(false, count, dim, width, raw + start * width, width,
                    value + tile.lo * dim, dim, dest, dim);
      for (int row = 0; row < count; ++row)
        for (int col = 0; col < dim; ++col)
          dest[row * dim + col] *= scales[first + row];
    };
    if (step.op == 0) {
#ifdef FOLDA_NATIVE
      if (panels) {
        if (tile.lo || folda_rectangle(panels->key,tile.rows,width,dim,
                                      query+tile.start*dim,raw)) std::abort();
      } else
#endif
      multiply_rows(true, tile.rows, width, dim,
                  query + tile.start * dim, dim, key + tile.lo * dim, dim, raw, width);
    } else if (step.op == 1) {
      auto softmax = [=](int first, int count) {
        for (int row = first; row < first + count; ++row) {
          auto scores = raw + row * width;
          auto range = ranges[tile.start + row];
          auto begin = scores + (range.lo - tile.lo);
          auto end = scores + (range.hi - tile.lo);
          std::fill(scores, begin, 0.f);
          std::fill(end, scores + width, 0.f);
#ifdef FOLDA_VDSP
          thread_local std::vector<float> tmp;
          int length = range.hi - range.lo;
          if (tmp.size() < size_t(length))
            tmp.resize(length);
          float maximum, sum;
          vDSP_maxv(begin, 1, &maximum, length);
          float shift = -maximum;
          vDSP_vsadd(begin, 1, &shift, tmp.data(), 1, length);
          vDSP_vsmul(tmp.data(), 1, &scale, tmp.data(), 1, length);
          vvexpf(begin, tmp.data(), &length);
          vDSP_sve(begin, 1, &sum, length);
#else
          float maximum = *std::max_element(begin, end);
          float sum = 0;
          for (auto entry = begin; entry != end; ++entry) {
            *entry = std::exp((*entry - maximum) * scale);
            sum += *entry;
          }
#endif
          scales[tile.start + row] = 1.f / sum;
        }
      };
      if (queue)
        queue->submit(bank, tile.rows, softmax);
      else
        softmax(0, tile.rows);
    } else if (step.op == 2 && stripe) {
      taken += queue->consume(bank, step.rows, assist, stripe, multiply);
      ++index;
    } else if (step.op == 2) {
      if (queue)
        taken += queue->join(bank, assist, step.rows);
    } else {
      multiply(step.first, step.rows);
    }
  }
  return taken;
}

EXPORT int attention(RowQueue *queue, int assist, int stripe, int dim, int events, const Event *steps,
                     const Tile *tiles, const Range *ranges, const float *query, const float *key,
                     const float *value, float *output, float *work, float *scales) {
  return run_attention(queue,assist,stripe,dim,events,steps,tiles,ranges,query,key,value,
                       output,work,scales,nullptr);
}
