#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" int single_thread() {
#ifdef __APPLE__
  BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
  return BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED;
#else
  return openblas_get_num_threads() == 1;
#endif
}

struct Step {
  const float *left, *right;
  float *result;
  int op, cols, inner, lstride, rstride, stride, lhs_rows, rhs_rows, out_rows;
};

static float dot(const float *left, const float *right, int count) {
  float32x4_t first = vdupq_n_f32(0.f), second = first, third = first, fourth = first;
  int index = 0;
  for (; index + 16 <= count; index += 16) {
    first = vaddq_f32(first, vmulq_f32(vld1q_f32(left + index), vld1q_f32(right + index)));
    second = vaddq_f32(second, vmulq_f32(vld1q_f32(left + index + 4), vld1q_f32(right + index + 4)));
    third = vaddq_f32(third, vmulq_f32(vld1q_f32(left + index + 8), vld1q_f32(right + index + 8)));
    fourth = vaddq_f32(fourth, vmulq_f32(vld1q_f32(left + index + 12), vld1q_f32(right + index + 12)));
  }
  float total = vaddvq_f32(vaddq_f32(vaddq_f32(first, second), vaddq_f32(third, fourth)));
  for (; index < count; ++index) total += left[index] * right[index];
  return total;
}

extern "C" void execute(const Step *steps, int count, int rows, int block, int hidden) {
  for (int begin = 0; begin < rows; begin += block) {
    int extent = std::min(block, rows - begin);
    for (int index = 0; index < count; ++index) {
      auto &step = steps[index];
      auto left = step.left + begin * step.lhs_rows;
      auto right = step.right + begin * step.rhs_rows;
      auto out = step.result + begin * step.out_rows;
      if (step.op <= 1) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, step.op == 1 ? CblasTrans : CblasNoTrans,
                    extent, step.cols, step.inner, 1.f, left, step.lstride, right,
                    step.rstride, 0.f, out, step.stride);
        continue;
      }
      for (int row = 0; row < extent; ++row) {
        if (step.op == 2 || step.op == 3) {
          float value = dot(left, right, step.inner);
          out[0] = step.op == 2 ? 1.f / std::sqrt(value / hidden + 1.e-6f)
                                : value / std::sqrt(float(hidden));
        } else if (step.op == 4) {
          for (int col = 0; col < step.cols; ++col) out[col] = left[col] * right[0];
        } else if (step.op == 5) {
          for (int col = 0; col < step.cols; ++col) out[col] = std::max(left[col], 0.f);
        } else {
          std::memcpy(out, left, sizeof(float) * step.inner);
          std::memcpy(out + step.inner, right, sizeof(float) * (step.cols - step.inner));
        }
        left += step.lstride;
        right += step.rstride;
        out += step.stride;
      }
    }
  }
}

#ifndef __APPLE__
extern "C" int sample(const Step *steps, int count, int rows, int block, int hidden,
                      int repeats, int type, int event, uint64_t *readings) {
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = type;
  attr.config = event;
  attr.disabled = 1;
  attr.exclude_kernel = 1;
  attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  int descriptor = syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
  if (descriptor < 0) return -1;
  bool ok = ioctl(descriptor, PERF_EVENT_IOC_ENABLE, 0) == 0;
  for (int repeat = 0; repeat < repeats; ++repeat)
    execute(steps, count, rows, block, hidden);
  ok = ok && ioctl(descriptor, PERF_EVENT_IOC_DISABLE, 0) == 0;
  ok = ok && read(descriptor, readings, 24) == 24;
  close(descriptor);
  return ok ? 0 : -2;
}
#endif
