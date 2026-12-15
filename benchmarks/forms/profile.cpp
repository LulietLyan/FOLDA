#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using Clock = std::chrono::steady_clock;

__attribute__((noinline)) static void triad(float *out, const float *left,
                                           const float *right, int size) {
  for (int index = 0; index < size; ++index)
    out[index] = left[index] + 0.375f * right[index];
}

int main() {
  unsigned long sve, sme;
  asm volatile("cntb %0" : "=r"(sve));
  asm volatile("rdsvl %0, #1" : "=r"(sme));
  std::printf("SVE_bytes=%lu streaming_bytes=%lu\n", sve, sme);
  for (int size : {1 << 15, 1 << 24}) {
    std::vector<float> left(size, 1.f), right(size, 2.f), out(size);
    int repeats = (1 << 24) / size;
    for (int round = 0; round < 9; ++round) {
      auto start = Clock::now();
      for (int repeat = 0; repeat < repeats; ++repeat) {
        triad(out.data(), left.data(), right.data(), size);
        asm volatile("" ::: "memory");
      }
      double seconds = std::chrono::duration<double>(Clock::now() - start).count();
      std::printf("size=%d round=%d useful_GB_s=%.6f\n", size, round,
                  double(3 * sizeof(float)) * size * repeats / seconds / 1e9);
      if (!std::all_of(out.begin(), out.end(), [](float value) { return value == 1.75f; }))
        return 1;
    }
  }
}
