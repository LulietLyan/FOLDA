#include "gemm.h"
#include <arm_sme.h>
#include <algorithm>
#include <cstdint>

extern "C" int folda_f16_sme() {
    return folda_sme_lanes() > 0;
}

template<int RowGroups, int ColGroups>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void outer_f16_impl(int k_pairs, const __fp16 *a, const __fp16 *b, float *c,
                           int ldc, int rows, int cols) {
    const int l = svcntw();
    const int span = 2 * l;
    auto p0 = svwhilelt_b16(uint32_t(0), uint32_t(std::min(rows, l) * 2));
    auto p1 = svwhilelt_b16(uint32_t(0), uint32_t(std::max(0, rows - l) * 2));
    auto q0 = svwhilelt_b16(uint32_t(0), uint32_t(std::min(cols, l) * 2));
    auto q1 = svwhilelt_b16(uint32_t(0), uint32_t(std::max(0, cols - l) * 2));
    auto s0 = svwhilelt_b32(uint32_t(0), uint32_t(std::min(cols, l)));
    auto s1 = svwhilelt_b32(uint32_t(0), uint32_t(std::max(0, cols - l)));
    svzero_za();
    for (int kp = 0; kp < k_pairs; ++kp, a += 2 * span, b += 2 * span) {
        auto a0 = svld1_f16(p0, a);
        auto b0 = svld1_f16(q0, b);
        svmopa_za32_f16_m(0, p0, q0, a0, b0);
        if constexpr (ColGroups == 2)
            svmopa_za32_f16_m(1, p0, q1, a0, svld1_f16(q1, b + span));
        if constexpr (RowGroups == 2) {
            auto a1 = svld1_f16(p1, a + span);
            svmopa_za32_f16_m(ColGroups, p1, q0, a1, b0);
            if constexpr (ColGroups == 2)
                svmopa_za32_f16_m(3, p1, q1, a1, svld1_f16(q1, b + span));
        }
    }
    for (int r = 0; r < std::min(rows, l); ++r) {
        auto row = c + size_t(r) * ldc;
        svst1_hor_za32(0, r, s0, row);
        if constexpr (ColGroups == 2)
            svst1_hor_za32(1, r, s1, row + l);
    }
    if constexpr (RowGroups == 2) {
        for (int r = l; r < rows; ++r) {
            auto row = c + size_t(r) * ldc;
            svst1_hor_za32(ColGroups, r - l, s0, row);
            if constexpr (ColGroups == 2)
                svst1_hor_za32(3, r - l, s1, row + l);
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((noinline))
void folda_outer_f16(int k_pairs, const __fp16 *a, const __fp16 *b, float *c,
                     int ldc, int rows, int cols) {
    const int l = svcntw();
    if (rows <= 0 || rows > 2 * l || cols <= 0 || cols > 2 * l || k_pairs < 0)
        __builtin_trap();
    if (rows <= l && cols <= l)
        outer_f16_impl<1, 1>(k_pairs, a, b, c, ldc, rows, cols);
    else if (rows <= l)
        outer_f16_impl<1, 2>(k_pairs, a, b, c, ldc, rows, cols);
    else if (cols <= l)
        outer_f16_impl<2, 1>(k_pairs, a, b, c, ldc, rows, cols);
    else
        outer_f16_impl<2, 2>(k_pairs, a, b, c, ldc, rows, cols);
}
