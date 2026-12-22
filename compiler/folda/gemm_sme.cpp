#include "gemm.h"
#include <arm_sme.h>
#include <algorithm>
#include <cstdint>

// Only SME + F32F32. Do not infer a streaming vector length from normal SVE.
__arm_locally_streaming __attribute__((noinline))
int folda_streaming_width() { return svcntw(); }

__arm_new("za") __arm_locally_streaming __attribute__((noinline))
void folda_outer(int k, const float *a, const float *b, float *c, int ldc) {
    const int l = svcntw();
    const auto pg = svptrue_b32();
    svzero_za();
#pragma clang loop unroll_count(4)
    for (int p = 0; p < k; ++p, a += 2*l, b += 2*l) {
        auto a0 = svld1_f32(pg,a), a1 = svld1_f32(pg,a+l);
        auto b0 = svld1_f32(pg,b), b1 = svld1_f32(pg,b+l);
        svmopa_za32_f32_m(0,pg,pg,a0,b0);
        svmopa_za32_f32_m(1,pg,pg,a0,b1);
        svmopa_za32_f32_m(2,pg,pg,a1,b0);
        svmopa_za32_f32_m(3,pg,pg,a1,b1);
    }
    for (int i = 0; i < l; ++i) {
        auto row = c + size_t(i)*ldc;
        svst1_hor_za32(0,i,pg,row);
        svst1_hor_za32(1,i,pg,row+l);
        svst1_hor_za32(2,i,pg,row+size_t(l)*ldc);
        svst1_hor_za32(3,i,pg,row+size_t(l)*ldc+l);
    }
}

template<int RowGroups, int ColGroups>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void folda_outer_rect_impl(int k, const float *a, const float *b, float *c,
                                  int ldc, int rows, int cols) {
    static_assert(RowGroups >= 1 && RowGroups <= 2);
    static_assert(ColGroups >= 1 && ColGroups <= 2);
    const int l = svcntw();
    auto p0 = svwhilelt_b32(uint32_t(0), uint32_t(std::min(rows, l)));
    auto p1 = svwhilelt_b32(uint32_t(l), uint32_t(rows));
    auto q0 = svwhilelt_b32(uint32_t(0), uint32_t(std::min(cols, l)));
    auto q1 = svwhilelt_b32(uint32_t(l), uint32_t(cols));
    svzero_za();
#pragma clang loop unroll_count(4)
    for (int p = 0; p < k; ++p, a += 2 * l, b += 2 * l) {
        auto a0 = svld1_f32(p0, a);
        auto b0 = svld1_f32(q0, b);
        svmopa_za32_f32_m(0, p0, q0, a0, b0);
        if constexpr (ColGroups == 2)
            svmopa_za32_f32_m(1, p0, q1, a0, svld1_f32(q1, b + l));
        if constexpr (RowGroups == 2) {
            auto a1 = svld1_f32(p1, a + l);
            svmopa_za32_f32_m(ColGroups, p1, q0, a1, b0);
            if constexpr (ColGroups == 2)
                svmopa_za32_f32_m(3, p1, q1, a1, svld1_f32(q1, b + l));
        }
    }
    for (int r = 0; r < std::min(rows, l); ++r) {
        auto row = c + size_t(r) * ldc;
        svst1_hor_za32(0, r, q0, row);
        if constexpr (ColGroups == 2)
            svst1_hor_za32(1, r, q1, row + l);
    }
    if constexpr (RowGroups == 2) {
        for (int r = l; r < rows; ++r) {
            auto row = c + size_t(r) * ldc;
            svst1_hor_za32(ColGroups, r - l, q0, row);
            if constexpr (ColGroups == 2)
                svst1_hor_za32(3, r - l, q1, row + l);
        }
    }
}

// The active ZA topology follows the valid M/N rectangle. The same FOLDA
// kernel handles full tiles and both tails without a fixed padded shape.
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
void folda_outer_rect(int k, const float *a, const float *b, float *c, int ldc,
                      int rows, int cols) {
    const int l = svcntw();
    if (rows <= 0 || rows > 2 * l || cols <= 0 || cols > 2 * l)
        __builtin_trap();
    if (rows <= l && cols <= l)
        folda_outer_rect_impl<1, 1>(k, a, b, c, ldc, rows, cols);
    else if (rows <= l)
        folda_outer_rect_impl<1, 2>(k, a, b, c, ldc, rows, cols);
    else if (cols <= l)
        folda_outer_rect_impl<2, 1>(k, a, b, c, ldc, rows, cols);
    else
        folda_outer_rect_impl<2, 2>(k, a, b, c, ldc, rows, cols);
}

// Compatibility entry for a full-width row tail.
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
void folda_outer_rows(int k, const float *a, const float *b, float *c, int ldc, int rows) {
    folda_outer_rect(k, a, b, c, ldc, rows, 2 * svcntw());
}
