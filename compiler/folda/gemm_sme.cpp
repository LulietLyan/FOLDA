#include "gemm.h"
#include <arm_sme.h>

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
