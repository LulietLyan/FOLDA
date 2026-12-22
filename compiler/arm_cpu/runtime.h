#pragma once
#include <arm_neon.h>
#include "folda/self_hosted.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdlib>
#ifdef FOLDA_EXTERNAL_REFERENCE
#include <Accelerate/Accelerate.h>
#endif
// Matrices are FP32, compact row-major, with separate input and output buffers.
// Space: 2*m*R + 2*R floats in work. M must be positive and 2*m*R fit in int.
#define ARGS int m,float* x,float* g,float* u,float* b,float* combined,float* y,float* work
using Prepare = void(*)(const float*,const float*,float*);
struct Entry {
    const char* name;
    void(*fn)(ARGS);
    Prepare prepare = nullptr;
    int weight_floats = 0; // prepared projections, in combined
    int x_stride = 0;      // additional work = ceil(m/16)*16*x_stride
    // If present, prepare b into a separate R*D buffer and pass it as b.
    // Allocate scratch using padded_m=ceil(m/16)*16 for both projections.
    void (*prepare_down)(const float*,float*) = nullptr;
};

[[maybe_unused]] static void join_weights(int d,int r,const float* g,const float* u,float* combined){
    for(int i=0;i<d;i++){
        std::memcpy(combined+2*i*r,g+i*r,r*sizeof(float));
        std::memcpy(combined+(2*i+1)*r,u+i*r,r*sizeof(float));
    }
}
static void mm_accelerate(int m,int k,int n,float* a,float* b,float* c){
#ifdef FOLDA_EXTERNAL_REFERENCE
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1,a,k,b,n,0,c,n);
#else
    (void)m; (void)k; (void)n; (void)a; (void)b; (void)c;
    std::abort();
#endif
}
static void mm_self(int m,int k,int n,float* a,float* b,float* c){
    folda::self_mm(m,k,n,a,b,c);
}
// Row i writes H[i] at offset i*r. In the joined case this is below
// the current input pair for i>0. No future input row is overwritten.
static void gate_rows(int m,int r,float* gate,float* up,int stride,float* tmp){
    for(int i=0;i<m;i++){
        float* g=gate+i*stride;
        float* u=up+i*stride;
        float* dst=gate+i*r;
        for(int j=0;j<r;j+=4)vst1q_f32(tmp+j,vnegq_f32(vld1q_f32(g+j)));
        for(int j=0;j<r;j++) tmp[r+j]=std::exp(tmp[j]);
        for(int j=0;j<r;j+=4){
            auto v=vdivq_f32(vld1q_f32(g+j),vaddq_f32(vdupq_n_f32(1.f),vld1q_f32(tmp+r+j)));
            vst1q_f32(dst+j,vmulq_f32(v,vld1q_f32(u+j)));
        }
    }
}

template<int D,int R,int Pad>
static void prepare_join(const float* g,const float* u,float* z){
    for(int k=0;k<D;k++){
        auto *row=z+k*(2*R+Pad);
        std::copy_n(g+k*R,R,row);
        std::copy_n(u+k*R,R,row+R);
    }
}
template<int D,int R,int Pad>
static void prepare_split(const float* g,const float* u,float* z){
    for(int k=0;k<D;k++){
        std::copy_n(g+k*R,R,z+k*(R+Pad));
        std::copy_n(u+k*R,R,z+(D+k)*(R+Pad));
    }
}
