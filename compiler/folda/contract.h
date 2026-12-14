#pragma once
#include <algorithm>
#include <cstddef>
#ifdef __APPLE__
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#endif
// For static affine Y=(XW^T+b)*scale+shift, Y*1 has a K-element weight.
// Preparation only reads parameters. Every request reads all of X.
extern "C" void compress(int n,int k,float* w,double* scale,double* shift,double* p){
    std::fill_n(p,k+1,0.);
    for(int c=0;c<n;c++){
        auto row=w+size_t(c)*k;
        double s=scale[c];
        for(int h=0;h<k;h++)p[h]+=s*row[h];
        p[k]+=shift[c];
    }
}
#if defined(__APPLE__)
struct DotJob{
    int m,k;
    float* x;
    double* p;
    float* y;
    static void run(void* ctx,size_t task){
        auto [m,k,x,p,y]=*static_cast<DotJob*>(ctx);
        for(int i=m*task/4;i<int(m*(task+1)/4);i++){
            auto row=x+size_t(i)*k;
            float64x2_t a={},b={},c={},d={};
            int h=0;
            for(;h+8<=k;h+=8){
                auto u=vld1q_f32(row+h),v=vld1q_f32(row+h+4);
                a=vfmaq_f64(a,vcvt_f64_f32(vget_low_f32(u)),vld1q_f64(p+h));
                b=vfmaq_f64(b,vcvt_high_f64_f32(u),vld1q_f64(p+h+2));
                c=vfmaq_f64(c,vcvt_f64_f32(vget_low_f32(v)),vld1q_f64(p+h+4));
                d=vfmaq_f64(d,vcvt_high_f64_f32(v),vld1q_f64(p+h+6));
            }
            double sum=p[k]+vaddvq_f64(vaddq_f64(vaddq_f64(a,b),vaddq_f64(c,d)));
            for(;h<k;h++)sum+=row[h]*p[h];
            y[i]=float(sum);
        }
    }
};
extern "C" void dot(int m,int k,float* x,double* p,float* y){
    DotJob job{m,k,x,p,y};
    dispatch_apply_f(4,DISPATCH_APPLY_AUTO,&job,DotJob::run);
}

#else
// FP32 activations and FP64 coefficients. SIMD width is target dependent.
extern "C" void dot(int m,int k,float* x,double* p,float* y){
    #pragma omp parallel for schedule(static) if(m>=8)
    for(int i=0;i<m;i++){
        const float* row=x+std::size_t(i)*k;
        double sum=0.;
        #pragma omp simd reduction(+:sum)
        for(int h=0;h<k;h++)sum+=row[h]*p[h];
        y[i]=float(sum+p[k]);
    }
}
#endif
