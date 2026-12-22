#pragma once
#include <arm_sme.h>
#include <arm_neon.h>
#include <cmath>
#include <algorithm>
#include "self_hosted.h"

namespace folda {
// Flat row-major FP32 storage. On the SME path k and n are multiples of
// 64. All dynamic scratch is supplied by the caller. The last m block
// is zero extended during the transpose and only valid rows are stored.
struct Args {
    int m,k,n;
    float *x,*w,*extra,*panel,*y,*work;
};
using Kernel=void(*)(Args);
struct Variant {const char* op; const char* name; Kernel run;};
using Matmul=void(*)(int,int,int,float*,float*,float*);

inline void panel64(int k,int n,const float* b,float* p){
    for(int j=0;j<n;j+=64)
        for(int h=0;h<k;h++)std::copy_n(b+h*n+j,64,p+j*k+h*64);
}

inline void inverse_rms(int m,int k,const float* x,float* scale){
    for(int i=0;i<m;i++){
        float sum=self_sum_squares(x+i*k,k);
        scale[i]=1.f/std::sqrt(sum/k+1e-6f);
    }
}
inline void normalize(Args a,float* dst,float* scale){
    inverse_rms(a.m,a.k,a.x,scale);
    for(int i=0;i<a.m;i++){
        for(int j=0;j<a.k;j+=4){
            int z=i*a.k+j;
            auto v=vmulq_n_f32(vld1q_f32(a.x+z),scale[i]);
            vst1q_f32(dst+z,vmulq_f32(v,vld1q_f32(a.extra+j)));
        }
    }
}

template<bool Normalize>
static inline __attribute__((always_inline))
void transpose(int m,int k,const float* x,float* p,const float* gain,
               const float* scale) __arm_streaming __arm_inout("za"){
    auto pg=svptrue_b32();
    for(int i=0;i<m;i+=16){
        int rows=std::min(m-i,16);
        for(int h=0;h<k;h+=16){
            if(rows!=16)svzero_za();
            if constexpr(Normalize){
                auto gamma=svld1_f32(pg,gain+h);
                #pragma clang loop unroll_count(4)
                for(int r=0;r<rows;r++){
                    auto v=svld1_f32(pg,x+(i+r)*k+h);
                    auto norm=svmul_n_f32_x(pg,v,scale[i+r]);
                    svwrite_hor_za32_f32_m(3,r,pg,svmul_f32_x(pg,norm,gamma));
                }
            }else{
                #pragma clang loop unroll_count(4)
                for(int r=0;r<rows;r++)svld1_hor_za32(3,r,pg,x+(i+r)*k+h);
            }
            #pragma clang loop unroll(full)
            for(int r=0;r<16;r+=4)
                svst1_f32_x4(svptrue_c32(),p+i*k+(h+r)*16,svread_ver_za32_f32_vg4(3,r));
        }
    }
}

// Packed W has logical [columns/64][panel_k][64] order. panel_k can
// exceed the current K for attention prefixes. No inactive K is read.
template<bool Packed,bool Normalize=false,bool Ready=false>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void product(int m,int k,int n,int panel_k,const float* x,const float* w,
                    float* y,float* p,const float* gain=nullptr,const float* scale=nullptr){
    auto pg=svptrue_b32();
    auto pn=svptrue_c32();
    static_assert(!Ready || !Normalize);
    if constexpr(!Ready)transpose<Normalize>(m,k,x,p,gain,scale);
    for(int j=0;j<n;j+=64){
        const float* base=w+(Packed?j*panel_k:j);
        for(int i=0;i<m;i+=16){
            svzero_za();
            #pragma clang loop unroll_count(2)
            for(int h=0;h<k;h+=4){
                auto xv=svld1_f32_x4(pn,p+i*k+h*16);
                #define FOLDA_STEP(T) { \
                    auto a=svget4_f32(xv,T); \
                    auto v=svld1_f32_x4(pn,base+(h+T)*(Packed?64:n)); \
                    svmopa_za32_f32_m(0,pg,pg,a,svget4_f32(v,0)); \
                    svmopa_za32_f32_m(1,pg,pg,a,svget4_f32(v,1)); \
                    svmopa_za32_f32_m(2,pg,pg,a,svget4_f32(v,2)); \
                    svmopa_za32_f32_m(3,pg,pg,a,svget4_f32(v,3)); }
                FOLDA_STEP(0) FOLDA_STEP(1) FOLDA_STEP(2) FOLDA_STEP(3)
                #undef FOLDA_STEP
            }
            for(int r=0;r<16 && i+r<m;r++){
                float* dst=y+(i+r)*n+j;
                svst1_hor_za32(0,r,pg,dst);
                svst1_hor_za32(1,r,pg,dst+16);
                svst1_hor_za32(2,r,pg,dst+32);
                svst1_hor_za32(3,r,pg,dst+48);
            }
        }
    }
}

enum class Plan { library, self, raw, once, packed };
template<Plan P,bool Rms,bool Fuse,Matmul MM=nullptr>
void linear(Args a){
    const int m=a.m,k=a.k,n=a.n;
    float* p=a.work;
    float* x=a.x;
    float* temp=p+((m+15)/16*16)*k;
    float* scale=temp+m*k;
    if constexpr(Rms){
        if constexpr(Fuse)inverse_rms(m,k,x,scale);
        else {normalize(a,temp,scale);x=temp;}
    }
    if constexpr(P==Plan::library)MM(m,k,n,x,a.w,a.y);
    // The self-hosted plan treats a.w as immutable for the lifetime of the
    // generated operator. Mutable weights must use a non-cached plan.
    else if constexpr(P==Plan::self)self_mm(m,k,n,x,a.w,a.y);
    else{
        constexpr bool packed=P!=Plan::raw;
        if constexpr(P==Plan::once)panel64(k,n,a.w,a.panel);
        product<packed,Fuse>(m,k,n,k,x,packed?a.panel:a.w,a.y,p,a.extra,scale);
    }
}
}
