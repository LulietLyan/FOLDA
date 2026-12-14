#pragma once
#include "attention.h"

namespace folda {
// Static [N,K] or dynamic [M,K] -> [rows/32,K,32]. Requires full tiles.
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static inline void pack32(int rows,int k,const float* src,float* dst){
    auto pg=svptrue_b32();
    for(int i=0;i<rows;i+=32)for(int h=0;h<k;h+=32){
        #pragma clang loop unroll_count(4)
        for(int r=0;r<16;r++){
            auto p=src+(i+r)*k+h;
            svld1_hor_za32(0,r,pg,p);
            svld1_hor_za32(1,r,pg,p+16*k);
            svld1_hor_za32(2,r,pg,p+16);
            svld1_hor_za32(3,r,pg,p+16*k+16);
        }
        #pragma clang loop unroll_count(4)
        for(int r=0;r<16;r++){
            auto p=dst+i*k+(h+r)*32;
            svst1_ver_za32(0,r,pg,p);
            svst1_ver_za32(1,r,pg,p+16);
            svst1_ver_za32(2,r,pg,p+512);
            svst1_ver_za32(3,r,pg,p+528);
        }
    }
}

// MM controls the panel of X reused across all column groups.
// KC>0 saves ZA to C between ordered K segments. No independent partial sums.
template<int MM,int KC,bool Square>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void tiled(int m,int k,int n,const float* x,const float* w,float* y,float* a){
    constexpr int H=Square?32:16, W=Square?32:64;
    auto pg=svptrue_b32();
    auto pn=svptrue_c32();
    if constexpr(!Square)transpose<false>(m,k,x,a,nullptr,nullptr);
    for(int ib=0;ib<m;ib+=MM)
    for(int h0=0;h0<k;h0+=KC?KC:k)
    for(int j=0;j<n;j+=W)
    for(int i=ib;i<std::min(m,ib+MM);i+=H){
        auto out=y+i*n+j;
        int off=Square?16*n:32;
        svzero_za();
        if constexpr(KC)if(h0){
            #pragma clang loop unroll_count(4)
            for(int r=0;r<16;r++){
                auto row=out+r*n;
                svld1_hor_za32(0,r,pg,row);
                svld1_hor_za32(1,r,pg,row+16);
                svld1_hor_za32(2,r,pg,row+off);
                svld1_hor_za32(3,r,pg,row+off+16);
            }
        }
        auto pa=a+i*k;
        auto pb=w+j*k;
        int end=KC?std::min(k,h0+KC):k;
        if constexpr(Square){
            #pragma clang loop unroll_count(4)
            for(int h=h0;h<end;h+=2){
                auto u=svld1_f32_x4(pn,pa+h*32);
                auto v=svld1_f32_x4(pn,pb+h*32);
                #define CROSS(T) \
                  svmopa_za32_f32_m(0,pg,pg,svget4_f32(u,T),svget4_f32(v,T)); \
                  svmopa_za32_f32_m(1,pg,pg,svget4_f32(u,T),svget4_f32(v,T+1)); \
                  svmopa_za32_f32_m(2,pg,pg,svget4_f32(u,T+1),svget4_f32(v,T)); \
                  svmopa_za32_f32_m(3,pg,pg,svget4_f32(u,T+1),svget4_f32(v,T+1));
                CROSS(0) CROSS(2)
                #undef CROSS
            }
        }else{
            #pragma clang loop unroll_count(2)
            for(int h=h0;h<end;h+=4){
                auto u=svld1_f32_x4(pn,pa+h*16);
                #define STEP(T) { \
                    auto z=svget4_f32(u,T); \
                    auto v=svld1_f32_x4(pn,pb+(h+T)*64); \
                    svmopa_za32_f32_m(0,pg,pg,z,svget4_f32(v,0)); \
                    svmopa_za32_f32_m(1,pg,pg,z,svget4_f32(v,1)); \
                    svmopa_za32_f32_m(2,pg,pg,z,svget4_f32(v,2)); \
                    svmopa_za32_f32_m(3,pg,pg,z,svget4_f32(v,3)); }
                STEP(0) STEP(1) STEP(2) STEP(3)
                #undef STEP
            }
        }
        #pragma clang loop unroll_count(4)
        for(int r=0;r<16;r++){
            auto row=out+r*n;
            svst1_hor_za32(0,r,pg,row);
            svst1_hor_za32(1,r,pg,row+16);
            svst1_hor_za32(2,r,pg,row+off);
            svst1_hor_za32(3,r,pg,row+off+16);
        }
    }
}
template<int MM,int KC,bool Square>
void blocked(int m,int k,int n,const float* x,const float* w,float* y,float* a){
    static_assert(MM>0 && MM%32==0 && KC>=0 && KC%4==0);
    if(svcntsw()!=16 || m<=0 || k<=0 || n<=0 || m%32 || k%64 || n%64 ||
       1LL*m*k>=1LL<<31 || 1LL*n*k>=1LL<<31 || 1LL*m*n>=1LL<<31)std::abort();
    if constexpr(Square)pack32(m,k,x,a);
    tiled<MM,KC,Square>(m,k,n,x,w,y,a);
}
}
