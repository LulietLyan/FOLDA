#pragma once
#include <arm_sme.h>
#include <algorithm>

// Groups of D rows, each row contains W floats from one or both branches.
template<int D,int R,int W,bool Pair>
static void prepare_panel(const float* g,const float* u,float* z){
    static_assert(W==32 || W==64);
    constexpr int width=Pair?W/2:W;
    // Limit the number of concurrent strided destination streams.
    for(int j=0;j<R;j+=width){
        for(int k=0;k<D;k++){
            float* dst=z+(j/width*D+k)*W;
            std::copy_n(g+k*R+j,width,dst);
            std::copy_n(u+k*R+j,width,dst+(Pair?width:D*R));
        }
    }
}

// Transpose X once for both projections. Requires 16 FP32 lanes per SVL.
template<int D>
static inline __attribute__((always_inline))
void pack_input(int m,const float* x,float* p) __arm_streaming __arm_inout("za"){
    auto pg=svptrue_b32();
    for(int i=0;i<m;i+=16){
        int rows=std::min(m-i,16);
        for(int h=0;h<D;h+=16){
            if(rows!=16)svzero_za();
            #pragma clang loop unroll_count(4)
            for(int r=0;r<rows;r++)svld1_hor_za32(3,r,pg,x+(i+r)*D+h);
            #pragma clang loop unroll(full)
            for(int r=0;r<16;r+=4)
                svst1_f32_x4(svptrue_c32(),p+i*D+(h+r)*16,svread_ver_za32_f32_vg4(3,r));
        }
    }
}

template<int D,int R>
static void prepare_down(const float* b,float* panel){
    for(int j=0;j<D;j+=64)
        for(int k=0;k<R;k++)
            std::copy_n(b+k*D+j,64,panel+j*R+k*64);
}

// The two paths consume identical [row group][channel][lane] panels.
// After gate_rows the U buffer is dead and may hold the repacked H.
template<int D,int R,bool Direct>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void down64(int m,float* work,const float* panel,float* y){
    auto pg=svptrue_b32();
    auto pn=svptrue_c32();
    float* px=Direct?work:work+m*R;
    if constexpr(!Direct)pack_input<R>(m,work,px);
    for(int j=0;j<D;j+=64){
        for(int i=0;i<m;i+=16){
            svzero_za();
            #pragma clang loop unroll_count(2)
            for(int h=0;h<R;h+=4){
                auto xv=svld1_f32_x4(pn,px+i*R+h*16);
                #define STEP(K) { \
                    auto a=svget4_f32(xv,K); \
                    auto v=svld1_f32_x4(pn,panel+j*R+(h+K)*64); \
                    svmopa_za32_f32_m(0,pg,pg,a,svget4_f32(v,0)); \
                    svmopa_za32_f32_m(1,pg,pg,a,svget4_f32(v,1)); \
                    svmopa_za32_f32_m(2,pg,pg,a,svget4_f32(v,2)); \
                    svmopa_za32_f32_m(3,pg,pg,a,svget4_f32(v,3)); }
                STEP(0) STEP(1) STEP(2) STEP(3)
                #undef STEP
            }
            for(int r=0;r<16 && i+r<m;r++){
                svst1_hor_za32(0,r,pg,y+(i+r)*D+j);
                svst1_hor_za32(1,r,pg,y+(i+r)*D+j+16);
                svst1_hor_za32(2,r,pg,y+(i+r)*D+j+32);
                svst1_hor_za32(3,r,pg,y+(i+r)*D+j+48);
            }
        }
    }
}
