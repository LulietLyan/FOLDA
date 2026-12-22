#pragma once
#include "runtime.h"
#include <dispatch/dispatch.h>

namespace folda {
inline void gemv(int k,int n,const float* x,const float* w,float* y){
#ifdef FOLDA_EXTERNAL_REFERENCE
    cblas_sgemv(CblasRowMajor,CblasTrans,k,n,1.f,w,n,x,1,0.f,y,1);
#else
    folda::self_gemv_t(k,n,x,w,y);
#endif
}

// Read four contiguous slices of raw weights and accumulate in increasing K.
template<int K,int N>
static inline void stream(const float* __restrict x,const float* __restrict w,
                          float* __restrict z,int first,int end){
    std::fill(z+first,z+end,0.f);
    for(int k=0;k<K;k+=4){
        auto v=vld1q_f32(x+k);
        const float* a=w+k*N;
        #pragma clang loop unroll_count(4)
        for(int j=first;j<end;j+=4){
            auto c=vld1q_f32(z+j);
            c=vfmaq_laneq_f32(c,vld1q_f32(a+j),v,0);
            c=vfmaq_laneq_f32(c,vld1q_f32(a+j+N),v,1);
            c=vfmaq_laneq_f32(c,vld1q_f32(a+j+2*N),v,2);
            c=vfmaq_laneq_f32(c,vld1q_f32(a+j+3*N),v,3);
            vst1q_f32(z+j,c);
        }
    }
}

// Exactly the same [64-column group][k][lane] representation as SME.
template<int K,int N,bool Packed>
static inline void tile(const float* x,const float* w,float* z,int first,int end){
    for(int j=first;j<end;j+=64){
        float32x4_t c[16]={};
        const float* base=w+(Packed?j*K:j);
        for(int k=0;k<K;k++){
            const float* row=base+k*(Packed?64:N);
            #pragma clang loop unroll(full)
            for(int t=0;t<16;t++)c[t]=vfmaq_n_f32(c[t],vld1q_f32(row+4*t),x[k]);
        }
        #pragma clang loop unroll(full)
        for(int t=0;t<16;t++)vst1q_f32(z+j+4*t,c[t]);
    }
}

template<int K,int N,int T,bool Tile,bool Packed,bool Gate>
struct Job {
    const float* x;
    const float* g;
    const float* u;
    float* z;
    static void run(void* ctx,size_t index){
        const auto& s=*static_cast<Job*>(ctx);
        constexpr int block=Tile?64:4;
        const int start=(N/block*index/T)*block;
        const int limit=(N/block*(index+1)/T)*block;
        auto piece=[&](const float* w,float* dst){
            if constexpr(Tile)tile<K,N,Packed>(s.x,w,dst,start,limit);
            else stream<K,N>(s.x,w,dst,start,limit);
        };
        piece(s.g,s.z);
        if constexpr(Gate){
            piece(s.u,s.z+N);
            // Each job owns a disjoint G, U and 2*width scratch slice.
            gate_rows(1,limit-start,s.z+start,s.z+N+start,N,s.z+2*N+2*start);
        }
    }
    void execute(){
        if constexpr(T==1)run(this,0);
        else dispatch_apply_f(T,DISPATCH_APPLY_AUTO,this,run);
    }
};
template<int K,int N,int T,bool Tile,bool Packed>
inline void project(const float* x,const float* w,float* y){
    Job<K,N,T,Tile,Packed,false>{x,w,nullptr,y}.execute();
}
template<int K,int N,int T,bool Tile,bool Packed>
inline void gated(const float* x,const float* g,const float* u,float* z){
    Job<K,N,T,Tile,Packed,true>{x,g,u,z}.execute();
}
}
