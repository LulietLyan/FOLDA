#pragma once
#include "matrix.h"
#include <dispatch/dispatch.h>

namespace folda {
// Read consecutive key features. Write K^T directly in the layout of
// the 64-column SME consumer, without a standalone transposed matrix.
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static inline void keys64(int s,int d,const float* keys,float* panel){
    auto pg=svptrue_b32();
    for(int i=0;i<s;i+=64){
        for(int h=0;h<d;h+=16){
            #pragma clang loop unroll_count(4)
            for(int r=0;r<16;r++){
                auto row=keys+(i+r)*d+h;
                svld1_hor_za32(0,r,pg,row);
                svld1_hor_za32(1,r,pg,row+16*d);
                svld1_hor_za32(2,r,pg,row+32*d);
                svld1_hor_za32(3,r,pg,row+48*d);
            }
            #pragma clang loop unroll_count(4)
            for(int r=0;r<16;r++){
                auto dst=panel+i*d+(h+r)*64;
                svst1_ver_za32(0,r,pg,dst);
                svst1_ver_za32(1,r,pg,dst+16);
                svst1_ver_za32(2,r,pg,dst+32);
                svst1_ver_za32(3,r,pg,dst+48);
            }
        }
    }
}

// One stable reduction per query over exactly its visible prefix.
// For late division, P is unnormalized and the row scale travels to Y.
template<bool Late>
inline void prefix_softmax(int first,int rows,int width,float* scores,
                           float invsqrt,float* scales,float* tmp){
    for(int r=0;r<rows;r++){
        int len=first+r+1;
        float* src=scores+r*width;
        float mx,sum;
        vDSP_maxv(src,1,&mx,len);
        float shift=-mx;
        vDSP_vsadd(src,1,&shift,tmp,1,len);
        vDSP_vsmul(tmp,1,&invsqrt,tmp,1,len);
        vvexpf(src,tmp,&len);
        vDSP_sve(src,1,&sum,len);
        scales[r]=1.f/sum;
        if constexpr(!Late)vDSP_vsmul(src,1,scales+r,src,1,len);
        std::fill(src+len,src+width,0.f);
    }
}

// The visible lengths form an arithmetic progression. Pairing row r
// with rows-1-r gives every pair the same number of visible scores.
template<bool Late,bool Pair>
struct SoftmaxJob {
    int first,rows,width;
    float* scores;
    float invsqrt;
    float* scales;
    float* scratch;
    static void run(void* opaque,size_t task){
        auto& s=*static_cast<SoftmaxJob*>(opaque);
        auto part=[&](int begin,int count){
            prefix_softmax<Late>(s.first+begin,count,s.width,
                s.scores+begin*s.width,s.invsqrt,s.scales+begin,s.scratch+task*s.width);
        };
        const int len=s.rows/(Pair?8:4);
        int lo=int(task)*len;
        part(lo,len);
        if constexpr(Pair)part(s.rows-lo-len,len);
    }
};

// Q,K,V are supplied as [sequence][head dimension]. All conversion and
// score computation is inside the call for every backend.
template<int Block,bool Late,Matmul MM,bool NativeTranspose,int Partition=0>
void attention(Args a){
    const int s=a.m,d=a.k;
    const int step=Block?std::min(Block,s):s;
    const float invsqrt=1.f/std::sqrt(float(d));
    float* scores=a.work;
    float* tmp=scores+step*s;
    float* scales=tmp+step*std::max(d,s);
    float* keys=a.panel;
    float* values=keys+s*d;
    if constexpr(MM==nullptr){
        keys64(s,d,a.w,keys);
        panel64(s,d,a.extra,values);
    }else if constexpr(!NativeTranspose){
        vDSP_mtrans(a.w,1,keys,1,d,s);
    }
    for(int first=0;first<s;first+=step){
        int rows=std::min(s-first,step);
        int end=first+rows;
        float* query=a.x+first*d;
        float* y=a.y+first*d;
        if constexpr(MM==nullptr)product<true>(rows,d,end,d,query,keys,scores,tmp);
        else if constexpr(NativeTranspose)
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,end,d,
                        1,query,d,a.w,d,0,scores,end);
        else if(end==s)MM(rows,d,end,query,keys,scores);
        else{
            // Compact-B-only libraries cannot express the stride of K^T.
            for(int h=0;h<d;h++)std::copy_n(keys+h*s,end,values+h*end);
            MM(rows,d,end,query,values,scores);
        }
        if constexpr(Partition==0)
            prefix_softmax<Late>(first,rows,end,scores,invsqrt,scales,tmp);
        else{
            SoftmaxJob<Late,Partition==2> job{first,rows,end,scores,invsqrt,scales,tmp};
            dispatch_apply_f(4,DISPATCH_APPLY_AUTO,&job,decltype(job)::run);
        }
        if constexpr(MM==nullptr)product<true>(rows,end,d,s,scores,values,y,tmp);
        else MM(rows,end,d,scores,a.extra,y);
        if constexpr(Late){
            for(int r=0;r<rows;r++)vDSP_vsmul(y+r*d,1,scales+r,y+r*d,1,d);
        }
    }
}
}
