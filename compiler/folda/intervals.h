#pragma once
#include "attention.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace folda::intervals {
struct Tile { int start,rows,lo,hi; };
struct Event { int op,index,slot; };
struct Range { int lo,hi; };
struct Job {
    int count, workers, width, left;
    float scale;
    const Range* ranges;
    float *scores,*tmp,*denom;
    struct Part { Job* job; int worker; };
    static void run(void* ctx){
        auto& p=*static_cast<Part*>(ctx);
        auto& j=*p.job;
        auto tmp=j.tmp+p.worker*j.width;
        // Cyclic rows give comparable work under steadily growing prefixes.
        for(int r=p.worker;r<j.count;r+=j.workers){
            auto row=j.scores+r*j.width;
            auto span=j.ranges[r];
            auto src=row+(span.lo-j.left);
            int len=span.hi-span.lo;
            float maximum,total;
            vDSP_maxv(src,1,&maximum,len);
            float shift=-maximum;
            vDSP_vsadd(src,1,&shift,tmp,1,len);
            vDSP_vsmul(tmp,1,&j.scale,tmp,1,len);
            vvexpf(src,tmp,&len);
            vDSP_sve(src,1,&total,len);
            j.denom[r]=1.f/total;
            std::fill(row,src,0.f);
            std::fill(src+len,row+j.width,0.f);
        }
    }
};

// Trusted generated plans. The graph compiler supplies aligned bounds,
// exclusive score slots and a join before every probability read.
template<bool SME,bool Trace>
void execute(int s,int d,int workers,const Range* ranges,const Tile* tiles,
             const Event* ops,int ne,int score_size,int tmp_size,
             float* q,float* k,float* v,float* y,float* work,int64_t* times){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto keys=work;
    auto values=keys+s*d;
    auto scores=work+(SME?2*s*d:0);
    auto pack=scores+score_size;
    auto scratch=pack+(SME?tmp_size:0);
    auto scales=scratch+workers*s;
    if constexpr(SME){
        keys64(s,d,k,keys);
        panel64(s,d,v,values);
    }
    auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
    auto done=dispatch_group_create();
    Job job;
    Job::Part parts[4];
    float scale=1.f/std::sqrt(float(d));
    if constexpr(Trace)times[4]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    for(int z=0;z<ne;z++){
        auto [op,i,slot]=ops[z];
        auto [a,m,l,h]=tiles[i];
        int n=h-l;
        // Adjacent rectangles grow from opposite ends. Their joint size,
        // rather than twice the largest tile, determines the live allocation.
        auto p=scores+(slot?score_size-((m+15)/16*16)*n:0);
        if constexpr(Trace)start=Clock::now();
        switch(op){
        case 0:
            if constexpr(SME)product<true>(m,d,n,d,q+a*d,keys+l*d,p,pack);
            else cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,d,1,q+a*d,d,k+l*d,d,0,p,n);
            break;
        case 1:
            job=Job{m,workers,n,l,scale,ranges+a,p,scratch,scales+a};
            for(int w=0;w<workers;w++){
                parts[w]={&job,w};
                dispatch_group_async_f(done,queue,parts+w,Job::run);
            }
            break;
        case 2:
            dispatch_group_wait(done,DISPATCH_TIME_FOREVER);
            break;
        case 3:
            if constexpr(SME)product<true>(m,n,d,s,p,values+l*64,y+a*d,pack);
            else cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,d,n,1,p,n,v+l*d,d,0,y+a*d,d);
            for(int r=a;r<a+m;r++)vDSP_vsmul(y+r*d,1,scales+r,y+r*d,1,d);
            break;
        }
        if constexpr(Trace)times[op]+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
    dispatch_release(done);
}
}
