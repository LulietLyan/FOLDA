#pragma once
#include "intervals.h"

namespace folda::placement {
using namespace intervals;
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static inline void convert(int m,int n,const float* src,float* dst){
    transpose<false>(m,n,src,dst,nullptr,nullptr);
}
struct Step { int op,i,first,rows; };
struct Slots { int src,dst; };

struct Worker {
    Job job;
    int worker;
    float* packed;
    static void run(void* p){
        auto& w=*static_cast<Worker*>(p);
        auto& j=w.job;
        Job::Part part{&j,w.worker};
        if(!w.packed){Job::run(&part);return;}
        // Assign each complete group of 16 rows to one worker. The group
        // is transposed immediately after its last row has been normalized.
        for(int r=w.worker*16;r<j.count;r+=j.workers*16){
            int m=std::min(16,j.count-r);
            auto a=j.scores+r*j.width;
            Job local{m,1,j.width,j.left,j.scale,j.ranges+r,a,
                      j.tmp+w.worker*j.width,j.denom+r};
            Job::Part one{&local,0};
            Job::run(&one);
            if(m<16)std::fill(a+m*j.width,a+16*j.width,0.f);
            vDSP_mtrans(a,1,w.packed+r*j.width,1,j.width,16);
        }
    }
};

// The output slice for the current query is still dead when Q is packed.
// It has capacity for the last padded row group in the benchmark driver.
// With Offsets, each event has a raw and a scratch offset in one arena.
// This mode only supports in-place maps and consumer conversion.
template<bool Trace, bool Offsets=false>
void execute(int s,int d,int workers,int ne,int capacity,int tmp_size,int producer,int early,int storage,
             const Range* ranges,const Tile* tiles,const Step* events,const Slots* slots,
             float* q,float* k,float* v,float* y,float* work,int64_t* times){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto keys=work;
    auto values=keys+s*d;
    auto scores=values+s*d;
    auto tmp=scores+(Offsets?capacity:(producer?3:2)*capacity);
    auto scratch=tmp+tmp_size;
    auto scales=scratch+workers*s;
    keys64(s,d,k,keys);
    panel64(s,d,v,values);
    auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
    bool queued=early!=0;
    bool overlap=early==1;
    dispatch_group_t groups[2]={dispatch_group_create(),overlap?dispatch_group_create():nullptr};
    dispatch_queue_t lanes[4];
    if(queued)for(int w=0;w<workers;w++)
        lanes[w]=dispatch_queue_create_with_target("folda.map",DISPATCH_QUEUE_SERIAL,queue);
    Worker jobs[2][4];
    float scale=1.f/std::sqrt(float(d));
    if constexpr(Trace)times[4]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    for(int z=0;z<ne;z++){
        auto [op,i,first,rows]=events[z];
        auto [a,m,l,h]=tiles[i];
        int n=h-l;
        int bank=overlap?i%2:0;
        auto raw=scores+(Offsets?slots[z].src:slots[i].src*capacity);
        auto mapped=scores+(Offsets?slots[z].dst:slots[i].dst*capacity);
        auto dst=y+(a+first)*d;
        if constexpr(Trace)start=Clock::now();
        switch(op){
        case 0:
            product<true>(m,d,n,d,q+a*d,keys+l*d,raw,dst);
            break;
        case 1:
            // Job adds w*n internally. Correct the base to give each lane
            // a stable [w*s,(w+1)*s) interval even as adjacent widths change.
            for(int w=0;w<workers;w++){
                jobs[bank][w]=Worker{{m,workers,n,l,scale,ranges+a,raw,
                                     scratch+w*(s-n),scales+a},w,producer?mapped:nullptr};
                dispatch_group_async_f(groups[bank],queued?lanes[w]:queue,jobs[bank]+w,Worker::run);
            }
            break;
        case 2:
            dispatch_group_wait(groups[bank],DISPATCH_TIME_FOREVER);
            break;
        case 3:
            if constexpr(Offsets)product<true>(rows,n,d,s,raw+first*n,values+l*64,dst,mapped);
            else if(producer)product<true,false,true>(rows,n,d,s,nullptr,values+l*64,dst,mapped);
            else if(storage==2){
                if(!first)convert(m,n,raw,tmp);
                product<true,false,true>(rows,n,d,s,nullptr,values+l*64,dst,tmp+first*n);
            }else product<true>(rows,n,d,s,raw+first*n,values+l*64,dst,
                                tmp+(storage==1?first*n:0));
            for(int r=a+first;r<a+first+rows;r++)
                vDSP_vsmul(y+r*d,1,scales+r,y+r*d,1,d);
            break;
        }
        if constexpr(Trace)times[op]+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
    dispatch_release(groups[0]);
    if(overlap)dispatch_release(groups[1]);
    if(queued){
        for(int w=0;w<workers;w++)dispatch_release(lanes[w]);
    }
}
}
