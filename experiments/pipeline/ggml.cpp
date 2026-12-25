// Opt-in CPU experiment for Qwen3, single-sequence causal prefills only.
#include "ggml.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#if defined(__APPLE__) && !defined(FOLDA_NATIVE)
#define FOLDA_VDSP
#endif
#include "portable.cpp"

#ifdef FOLDA_COUNT_NODES
static std::atomic<int> executed{0};
extern "C" __attribute__((visibility("default"))) int folda_node_count() {
    return executed.load();
}
#endif

namespace {
struct Schedule {
    int length, extent, count;
    const Event *events;
    const Tile *tiles;
    bool async;
    bool reuse=false;
};
#include "schedules.inc"

struct Scratch {
#ifdef FOLDA_NATIVE
    PrefixPanels panels;
#endif
    std::vector<float> q,k,v,y,scale,work;
    std::vector<Range> limits;
    std::unique_ptr<RowQueue> worker;
};
void forward(ggml_tensor *dst, int ith, int nth, void *opaque) {
    auto &plan = *static_cast<const Schedule *>(opaque);
    const int lanes = std::min(nth, plan.async ? 2 : 4);
    if (ith>=lanes) return;
    const int n=plan.length;
    auto *q=dst->src[0], *k=dst->src[1], *v=dst->src[2], *mask=dst->src[3];
    auto ptr = [](const ggml_tensor *t, int i, int h) {
        return (const float *)((const char *)t->data + t->nb[1]*i+t->nb[2]*h);
    };
    // Reject a non-prefix request instead of silently substituting a causal mask.
    for(int i=ith;i<n;i+=lanes) {
        const float *row=ptr(mask,i,0);
        for(int j=0;j<k->ne[1];++j)
            GGML_ASSERT(row[j]==(j<=i ? 0.0f : -INFINITY));
    }
#ifdef FOLDA_COUNT_NODES
    if (!ith) ++executed;
#else
    static std::atomic<int> calls{0};
    if (!ith && calls.fetch_add(1)%36==0)
        std::fprintf(stderr,"FOLDA prefill n=%d lanes=%d asynchronous=%d\n",n,lanes,int(plan.async));
#endif
    thread_local Scratch s;
    if (plan.async && !s.worker) s.worker.reset(new RowQueue(8));
    s.q.resize(4*n*128); s.y.resize(4*n*128);
    if (!plan.reuse) { s.k.resize(n*128); s.v.resize(n*128); }
    s.limits.resize(4*n); s.work.resize(plan.extent/4); s.scale.resize(4*n);
#if defined(__APPLE__) && !defined(FOLDA_NATIVE)
    auto old=BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#elif !defined(FOLDA_NATIVE)
    // A private, statically linked BLAS instance for concurrent KV groups.
    // Do not change the process-wide state of the upstream BLAS backend.
    static const bool single=[] {
        openblas_set_num_threads(1);
        return openblas_get_num_threads()==1;
    }();
    GGML_ASSERT(single);
#endif
    for(int i=0;i<4*n;++i) s.limits[i]={0,i/4+1};
    for(int group=ith; group<8; group+=lanes) {
        PrefixPanels *panels=nullptr;
#ifdef FOLDA_NATIVE
        if (plan.reuse) {
            panels=&s.panels;
            panels->pack(n,128,ptr(k,0,group),k->nb[1]/4,ptr(v,0,group),v->nb[1]/4);
        }
#else
        GGML_ASSERT(!plan.reuse);
#endif
        for(int i=0; i<n; ++i) {
            if (!panels) std::memcpy(s.k.data()+i*128,ptr(k,i,group),512);
            for(int h=0;h<4;++h)
                std::memcpy(s.q.data()+(4*i+h)*128,ptr(q,i,4*group+h),512);
        }
        if (!panels) for(int d=0;d<128;++d) {
            auto src=ptr(v,d,group);
            for(int i=0;i<n;++i) s.v[i*128+d]=src[i];
        }
        run_attention(plan.async ? s.worker.get() : nullptr,1,0,128,plan.count,plan.events,plan.tiles,
                      s.limits.data(),s.q.data(),s.k.data(),s.v.data(),s.y.data(),s.work.data(),
                      s.scale.data(),panels);
        for(int h=0;h<4;++h) for(int i=0;i<n;++i)
            std::memcpy((char *)dst->data+(4*group+h)*dst->nb[2]+i*dst->nb[1],
                        s.y.data()+(4*i+h)*128,512);
    }
#if defined(__APPLE__) && !defined(FOLDA_NATIVE)
    BLASSetThreading(old);
#endif
}
}

ggml_tensor * folda_prefill(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k,
                            ggml_tensor *v, ggml_tensor *mask, float scale) {
    const char *mode=std::getenv("FOLDA_PIPELINE");
    if (!mode || !mask || q->ne[1]==1) return nullptr;
    int n=q->ne[1];
    Schedule *plan=select_schedule(mode,n);
    if (!plan) return nullptr;
    for(auto *t : {q,k,v,mask}) {
        GGML_ASSERT(t->ne[3]==1 && t->type==GGML_TYPE_F32 && t->nb[0]==4);
    }
    GGML_ASSERT(q->ne[0]==128 && q->ne[2]==32 && k->ne[0]==128 && k->ne[2]==8);
    GGML_ASSERT(k->ne[1]>=n && v->ne[0]==k->ne[1] && v->ne[1]==128 && v->ne[2]==8);
    GGML_ASSERT(mask->ne[0]==k->ne[1] && mask->ne[1]>=n && mask->ne[2]==1);
    GGML_ASSERT(scale==1.0f/std::sqrt(128.0f));
    ggml_tensor *args[]={q,k,v,mask};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,128,n,32,1,args,4,forward,plan->async?2:4,plan);
}
