// Reuse the native attention ABI on a persistent team, without Python in a lane.
#include "../pipeline/portable.cpp"
#include <memory>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
// Measured ggml strides. Mask, Q/K gather, V transpose and output scatter
// can be enabled cumulatively without changing the team's lifetime.
struct View {
    int flags,keys,pitch;
    const float *mask,*q,*k,*v;
    float *y;
};
struct Call {
    int n,groups,queries,dim,events;
    bool pipeline;
    const Event *steps;
    const Tile *tiles;
    const Range *ranges;
    const float *q,*k,*v;
    float *y;
    const View *view=nullptr;
};

struct Team {
    std::mutex lock;
    std::condition_variable next,done;
    int pending=0,epoch=0,workers,capacity,rows;
    std::vector<std::thread> threads;
    Call job{};
    std::vector<float> scratch;
#if defined(__linux__)
    std::vector<int> cpus;
    void pin(int id) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpus.at(id),&mask);
        if(sched_setaffinity(0,sizeof(mask),&mask)) std::abort();
    }
#else
    void pin(int) {}
#endif
    Team(int w,int space,int m):workers(w),capacity(space),rows(m),scratch(size_t(w)*space) {
#if defined(__linux__)
        cpu_set_t mask;
        if(sched_getaffinity(0,sizeof(mask),&mask)) std::abort();
        for(int i=0;i<CPU_SETSIZE;++i) if(CPU_ISSET(i,&mask)) cpus.push_back(i);
        if(int(cpus.size())<workers) std::abort();
#endif
        for(int i=0;i<workers;i++) threads.emplace_back([this,i]{ lane(i); });
    }
    void lane(int id) {
        std::unique_ptr<RowQueue> queue;
        if(id<workers/2) {
            pin(workers/2+id); // The new worker inherits the helper CPU.
            queue.reset(new RowQueue(8));
        }
        pin(id);
        std::vector<float> scale(rows);
        std::vector<float> q,k,v,y;
        std::vector<Range> limits;
        PrefixPanels panels;
        int seen=0;
        std::unique_lock guard(lock);
        for(;;) {
            next.wait(guard,[&]{return epoch!=seen;});
            if(epoch<0) return;
            seen=epoch;
            Call c=job;
            int width=c.pipeline ? workers/2 : workers;
            if(id>=width) continue;
            guard.unlock();
            int m=c.n*c.queries;
            auto view=c.view;
            const int flags=view ? view->flags : 0;
            const bool reuse=flags&16;
            if (flags&1) {
                for (int i=id;i<c.n;i+=width) for (int j=0;j<view->keys;++j)
                    if (view->mask[i*view->keys+j]!=(j<=i ? 0.f : -INFINITY)) std::abort();
                limits.resize(m);
                for(int i=0;i<m;++i) limits[i]={0,i/c.queries+1};
            }
            if (flags&2) q.resize(m*c.dim);
            if ((flags&2) && !reuse) k.resize(c.n*c.dim);
            if ((flags&4) && !reuse) v.resize(c.n*c.dim);
            if (flags&8) y.resize(m*c.dim);
            for(int g=id;g<c.groups;g+=width) {
                const int n=c.n,d=c.dim,h=c.queries;
                if (reuse) panels.pack(n,d,view->k+g*d,c.groups*d,view->v+g*d*view->pitch,view->pitch);
                if (flags&2) for(int i=0;i<n;++i) {
                    if (!reuse) std::memcpy(k.data()+i*d,view->k+(i*c.groups+g)*d,d*sizeof(float));
                    for(int j=0;j<h;++j)
                        std::memcpy(q.data()+(i*h+j)*d,view->q+((i*c.groups+g)*h+j)*d,d*sizeof(float));
                }
                if ((flags&4) && !reuse) for(int j=0;j<d;++j) for(int i=0;i<n;++i)
                    v[i*d+j]=view->v[(g*d+j)*view->pitch+i];
                run_attention(c.pipeline?queue.get():nullptr,1,0,d,c.events,c.steps,c.tiles,
                              flags&1?limits.data():c.ranges,flags&2?q.data():c.q+g*m*d,
                              flags&2?k.data():c.k+g*n*d,flags&4?v.data():c.v+g*n*d,
                              flags&8?y.data():c.y+g*m*d,
                              scratch.data()+size_t(id)*capacity*(c.pipeline?2:1),scale.data(),
                              reuse?&panels:nullptr);
                if (flags&8) for(int j=0;j<h;++j) for(int i=0;i<n;++i)
                    std::memcpy(view->y+((g*h+j)*n+i)*d,y.data()+(i*h+j)*d,d*sizeof(float));
            }
            guard.lock();
            if(--pending==0) done.notify_one();
        }
    }
    void run(Call c) {
        std::unique_lock guard(lock);
        job=c;
        pending=c.pipeline ? workers/2 : workers;
        ++epoch;
        next.notify_all();
        done.wait(guard,[&]{return pending==0;});
    }
    ~Team() {
        { std::lock_guard guard(lock); epoch=-1; }
        next.notify_all();
        for(auto &t:threads) t.join();
    }
};
}

extern "C" Team *range_team(int workers,int workspace,int rows) {
    return new Team(workers,workspace,rows);
}
extern "C" void range_release(Team *t) {delete t;}
extern "C" void range_run(Team *t,int n,int groups,int queries,int dim,int events,int pipeline,
                          Event *steps,Tile *tiles,Range *ranges,float *q,float *k,float *v,float *y) {
    t->run({n,groups,queries,dim,events,bool(pipeline),steps,tiles,ranges,q,k,v,y});
}
extern "C" void range_view(Team *t,int n,int groups,int queries,int dim,int events,int pipeline,
                           Event *steps,Tile *tiles,Range *ranges,float *q,float *k,float *v,float *y,
                           const View *layout) {
    t->run({n,groups,queries,dim,events,bool(pipeline),steps,tiles,ranges,q,k,v,y,layout});
}
