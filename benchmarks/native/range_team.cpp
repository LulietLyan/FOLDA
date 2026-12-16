// Reuse the native attention ABI on a persistent team, without Python in a lane.
#include "../pipeline/portable.cpp"
#include <memory>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
struct Call {
    int n,groups,queries,dim,events;
    bool pipeline;
    const Event *steps;
    const Tile *tiles;
    const Range *ranges;
    const float *q,*k,*v;
    float *y;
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
            for(int g=id;g<c.groups;g+=width) {
                attention(c.pipeline?queue.get():nullptr,1,0,c.dim,c.events,c.steps,c.tiles,
                          c.ranges,c.q+size_t(g)*m*c.dim,c.k+size_t(g)*c.n*c.dim,
                          c.v+size_t(g)*c.n*c.dim,c.y+size_t(g)*m*c.dim,scratch.data()+size_t(id)*capacity*(c.pipeline?2:1),scale.data());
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
