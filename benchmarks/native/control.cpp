#include <dlfcn.h>
#include <thread>
#include <atomic>
#include <algorithm>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

extern "C" const char *binding() {
    Dl_info info = {};
    return dladdr(reinterpret_cast<void *>(cblas_sgemm),&info) ? info.dli_fname : nullptr;
}
extern "C" int threads(int n) {
#ifdef __APPLE__
    auto mode=n==1 ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED;
    BLASSetThreading(mode);
    return BLASGetThreading()==mode;
#else
    openblas_set_num_threads(n);
    return openblas_get_num_threads()==n;
#endif
}
extern "C" int control(int m,int n,int k,const float *a,const float *b,float *c) {
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.f,a,k,b,n,0.f,c,n);
    return 0;
}

extern "C" int stripes(int m,int n,int k,const float *a,const float *b,float *c,int axis) {
    std::atomic<int> status(0);
#ifdef __linux__
    int cores[4],count=0;
    cpu_set_t mask;
    if (sched_getaffinity(0,sizeof(mask),&mask)) return -1;
    for (int i=0;i<CPU_SETSIZE && count<4;++i)
        if (CPU_ISSET(i,&mask)) cores[count++]=i;
    if (count!=4 || openblas_get_num_threads()!=1) return -1;
#endif
    auto work=[&](int index) {
#ifdef __linux__
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cores[index],&one);
        if (sched_setaffinity(0,sizeof(one),&one)) { status=-1; return; }
#else
        if (!threads(1)) { status=-1; return; }
#endif
        int row=axis ? 0 : index*m/4, col=axis ? index*n/4 : 0;
        int rows=axis ? m : (index+1)*m/4-row;
        int cols=axis ? (index+1)*n/4-col : n;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,cols,k,1.f,
                    a+row*k,k,b+col,n,0.f,c+row*n+col,n);
    };
    std::thread pool[3];
    for (int i=1;i<4;++i) pool[i-1]=std::thread(work,i);
    work(0);
    for (auto &t:pool) t.join();
#ifdef __linux__
    if (sched_setaffinity(0,sizeof(mask),&mask)) return -1;
#endif
    return status.load();
}
