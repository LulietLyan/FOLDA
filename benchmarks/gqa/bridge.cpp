#define ACCELERATE_NEW_LAPACK
#include "folda/intervals.h"
using namespace folda::intervals;
extern "C" void run(int sme,int s,int d,int workers,int ne,int score_size,int tmp_size,
                    Range* ranges,Tile* tiles,Event* ops,float* q,float* k,float* v,float* y,
                    float* work,int64_t* trace){
    if(svcntsw()!=16 || s%64 || d%64 || workers<1 || workers>4)std::abort();
    auto f=sme?(trace?execute<true,true>:execute<true,false>):
               (trace?execute<false,true>:execute<false,false>);
    f(s,d,workers,ranges,tiles,ops,ne,score_size,tmp_size,q,k,v,y,work,trace);
}

#include "folda/placement.h"
extern "C" void placed(int s,int d,int workers,int ne,int capacity,int tmp_size,int producer,int early,int storage,
                       Range* ranges,Tile* tiles,folda::placement::Step* events,folda::placement::Slots* slots,
                       float* q,float* k,float* v,float* y,float* work,int64_t* trace){
    if(svcntsw()!=16 || s%64 || d%64 || workers<1 || workers>4)std::abort();
    auto f=trace?folda::placement::execute<true>:folda::placement::execute<false>;
    f(s,d,workers,ne,capacity,tmp_size,producer,early,storage,ranges,tiles,events,slots,q,k,v,y,work,trace);
}
