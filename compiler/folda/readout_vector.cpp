// One frozen readout group. Build the baseline and SVE variants separately.
// No IPA between them. The caller must check CPU/OS support before loading SVE.
#include <stdint.h>
#include <stddef.h>
#if defined(__linux__) && !defined(FOLDA_SVE) && __STDC_HOSTED__
#include <sys/auxv.h>
#include <asm/hwcap.h>
extern "C" int folda_has_sve() { return (getauxval(AT_HWCAP) & HWCAP_SVE)!=0; }
#else
extern "C" int folda_has_sve() { return 0; }
#endif
#if defined(__APPLE__) && !defined(FOLDA_SVE)
#include <sys/sysctl.h>
static bool reported(const char *key) {
    int value=0;
    size_t size=sizeof(value);
    return sysctlbyname(key,&value,&size,nullptr,0)==0 && value==1;
}
#endif

// Probe from the baseline DSO. Do not execute the optional plugin to
// discover whether the OS permits it.
extern "C" int folda_has_za64() {
#if defined(__APPLE__) && !defined(FOLDA_SVE)
    return reported("hw.optional.arm.FEAT_SME2") && reported("hw.optional.arm.FEAT_SME_F64F64");
#elif defined(HWCAP2_SME2) && defined(HWCAP2_SME_F64F64) && defined(HWCAP2_SME)
    const unsigned long mask=HWCAP2_SME | HWCAP2_SME2 | HWCAP2_SME_F64F64;
    return (getauxval(AT_HWCAP2) & mask)==mask;
#else
    return 0;
#endif
}
#ifdef FOLDA_SVE
extern "C" int folda_scalable() { return 1; }
#else
extern "C" int folda_scalable() { return 0; }
#endif
#ifdef FOLDA_SVE
#include <arm_sve.h>
using Vec=svfloat64_t;
static inline int lanes() { return svcntd(); }
static inline Vec zero() { return svdup_f64(0.0); }
static inline Vec input(const float *x) {
    auto p=svptrue_b64();
    auto v=svld1uw_u64(p,reinterpret_cast<const uint32_t *>(x));
    return svcvt_f64_f32_x(p,svreinterpret_f32_u64(v));
}
static inline Vec load(const double *w) { return svld1_f64(svptrue_b64(),w); }
static inline Vec add(Vec a,Vec x,Vec w) { return svmla_f64_x(svptrue_b64(),a,x,w); }
static inline double sum(Vec a) { return svaddv_f64(svptrue_b64(),a); }
#else
#include <arm_neon.h>
using Vec=float64x2_t;
static inline int lanes() { return 2; }
static inline Vec zero() { return vdupq_n_f64(0.0); }
static inline Vec input(const float *x) { return vcvt_f64_f32(vld1_f32(x)); }
static inline Vec load(const double *w) { return vld1q_f64(w); }
static inline Vec add(Vec a,Vec x,Vec w) { return vfmaq_f64(a,x,w); }
static inline double sum(Vec a) { return vaddvq_f64(a); }
#endif

template<int B,int R>
static inline void tile(const float *x,const double *p,float *y,int m,int k,int q) {
    // Named accumulators also work for sizeless SVE vectors.
    #define INIT(J) Vec a##J=zero(),b##J=zero();
    #define EACH(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
    EACH(INIT)
    const double *e=p+q;
    int h=0;
    for(;h<=k-lanes();h+=lanes()) {
        auto u=input(x+h);
        auto v=u;
        if constexpr(B==2) v=input(x+k+h);
        #define STEP(J) if constexpr(J<R) { \
            auto w=load(e+size_t(J)*k+h); \
            a##J=add(a##J,u,w); \
            if constexpr(B==2) b##J=add(b##J,v,w); \
        }
        EACH(STEP)
    }
    double z[B][R];
    #define REDUCE(J) if constexpr(J<R) { \
        z[0][J]=sum(a##J); \
        if constexpr(B==2) z[1][J]=sum(b##J); \
    }
    EACH(REDUCE)
    #undef REDUCE
    #undef STEP
    #undef EACH
    #undef INIT
    for(;h<k;++h) for(int i=0;i<B;++i) for(int j=0;j<R;++j)
        z[i][j]+=double(x[size_t(i)*k+h])*e[size_t(j)*k+h];
    const double *d=e+size_t(k)*R;
    for(int i=0;i<B;++i) for(int j=0;j<q;++j) {
        double value=0;
        if(R==q) value=z[i][j];
        else for(int t=0;t<R;++t) value+=z[i][t]*d[j*R+t];
        y[size_t(j)*m+i]=float(value+p[j]);
    }
}

template<int R>
static int rows(int b,int m,int k,int q,const float *x,const double *p,float *y) {
    int i=0;
    if(b==2) for(;i<m-1;i+=2) tile<2,R>(x+size_t(i)*k,p,y+i,m,k,q);
    for(;i<m;++i) tile<1,R>(x+size_t(i)*k,p,y+i,m,k,q);
    return 0;
}

extern "C" int folda_vector_lanes() { return lanes(); }
extern "C" int folda_vector(int b,int m,int k,int q,int count,int64_t length,
                            const int32_t *desc,const float *x,const double *p,
                            int64_t size,float *y) {
    if(count!=1 || length!=2 || m<1 || k<1 || int64_t(m)*k>=(1LL<<31) ||
       q<1 || q>8 || (b!=1 && b!=2)) return -1;
    int r=desc[1];
    if(desc[0]!=k || r<1 || r>q || size!=q+int64_t(r)*k+(q==r ? 0 : q*r)) return -1;
    #define DISPATCH(R) case R: return rows<R>(b,m,k,q,x,p,y);
    switch(r) {
        DISPATCH(1) DISPATCH(2) DISPATCH(3) DISPATCH(4) DISPATCH(5) DISPATCH(6) DISPATCH(7) DISPATCH(8)
    }
    #undef DISPATCH
    return -1;
}
