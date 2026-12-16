// Opt-in single-thread readout lowering for Apple M4. Each panel stores its
// selected FP64 rows and, only if needed, a small row-major decoder.
#include <arm_neon.h>
#include <arm_sme.h>
#include <cstdint>
#include <sys/sysctl.h>

namespace {
constexpr int Max = 6;
struct Job {
    int m, k, q, panels;
    const int32_t *desc;
    const float *x;
    const double *packed;
    float *y;
};

// Load a row fragment only once per input tile. Independent uses the same
// implementation with R=q, including the same FP32 -> FP64 conversions.
template<int R,int B>
inline __attribute__((always_inline))
void neon(const float *x, int stride, int n, const double *p, double *z) {
    constexpr int U = R*B<=4 ? 4 : R*B<=10 ? 2 : 1;
    float64x2_t a[B][R][U]={};
    int k=0;
    for(; k<=n-2*U; k+=2*U) {
        #pragma clang loop unroll(full)
        for(int t=0;t<U;++t) {
            float64x2_t v[B];
            #pragma clang loop unroll(full)
            for(int i=0;i<B;++i)
                v[i]=vcvt_f64_f32(vld1_f32(x+size_t(i)*stride+k+2*t));
            #pragma clang loop unroll(full)
            for(int j=0;j<R;++j) {
                auto w=vld1q_f64(p+size_t(j)*n+k+2*t);
                #pragma clang loop unroll(full)
                for(int i=0;i<B;++i)
                    a[i][j][t]=vfmaq_f64(a[i][j][t],v[i],w);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<B;++i) {
        #pragma clang loop unroll(full)
        for(int j=0;j<R;++j) {
            auto sum=a[i][j][0];
            for(int t=1;t<U;++t) sum=vaddq_f64(sum,a[i][j][t]);
            z[i*Max+j]=vaddvq_f64(sum);
        }
    }
    for(;k<n;++k)
        for(int i=0;i<B;++i) for(int j=0;j<R;++j)
            z[i*Max+j]+=double(x[size_t(i)*stride+k])*p[size_t(j)*n+k];
}

// A thin product need not fill both dimensions of an outer-product tile.
// Stripe K across four streaming vectors per measurement instead. Each
// group of four ZA slices accumulates one (input row, direction) pair.
inline __attribute__((always_inline))
svfloat64_t load8(const float *x) __arm_streaming {
    auto u=svld1uw_u64(svptrue_b64(),reinterpret_cast<const uint32_t*>(x));
    return svcvt_f64_f32_x(svptrue_b64(),svreinterpret_f32_u64(u));
}

template<int R,int B,bool Indexed>
inline __attribute__((always_inline))
int multiply(const float *x,int stride,int n,const double *p,const int32_t *slots)
        __arm_streaming __arm_inout("za") {
    static_assert(B*R<=16);
    int k=0;
    for(; k<=n-32; k+=32) {
        auto v=svcreate4_f64(load8(x+k),load8(x+k+8),load8(x+k+16),load8(x+k+24));
        auto u=v;
        if constexpr(B==2) {
            const float *row=x+stride+k;
            u=svcreate4_f64(load8(row),load8(row+8),load8(row+16),load8(row+24));
        }
        #pragma clang loop unroll(full)
        for(int j=0;j<R;++j) {
            auto w=svld1_f64_x4(svptrue_c64(),p+size_t(j)*n+k);
            const int base=Indexed ? slots[j]*B : j;
            svmla_za64_f64_vg1x4(base,v,w);
            if constexpr(B==2) svmla_za64_f64_vg1x4(base+(Indexed ? 1 : R),u,w);
        }
    }
    return k;
}

inline __attribute__((always_inline))
double reduce(int i) __arm_streaming __arm_inout("za") {
    auto s=svread_za64_f64_vg1x4(i);
    auto pg=svptrue_b64();
    auto a=svadd_f64_x(pg,svget4_f64(s,0),svget4_f64(s,1));
    auto b=svadd_f64_x(pg,svget4_f64(s,2),svget4_f64(s,3));
    return svaddv_f64(pg,svadd_f64_x(pg,a,b));
}

template<int R,int B>
inline __attribute__((always_inline))
void sme(const float *x, int stride, int n, const double *p, double *z)
        __arm_streaming __arm_inout("za") {
    svzero_za();
    int k=multiply<R,B,false>(x,stride,n,p,nullptr);
    #pragma clang loop unroll(full)
    for(int i=0;i<R*B;++i) z[(i/R)*Max+i%R]=reduce(i);
    for(;k<n;++k)
        for(int i=0;i<B;++i) for(int j=0;j<R;++j)
            z[i*Max+j]+=double(x[size_t(i)*stride+k])*p[size_t(j)*n+k];
}

// Equal columns of two exact decoders contribute to the same linear
// combination. Give them one ZA accumulator even across disjoint panels.
// The map is fixed before timing. Each slot holds B groups of four slices.
template<int B>
inline __attribute__((always_inline))
void indexed(const Job &a,int first) __arm_streaming __arm_inout("za") {
    const int count=a.desc[0];
    const double *decoder=a.packed+a.q;
    const double *p=decoder+count*a.q;
    const float *x=a.x+size_t(first)*a.k;
    svzero_za();
    for(int h=0;h<a.panels;++h) {
        const int32_t *d=a.desc+8LL*(h+1LL);
        const int n=d[0],r=d[1];
        #define MULTIPLY(R) case R: multiply<R,B,true>(x,a.k,n,p,d+2); break;
        switch(r) {
            MULTIPLY(1) MULTIPLY(2) MULTIPLY(3)
            MULTIPLY(4) MULTIPLY(5) MULTIPLY(6)
        }
        #undef MULTIPLY
        x+=n;
        p+=size_t(n)*r;
    }
    double z[16];
    for(int d=0;d<count*B;++d) z[d]=reduce(d);
    for(int i=0;i<B;++i) for(int j=0;j<a.q;++j) {
        double sum=0;
        for(int d=0;d<count;++d) sum+=decoder[j*count+d]*z[d*B+i];
        a.y[size_t(j)*a.m+first+i]=float(sum+a.packed[j]);
    }
}

// Same slot map on NEON for the matched ISA control. Dynamic indices
// can cause spills, which are included in the measured execution time.
template<int B>
void neon_indexed(const Job &a,int first) {
    const int count=a.desc[0];
    const double *decoder=a.packed+a.q;
    const double *p=decoder+count*a.q;
    const float *x=a.x+size_t(first)*a.k;
    double acc[16]={};
    for(int h=0;h<a.panels;++h) {
        const int32_t *d=a.desc+8LL*(h+1LL);
        const int n=d[0],r=d[1];
        double z[B*Max];
        #define DOT(R) case R: neon<R,B>(x,a.k,n,p,z); break;
        switch(r) {
            DOT(1) DOT(2) DOT(3) DOT(4) DOT(5) DOT(6)
        }
        #undef DOT
        for(int j=0;j<r;++j) for(int i=0;i<B;++i)
            acc[d[2+j]*B+i]+=z[i*Max+j];
        p+=size_t(n)*r;
        x+=n;
    }
    for(int i=0;i<B;++i) for(int j=0;j<a.q;++j) {
        double sum=0;
        for(int d=0;d<count;++d)
            sum+=decoder[j*count+d]*acc[d*B+i];
        a.y[size_t(j)*a.m+first+i]=float(sum+a.packed[j]);
    }
}

template<int B>
inline __attribute__((always_inline))
void recover(int q, int r, const double *decoder, const double *z, double *acc)
        __arm_streaming_compatible {
    for(int i=0;i<B;++i) for(int j=0;j<q;++j) {
        if(r==q) acc[i*Max+j]+=z[i*Max+j];
        else for(int d=0;d<r;++d)
            acc[i*Max+j]+=decoder[j*r+d]*z[i*Max+d];
    }
}

// Both paths execute identical panel descriptors. The offset is added once
// after all panels, and only the final outputs are rounded to FP32.
#define DOT_CASE(KERNEL,R) case R: KERNEL<R,B>(x,a.k,n,p,z); break;
#define ROWS(KERNEL) \
    double acc[B*Max]={},z[B*Max]; \
    const double *p=a.packed+a.q; \
    const float *x=a.x+size_t(first)*a.k; \
    for(int h=0;h<a.panels;++h) { \
        const int n=a.desc[2LL*h],r=a.desc[2LL*h+1]; \
        switch(r) { \
            DOT_CASE(KERNEL,1) DOT_CASE(KERNEL,2) DOT_CASE(KERNEL,3) \
            DOT_CASE(KERNEL,4) DOT_CASE(KERNEL,5) DOT_CASE(KERNEL,6) \
        } \
        p+=size_t(n)*r; \
        if(r) recover<B>(a.q,r,p,z,acc); \
        if(r<a.q) p+=r*a.q; \
        x+=n; \
    } \
    for(int i=0;i<B;++i) for(int j=0;j<a.q;++j) \
        a.y[size_t(j)*a.m+first+i]=float(acc[i*Max+j]+a.packed[j]);

template<int B>
void core(const Job &a,int first) { ROWS(neon) }
template<int B>
inline __attribute__((always_inline))
void stream(const Job &a,int first) __arm_streaming __arm_inout("za") { ROWS(sme) }
#undef ROWS
#undef DOT_CASE

__arm_new("za") __arm_locally_streaming __attribute__((noinline))
int streaming(const Job &a,int block) {
    if(svcntd()!=8) return -3;
    int i=0;
    if(block>10) {
        if(block==12) for(;i+2<=a.m;i+=2) indexed<2>(a,i);
        for(;i<a.m;++i) indexed<1>(a,i);
        return 0;
    }
    if(block==2) for(;i+2<=a.m;i+=2) stream<2>(a,i);
    for(;i<a.m;++i) stream<1>(a,i);
    return 0;
}
bool feature(const char *name) {
    int value=0;
    size_t size=sizeof(value);
    return sysctlbyname(name,&value,&size,nullptr,0)==0 && value==1;
}
}

extern "C" int folda_has_sme64() {
    return feature("hw.optional.arm.FEAT_SME2") && feature("hw.optional.arm.FEAT_SME_F64F64");
}

extern "C" int folda_readouts(int mode,int m,int k,int q,int panels,int64_t desc_size,const int32_t *desc,
                              const float *x,const double *packed,int64_t size,float *y) {
    if(m<1 || k<1 || int64_t(m)*k>=1LL<<31 || q<1 || q>Max || panels<1 || panels>k)
        return -1;
    const bool neon_slots=(mode==31 || mode==32);
    const bool indexed_mode=(mode==21 || mode==22 || neon_slots);
    if(desc_size!=(indexed_mode ? 8LL*(panels+1LL) : 2LL*panels)) return -1;
    const int slots=indexed_mode ? desc[0] : 0;
    if(indexed_mode && (slots<1 || slots>16/(mode%10))) return -1;
    int64_t length=0,used=q+slots*q;
    for(int h=0;h<panels;++h) {
        const int32_t *d=desc+(indexed_mode ? 8LL*(h+1LL) : 2LL*h);
        const int n=d[0],r=d[1];
        if(n<=0 || r<0 || r>q) return -1;
        length+=n;
        if(indexed_mode) {
            if(n%32) return -1;
            for(int i=0;i<r;++i) if(d[2+i]<0 || d[2+i]>=slots) return -1;
        }
        used+=int64_t(n)*r+(!indexed_mode && r<q ? q*r : 0);
    }
    if(length!=k || used!=size) return -1;
    const Job a{m,k,q,panels,desc,x,packed,y};
    if(neon_slots) {
        int i=0;
        if(mode==32) for(;i+2<=m;i+=2) neon_indexed<2>(a,i);
        for(;i<m;++i) neon_indexed<1>(a,i);
        return 0;
    }
    if(indexed_mode || mode==11 || mode==12) {
        static const bool available=folda_has_sme64();
        if(!available) return -2;
        return streaming(a,mode-10);
    }
    int i=0;
    if(mode==2) for(;i+2<=m;i+=2) core<2>(a,i);
    else if(mode!=1) return -1;
    for(;i<m;++i) core<1>(a,i);
    return 0;
}
