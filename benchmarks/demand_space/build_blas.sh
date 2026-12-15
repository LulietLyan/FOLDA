#!/usr/bin/env bash
# Build an isolated BLAS for the projection and the FP64 measurement kernels.
set -eo pipefail
umask 077
exec > job.log 2>&1
ulimit -c 0
date
for i in {1..90}; do test -s cpus && break; sleep 1; done
test -s cpus
taskset -pc "$(cat cpus)" $$
lscpu
grep -qw sme /proc/cpuinfo
source ./toolchain.sh
set -u
export OPENBLAS_NUM_THREADS=1
unset OMP_NUM_THREADS
sha256sum openblas-0.3.34.tar.gz
mkdir source
tar -xzf openblas-0.3.34.tar.gz -C source
args=(TARGET=ARMV9SME DYNAMIC_ARCH=0 USE_THREAD=1 USE_OPENMP=0 NUM_THREADS=8
      NO_AFFINITY=1 NOFORTRAN=1 NO_LAPACK=1 BUILD_SINGLE=1 BUILD_DOUBLE=1 CC="$CC")
make -C source -j"$(nproc)" "${args[@]}" libs netlib shared > build.log 2>&1
make -C source "${args[@]}" PREFIX="$PWD/blas" install >> build.log 2>&1
# Keep all library internals private, including initialization and thread state.
echo '{ global: sgemm_; sgemv_; dgemm_; dgemv_; local: *; };' > exports.map
"$CC" -shared -o matmul.so -Wl,--version-script=exports.map -Wl,-Bsymbolic \
    -Wl,-u,sgemm_,-u,sgemv_,-u,dgemm_,-u,dgemv_ -Wl,-z,defs \
    blas/lib/libopenblas.a -lm -pthread -ldl
nm -D --defined-only matmul.so | tee symbols.log
for op in sgemm_ sgemv_ dgemm_ dgemv_; do grep -qw "$op" symbols.log; done
sha256sum matmul.so blas/lib/libopenblas.a > lib.sha256
date
echo done
