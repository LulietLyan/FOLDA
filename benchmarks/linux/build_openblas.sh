#!/usr/bin/env bash
# Build from a clean archive of the pinned release; never build in the user's checkout.
set -euo pipefail
src=${1:?OpenBLAS Git checkout}
prefix=${2:?new installation directory}
commit=e0166008be8e466242aa76b2ff75ce3f0fbf574a
mkdir "$prefix"
prefix=$(realpath "$prefix")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$src" archive "$commit" | tar -C "$tmp" -xf -
cd "$tmp"
printf '%s\n' "$commit" > "$prefix/revision"
args=(NOFORTRAN=1 NO_LAPACK=1 NO_LAPACKE=1 USE_THREAD=1 USE_OPENMP=0 NUM_THREADS=64)
if [[ -n "${TARGET:-}" ]]; then args+=("TARGET=$TARGET");fi
printf '%s\n' "${args[@]}" > "$prefix/config"
make -j"${JOBS:-4}" "${args[@]}" libs shared >"$prefix/build.log" 2>&1
make "${args[@]}" PREFIX="$prefix" install >>"$prefix/build.log" 2>&1
sha256sum "$prefix/lib/libopenblas.so" > "$prefix/library.sha256"
