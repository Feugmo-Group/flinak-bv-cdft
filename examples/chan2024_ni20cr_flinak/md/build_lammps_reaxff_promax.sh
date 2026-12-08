#!/bin/bash
# LAMMPS stable + REAXFF/QEQ on promax (DGX Spark: ARM64 Grace CPU + NVIDIA GB10, CUDA 13.0, no SLURM, no MPI needed).
# Two builds in $HOME/lammps-reaxff (outside the repo):
#   omp : CPU, OPENMP package (pair reaxff/omp, fix qeq/reaxff/omp)     -> $PREFIX/omp/bin/lmp
#   kk  : KOKKOS CUDA (GB10 = compute capability 12.1) + OpenMP host   -> $PREFIX/kk/bin/lmp
# Usage: bash build_lammps_reaxff_promax.sh [omp|kk|both]   (compiles with 6 threads; the machine is shared)
set -euo pipefail
WHICH=${1:-both}
PREFIX="$HOME/lammps-reaxff"
SRC="$PREFIX/src"
BRANCH=${LAMMPS_BRANCH:-stable}
NJ=6
mkdir -p "$PREFIX"
[ -d "$SRC" ] || git clone --depth=1 --branch "$BRANCH" https://github.com/lammps/lammps.git "$SRC"
COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=OFF -DBUILD_OMP=ON -DPKG_REAXFF=ON -DPKG_QEQ=ON -DPKG_EXTRA-FIX=ON -DPKG_OPENMP=ON"

if [ "$WHICH" = omp ] || [ "$WHICH" = both ]; then
  cmake -S "$SRC/cmake" -B "$PREFIX/build-omp" -DCMAKE_INSTALL_PREFIX="$PREFIX/omp" $COMMON \
        -DCMAKE_CXX_FLAGS="-O3 -mcpu=native"
  cmake --build "$PREFIX/build-omp" --parallel $NJ
  cmake --install "$PREFIX/build-omp"
fi

if [ "$WHICH" = kk ] || [ "$WHICH" = both ]; then
  CUDA_ROOT=/usr/local/cuda
  export PATH="$CUDA_ROOT/bin:$PATH"
  export CUDACXX="$CUDA_ROOT/bin/nvcc"
  export NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++
  KARCH=${KOKKOS_ARCH:-BLACKWELL121}
  cmake -S "$SRC/cmake" -B "$PREFIX/build-kk" -DCMAKE_INSTALL_PREFIX="$PREFIX/kk" $COMMON \
        -DCMAKE_CXX_COMPILER="$SRC/lib/kokkos/bin/nvcc_wrapper" \
        -DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_OPENMP=ON -DKokkos_ARCH_${KARCH}=ON
  cmake --build "$PREFIX/build-kk" --parallel $NJ
  cmake --install "$PREFIX/build-kk"
fi
ls -la "$PREFIX"/*/bin/lmp
