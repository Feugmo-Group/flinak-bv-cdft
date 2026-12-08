#!/bin/bash
# LAMMPS stable_22Jul2025 with KOKKOS (CUDA, A30 = Ampere80) + REAXFF/QEQ on yemba, installed in $HOME.
# The system builds in /usr/local/src/lammps have no REAXFF-capable GPU path (GPU package only, no KOKKOS),
# so ReaxFF ran on CPU. Follows ~/build_lammps_mace.sh: login node (cmake 3.26, gcc 11, ninja; compiling CUDA
# needs nvcc, not a GPU), GCC-built OpenMPI named by absolute path, CUDA 12.8 from nvhpc 25.3.
set -euo pipefail

CUDA_ROOT=/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8
MPI_ROOT=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1
SRC="$HOME/lammps-reaxff-src"
PREFIX="$HOME/lammps-reaxff-kokkos"

[ -d "$SRC" ] || git clone --depth=1 --branch stable_22Jul2025 https://github.com/lammps/lammps.git "$SRC"
export CC=/usr/bin/gcc
export CUDACXX="$CUDA_ROOT/bin/nvcc"
export PATH="$MPI_ROOT/bin:$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_ROOT/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
# nvcc_wrapper drives nvcc for Kokkos CUDA files and the host compiler for the rest
export OMPI_CXX="$SRC/lib/kokkos/bin/nvcc_wrapper"
export NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++
export OMPI_CC=/usr/bin/gcc

cd "$SRC"
rm -rf _build
cmake -S cmake -B _build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_CXX_COMPILER="$MPI_ROOT/bin/mpicxx" \
  -DCMAKE_C_COMPILER="$MPI_ROOT/bin/mpicc" \
  -DBUILD_MPI=ON -DBUILD_OMP=ON \
  -DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_OPENMP=ON -DKokkos_ARCH_AMPERE80=ON \
  -DPKG_REAXFF=ON -DPKG_QEQ=ON -DPKG_KSPACE=ON -DPKG_MANYBODY=ON -DPKG_MOLECULE=ON \
  -DPKG_RIGID=ON -DPKG_OPENMP=ON

echo "=== CONFIGURE OK, building ==="
cmake --build _build --parallel 24
cmake --install _build --prefix="$PREFIX"
echo "=== INSTALLED to $PREFIX ==="
ls -la "$PREFIX/bin/"
