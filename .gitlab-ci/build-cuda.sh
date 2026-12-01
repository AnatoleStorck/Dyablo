set -ex

if [ $# -ge 1 ]
then
    Kokkos_ARCH=$1
else
    Kokkos_ARCH='PASCAL61'
fi

mkdir build
cd build

cmake_args=()
if [[ -n "${DYABLO_CMAKE_ARGS:-}" ]]
then
    cmake_args+=("-DDYABLO_CMAKE_ARGS=${DYABLO_CMAKE_ARGS}")
fi

cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DDYABLO_ENABLE_UNIT_TESTING=ON \
    -DKokkos_ENABLE_CUDA=ON \
    "${cmake_args[@]}" \
    ${Kokkos_ARCH:+-DKokkos_ARCH=${Kokkos_ARCH}} \
    ..
cmake --build . -j `nproc`
