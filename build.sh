#!/usr/bin/env bash
# Build native Ampere sm_86 Wide-64 (STRATA_WINDOW_MAX_T=64) Strata (q4_lite geometry).
set -euo pipefail

STRATA_HOME="${STRATA_HOME:-$HOME/strata-qwen4}"
STRATA_REPO="${STRATA_REPO:-https://github.com/Niko1221/Strata.git}"
STRATA_REF="${STRATA_REF:-v0.2.33}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}"
SRC="$STRATA_HOME/src/Strata"
OUT="$STRATA_HOME/bin-sm86-w64"

mkdir -p "$STRATA_HOME/src" "$OUT"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch "$STRATA_REF" "$STRATA_REPO" "$SRC" 2>/dev/null \
    || git clone --depth 80 "$STRATA_REPO" "$SRC"
fi

cd "$SRC"
if [[ "$STRATA_REF" == pull/* ]]; then
  git fetch origin "$STRATA_REF:pr_target" --force
  git checkout --force pr_target
else
  git fetch --depth 1 origin "refs/tags/$STRATA_REF:refs/tags/$STRATA_REF" 2>/dev/null \
    || git fetch --depth 80 origin "$STRATA_REF"
  git checkout --force "$STRATA_REF" 2>/dev/null || git checkout --force FETCH_HEAD
fi

echo "Building Strata commit: $(git rev-parse --short HEAD)"

docker run --rm \
  -v "$SRC:/src:ro" \
  -v "$OUT:/out" \
  -w /src \
  "$CUDA_IMAGE" bash -lc '
    set -euo pipefail
    apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build libgomp1 libatomic1 python3 >/dev/null
    cmake -S /src/engine -B /tmp/build-sm86-w64 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_WINDOW_MAX_T=64 \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_PORTABLE=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=86-real
    cmake --build /tmp/build-sm86-w64 -j "'"$BUILD_JOBS"'" --target strata
    cp -a /tmp/build-sm86-w64/strata /out/strata
    for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
      cp -L "/usr/local/cuda/lib64/$lib" "/out/$lib"
    done
    chown -R '"$(id -u):$(id -g)"' /out
  '

ls -lh "$OUT"
LD_LIBRARY_PATH="$OUT:${LD_LIBRARY_PATH:-}" "$OUT/strata" --version
