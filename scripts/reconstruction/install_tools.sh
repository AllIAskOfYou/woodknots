#!/bin/bash
# Installs COLMAP 4.2.1 (CUDA + ONNX), OpenMVS v2.4.0 (CUDA) and Pillow; see INSTALL.md.
# Needs Ubuntu 24.04 with CUDA 13 + cuDNN 9 (e.g. nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04),
# root, and internet access. On the cluster, run build_container.sh instead of this.
set -euo pipefail

COLMAP_VERSION=${COLMAP_VERSION:-4.2.1}
OPENMVS_VERSION=${OPENMVS_VERSION:-v2.4.0}
ONNX_VERSION=${ONNX_VERSION:-1.30.0}  # the version COLMAP 4.2.1 pins
# A100, L4, H100, B200, B300 + PTX for newer GPUs. CMake 3.28's "all-major" still lists 50-70,
# which CUDA 13 dropped. "native" = only this node's GPU, faster build.
CUDA_ARCHS=${CUDA_ARCHS:-"80-real;89-real;90-real;100-real;103-real;120"}
JOBS=$(nproc)
SRC=/opt/src

step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

[ "$(id -u)" -eq 0 ] || { echo "run as root"; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc not found: needs a CUDA devel base"; exit 1; }
nvcc --version | grep -q "release 13\." || { echo "needs CUDA 13 (the ONNX Runtime GPU build targets it)"; exit 1; }
ldconfig -p | grep -q libcudnn.so.9 || echo "WARNING: cuDNN 9 not found; ALIKED/LightGlue will not run on the GPU"

step "System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y \
    git cmake ninja-build build-essential pkg-config curl ca-certificates \
    python3 python3-pil \
    libboost-program-options-dev libboost-graph-dev libboost-system-dev \
    libboost-iostreams-dev libboost-serialization-dev libboost-thread-dev \
    libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
    libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev libglew-dev \
    libcgal-dev libceres-dev libsuitesparse-dev libgmp-dev libmpfr-dev libnanoflann-dev \
    libcurl4-openssl-dev libssl-dev libmkl-full-dev libomp-dev \
    libopencv-dev libpng-dev libjpeg-dev libtiff-dev libjxl-dev zlib1g-dev \
    libglu1-mesa-dev libglfw3-dev
mkdir -p /usr/include/opencv4  # Ubuntu OpenImageIO CMake config workaround
mkdir -p "$SRC"

# COLMAP normally downloads ONNX Runtime from GitHub, but that release is gone (404).
# NuGet has the same version's libraries and headers (GPU build: CUDA 13).
step "ONNX Runtime $ONNX_VERSION (from NuGet)"
rm -rf /opt/onnxruntime "$SRC/ort.nupkg"
curl -fL -o "$SRC/ort.nupkg" \
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/$ONNX_VERSION/microsoft.ml.onnxruntime.gpu.linux.$ONNX_VERSION.nupkg"
python3 - "$SRC/ort.nupkg" <<'PY'
import os, shutil, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for name in z.namelist():
    if name.startswith("buildTransitive/native/include/") and name.endswith(".h"):
        dst = "/opt/onnxruntime/include/onnxruntime/" + os.path.basename(name)
    elif name.startswith("runtimes/linux-x64/native/") and "tensorrt" not in name:
        dst = "/opt/onnxruntime/lib/" + os.path.basename(name)
    else:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with z.open(name) as src, open(dst, "wb") as out:
        shutil.copyfileobj(src, out)
PY
ln -sf libonnxruntime.so /opt/onnxruntime/lib/libonnxruntime.so.1  # its SONAME
echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf
ldconfig

step "COLMAP $COLMAP_VERSION"
rm -rf "$SRC/colmap"
git clone --branch "$COLMAP_VERSION" --depth 1 https://github.com/colmap/colmap.git "$SRC/colmap"
cmake -S "$SRC/colmap" -B "$SRC/colmap/build" -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/colmap \
    -DCUDA_ENABLED=ON \
    -DONNX_ENABLED=ON \
    -DFETCH_ONNX=OFF \
    -Donnxruntime_INCLUDE_DIR_HINTS=/opt/onnxruntime/include \
    -Donnxruntime_LIBRARY_DIR_HINTS=/opt/onnxruntime/lib \
    -DGUI_ENABLED=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    -DBLA_VENDOR=Intel10_64lp
ninja -C "$SRC/colmap/build" -j"$JOBS" install
ln -sf /opt/colmap/bin/colmap /usr/local/bin/colmap
echo /opt/colmap/lib > /etc/ld.so.conf.d/colmap.conf

step "Eigen 3.4 (for OpenMVS)"
rm -rf "$SRC/eigen"
git clone --branch 3.4 --depth 1 https://gitlab.com/libeigen/eigen.git "$SRC/eigen"
cmake -S "$SRC/eigen" -B "$SRC/eigen/build" -DCMAKE_INSTALL_PREFIX=/opt/eigen
cmake --install "$SRC/eigen/build"

step "CGAL 6.0.1 (for OpenMVS)"  # header-only; v2.4.0 needs CGAL 6, Ubuntu has 5.6
rm -rf "$SRC/cgal"
git clone --branch v6.0.1 --depth 1 https://github.com/CGAL/cgal.git "$SRC/cgal"
cmake -S "$SRC/cgal" -B "$SRC/cgal/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/cgal
cmake --install "$SRC/cgal/build"

step "VCG (for OpenMVS)"  # header-only; OpenMVS uses its author's fork
rm -rf "$SRC/vcglib"
git clone --depth 1 https://github.com/cdcseacave/VCG.git "$SRC/vcglib"

step "OpenMVS $OPENMVS_VERSION"
rm -rf "$SRC/openMVS"
git clone --branch "$OPENMVS_VERSION" --depth 1 https://github.com/cdcseacave/openMVS.git "$SRC/openMVS"
# v2.4.0 needs OpenCV >= 4.11 for this constant (only used to save .jxl); Ubuntu has 4.6
sed -i 's/cv::IMWRITE_JPEGXL_QUALITY/640 \/* cv::IMWRITE_JPEGXL_QUALITY *\//' "$SRC/openMVS/libs/Common/Types.inl"
# v2.4.0 bug (fixed upstream): sampler reads 8-bit pixels as float, breaking texture seam leveling
sed -i 's/Sampler::Sample< INTERTYPE, INTERTYPE,/Sampler::Sample< TYPE, INTERTYPE,/' "$SRC/openMVS/libs/Common/Types.inl"
grep -q 'Sampler::Sample< TYPE, INTERTYPE,' "$SRC/openMVS/libs/Common/Types.inl"
cmake -S "$SRC/openMVS" -B "$SRC/openMVS/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/openmvs \
    -DOpenMVS_USE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    -DEIGEN3_INCLUDE_DIR=/opt/eigen/include/eigen3 \
    -DCMAKE_PREFIX_PATH="/opt/eigen;/opt/cgal" \
    -DCGAL_DIR=/opt/cgal/lib/cmake/CGAL \
    -DVCG_ROOT="$SRC/vcglib" \
    -DOpenMVS_BUILD_VIEWER=OFF \
    -DOpenMVS_USE_PYTHON=OFF \
    -DOpenMVS_USE_SIFTGPU=OFF \
    -DOpenMVS_USE_BREAKPAD=OFF \
    -DOpenMVS_ENABLE_TESTS=OFF
cmake --build "$SRC/openMVS/build" -j"$JOBS"
cmake --install "$SRC/openMVS/build"
ln -sf /opt/openmvs/bin/OpenMVS/* /usr/local/bin/
printf '/opt/openmvs/lib\n/opt/openmvs/lib/OpenMVS\n' > /etc/ld.so.conf.d/openmvs.conf
ldconfig

step "Cleanup"  # sources and build trees: several GB the image does not need
rm -rf "$SRC"
apt-get clean
rm -rf /var/lib/apt/lists/*

step "Checks"
fail=0
# no pipefail in checks: grep -q exits early, SIGPIPE-ing a long --help output
check() { if (set +o pipefail; eval "$2") >/dev/null 2>&1; then echo "  ok    $1"; else echo "  FAIL  $1"; fail=1; fi; }
colmap version | head -n 3 || true
check "COLMAP built with CUDA"           "colmap version | grep -q 'with CUDA'"
check "ONNX Runtime CUDA provider loads" "! ldd /opt/onnxruntime/lib/libonnxruntime_providers_cuda.so | grep -q 'not found'"
# 4.2.1's --help shows only the default type, so look in the binary
check "COLMAP has ALIKED"                "grep -aq ALIKED_N16ROT /opt/colmap/bin/colmap"
check "COLMAP has LightGlue"             "grep -aq ALIKED_LIGHTGLUE /opt/colmap/bin/colmap"
check "COLMAP has global_mapper"         "colmap global_mapper -h"
check "COLMAP linked to ONNX Runtime"     "ldd /opt/colmap/bin/colmap | grep -q '/opt/onnxruntime/lib/libonnxruntime.so'"
for tool in InterfaceCOLMAP DensifyPointCloud ReconstructMesh RefineMesh TextureMesh; do
    check "$tool on PATH" "command -v $tool"
done
check "DensifyPointCloud built with CUDA" "DensifyPointCloud --help | grep -qe cuda-device -e gpu-device"
check "RefineMesh built with CUDA"        "RefineMesh --help | grep -qe cuda-device -e gpu-device"
check "Pillow"                            "python3 -c 'import PIL'"
[ "$fail" -eq 0 ] || { echo "Some checks failed."; exit 1; }
echo "All tools installed."
