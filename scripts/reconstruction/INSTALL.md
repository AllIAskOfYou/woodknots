# Installing the tools for `reconstruct.py`

`reconstruct.py` calls COLMAP and OpenMVS on the command line. It needs:

| Component | Version | Why |
|---|---|---|
| NVIDIA driver | ≥ 580 (CUDA 13) | GPU feature matching, ALIKED/LightGlue, densification, mesh refinement |
| CUDA toolkit + cuDNN | CUDA 13.0, cuDNN 9 | the ONNX Runtime GPU build is for CUDA 13 and loads cuDNN 9 at runtime |
| ONNX Runtime | 1.30.0 GPU, from NuGet | runs ALIKED/LightGlue inside COLMAP |
| COLMAP | 4.2.1 (any ≥ 4.0), built with CUDA and ONNX | SfM, ALIKED, LightGlue, `global_mapper` |
| OpenMVS | v2.4.0 (latest release), built with CUDA | densification, meshing, mesh refinement, texturing (JPEG quality 95) |
| Python | ≥ 3.10 with Pillow ≥ 10 | image preprocessing; everything else is the standard library |

Flag names change between versions. The script reads each tool's `--help` and
stops with a clear message if a flag it needs is missing. It also picks
OpenMVS's `--cuda-device` (v2.4) or `--gpu-device` (newer `develop` builds).
Any build that passes these checks should work.

The steps below target **Ubuntu 24.04**. Commands run as root, as in a
container; on a normal machine, prefix them with `sudo`. COLMAP and OpenMVS go
into separate prefixes (`/opt/colmap`, `/opt/openmvs`).

## 1. Base system: CUDA 13 + cuDNN 9

The easiest base is NVIDIA's image, which already contains the CUDA toolkit
and cuDNN:

```
nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04
```

On bare metal, install the NVIDIA driver (≥ 580), CUDA 13.0 toolkit and cuDNN 9
for CUDA 13 (`libcudnn9-cuda-13`) from NVIDIA's apt repository. Then check:

```bash
nvidia-smi          # driver sees the GPU
nvcc --version      # CUDA 13.0
ldconfig -p | grep libcudnn.so.9
```

## 2. System packages

One command for both builds:

```bash
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y \
    git cmake ninja-build build-essential ccache pkg-config curl ca-certificates \
    python3 python3-pip \
    libboost-program-options-dev libboost-graph-dev libboost-system-dev \
    libboost-iostreams-dev libboost-serialization-dev libboost-thread-dev \
    libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
    libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev libglew-dev \
    libcgal-dev libceres-dev libsuitesparse-dev libgmp-dev libmpfr-dev libnanoflann-dev \
    libcurl4-openssl-dev libssl-dev libmkl-full-dev libomp-dev \
    libopencv-dev libpng-dev libjpeg-dev libtiff-dev libjxl-dev zlib1g-dev \
    libglu1-mesa-dev libglfw3-dev
mkdir -p /usr/include/opencv4   # workaround for Ubuntu's OpenImageIO CMake config (from COLMAP's docs)
```

`cmake --version` must report ≥ 3.24 (OpenMVS requires it). Ubuntu 24.04 ships 3.28.

## 3. COLMAP 4.x with CUDA and ONNX

By default, COLMAP's build downloads ONNX Runtime 1.30.0 (CUDA 12 build) from
`github.com/microsoft/onnxruntime`. That repository currently returns 404, so
install the same version from NuGet instead. NuGet's GPU build targets CUDA 13,
which is why this guide uses CUDA 13. The GUI is not needed.

```bash
# ONNX Runtime 1.30.0: headers and libraries from the NuGet package
mkdir -p /opt/src /opt/onnxruntime/include/onnxruntime /opt/onnxruntime/lib
curl -fL -o /opt/src/ort.nupkg \
    https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.30.0/microsoft.ml.onnxruntime.gpu.linux.1.30.0.nupkg
python3 -c "import zipfile; zipfile.ZipFile('/opt/src/ort.nupkg').extractall('/opt/src/ort')"
cp /opt/src/ort/buildTransitive/native/include/*.h /opt/onnxruntime/include/onnxruntime/
cp /opt/src/ort/runtimes/linux-x64/native/libonnxruntime{,_providers_shared,_providers_cuda}.so /opt/onnxruntime/lib/
ln -sf libonnxruntime.so /opt/onnxruntime/lib/libonnxruntime.so.1
echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && ldconfig

# COLMAP, using that ONNX Runtime instead of downloading one
git clone --branch 4.2.1 --depth 1 https://github.com/colmap/colmap.git /opt/src/colmap
cmake -S /opt/src/colmap -B /opt/src/colmap/build -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/colmap \
    -DCUDA_ENABLED=ON \
    -DONNX_ENABLED=ON \
    -DFETCH_ONNX=OFF \
    -Donnxruntime_INCLUDE_DIR_HINTS=/opt/onnxruntime/include \
    -Donnxruntime_LIBRARY_DIR_HINTS=/opt/onnxruntime/lib \
    -DGUI_ENABLED=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="80-real;89-real;90-real;100-real;103-real;120" \
    -DBLA_VENDOR=Intel10_64lp
ninja -C /opt/src/colmap/build install

ln -sf /opt/colmap/bin/colmap /usr/local/bin/colmap
echo /opt/colmap/lib > /etc/ld.so.conf.d/colmap.conf && ldconfig
```

Notes:
- The architecture list covers every GPU on the cluster (A100 = 80, L4 = 89,
  H100 = 90, B200 = 100, B300 = 103), plus PTX (`120`) that newer GPUs compile
  at first launch. Don't use `all-major`: CMake 3.28 predates CUDA 13 and
  expands it to architectures 50-70, which CUDA 13 no longer supports ("nvcc
  fatal: Unsupported gpu architecture 'compute_50'"). To build for the local
  GPU only (faster), use `native`.
- `-DBLA_VENDOR=Intel10_64lp` (MKL, as COLMAP's docs use) needs `libomp-dev`,
  which MKL only recommends. Without it, CMake fails with "Did not find BLAS
  library (required for SuiteSparse)".
- The ALIKED and LightGlue ONNX models download on first use and are cached.

Check:

```bash
colmap version                                    # "... with CUDA"
grep -ac ALIKED_LIGHTGLUE /opt/colmap/bin/colmap   # > 0 (4.2.1's --help doesn't list the types)
ldd /opt/colmap/bin/colmap | grep onnxruntime    # /opt/onnxruntime/lib/libonnxruntime.so.1
ldd /opt/onnxruntime/lib/libonnxruntime_providers_cuda.so | grep "not found"   # prints nothing
```

## 4. OpenMVS with CUDA

OpenMVS's own Docker build uses Eigen's 3.4 branch rather than Ubuntu's Eigen
package for the CUDA build. The steps below follow it, installing Eigen into its
own prefix so COLMAP's build is unaffected.

```bash
# Eigen 3.4 (header-only)
git clone --branch 3.4 --depth 1 https://gitlab.com/libeigen/eigen.git /opt/src/eigen
cmake -S /opt/src/eigen -B /opt/src/eigen/build -DCMAKE_INSTALL_PREFIX=/opt/eigen
cmake --install /opt/src/eigen/build

# CGAL 6.0.1 (header-only): v2.4.0 needs CGAL 6, Ubuntu 24.04 has 5.6
git clone --branch v6.0.1 --depth 1 https://github.com/CGAL/cgal.git /opt/src/cgal
cmake -S /opt/src/cgal -B /opt/src/cgal/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/cgal
cmake --install /opt/src/cgal/build

# VCG (header-only, OpenMVS's fork; needed only to build)
git clone --depth 1 https://github.com/cdcseacave/VCG.git /opt/src/vcglib

# OpenMVS v2.4.0
git clone --branch v2.4.0 --depth 1 https://github.com/cdcseacave/openMVS.git /opt/src/openMVS
# v2.4.0 uses an OpenCV >= 4.11 constant (only to save .jxl); Ubuntu 24.04 has OpenCV 4.6
sed -i 's/cv::IMWRITE_JPEGXL_QUALITY/640 \/* cv::IMWRITE_JPEGXL_QUALITY *\//' /opt/src/openMVS/libs/Common/Types.inl
# v2.4.0 bug (fixed upstream): sampler reads 8-bit pixels as float, breaking texture seam leveling
sed -i 's/Sampler::Sample< INTERTYPE, INTERTYPE,/Sampler::Sample< TYPE, INTERTYPE,/' /opt/src/openMVS/libs/Common/Types.inl
cmake -S /opt/src/openMVS -B /opt/src/openMVS/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/openmvs \
    -DOpenMVS_USE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80-real;89-real;90-real;100-real;103-real;120" \
    -DEIGEN3_INCLUDE_DIR=/opt/eigen/include/eigen3 \
    -DCMAKE_PREFIX_PATH="/opt/eigen;/opt/cgal" \
    -DCGAL_DIR=/opt/cgal/lib/cmake/CGAL \
    -DVCG_ROOT=/opt/src/vcglib \
    -DOpenMVS_BUILD_VIEWER=OFF \
    -DOpenMVS_USE_PYTHON=OFF \
    -DOpenMVS_USE_SIFTGPU=OFF \
    -DOpenMVS_USE_BREAKPAD=OFF \
    -DOpenMVS_ENABLE_TESTS=OFF
cmake --build /opt/src/openMVS/build -j"$(nproc)"
cmake --install /opt/src/openMVS/build

ln -sf /opt/openmvs/bin/OpenMVS/* /usr/local/bin/
printf '/opt/openmvs/lib\n/opt/openmvs/lib/OpenMVS\n' > /etc/ld.so.conf.d/openmvs.conf && ldconfig
```

If the system-package build fails at configure time (for example, a dependency
is too old), use the route OpenMVS documents: clone
[vcpkg](https://github.com/microsoft/vcpkg), run `./bootstrap-vcpkg.sh`,
`export VCPKG_ROOT=<path>`, and rerun the same `cmake` command. vcpkg then builds
all dependencies from source, which takes much longer.

Check:

```bash
DensifyPointCloud --help | grep -e cuda-device -e gpu-device   # present only in CUDA builds
RefineMesh --help | grep -e cuda-device -e gpu-device
```

## 5. Python

`reconstruct.py` needs only Pillow beyond the standard library:

```bash
apt-get install -y python3-pil        # Ubuntu 24.04: Pillow 10.2
```

Or in a virtual environment (Ubuntu 24.04's system Python refuses global `pip install`):

```bash
python3 -m venv /opt/venv && /opt/venv/bin/pip install "Pillow>=10"
```

Sections 2-5 are automated in [`install_tools.sh`](install_tools.sh).

## 6. Smoke test

```bash
python3 reconstruct.py --data_path <photos> --output /tmp/recon_test --resolution 1024 --no_refine
```

The script first prints the detected COLMAP and OpenMVS versions and whether a GPU
is visible. A missing tool, CUDA support, or flag stops it before any work starts.

## On this cluster (SLURM + pyxis)

One command builds the container image. Run it from the repo root on the login node:

```bash
bash scripts/reconstruction/build_container.sh
```

It starts `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04` on a `dev` node (no GPU needed to compile), runs
[`install_tools.sh`](install_tools.sh) (sections 2-5 above plus checks) inside
it, and saves the result to `containers/reconstruction.sqsh` (about 5.5 GB).
This takes about 25 minutes with `CPUS=32 MEM=128G`, longer with the default 16 CPUs. Output also goes to `containers/reconstruction_build.log`. It uses
`srun` on the `dev` partition (`frida` does not allow interactive jobs).
Override the defaults with environment variables, e.g.
`CPUS=32 MEM=128G bash scripts/reconstruction/build_container.sh`.

`install_tools.sh` also works on its own, as root, on any Ubuntu 24.04 machine
with CUDA 13 + cuDNN 9.

Run a reconstruction on `dev` (12 h limit) with `srun`:

```bash
srun -p dev --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=12:00:00 \
     --container-image=./containers/reconstruction.sqsh \
     --container-mounts=${PWD}:${PWD} --container-workdir=${PWD} \
     python3 scripts/reconstruction/reconstruct.py \
         --data_path data_sc/matching/raw --output data/reconstruction/run1 --resolution 2048
```

On `frida`, submit it as a batch job instead. Here `sbatch` does not take the
`--container-*` options, so the job runs the same `srun` inside its allocation:

```bash
mkdir -p slurm_logs
sbatch -p frida --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=12:00:00 -o slurm_logs/%j.out \
       --wrap "srun --container-image=${PWD}/containers/reconstruction.sqsh \
                    --container-mounts=${PWD}:${PWD} --container-workdir=${PWD} \
                    python3 scripts/reconstruction/reconstruct.py \
                        --data_path data_sc/matching/raw --output data/reconstruction/run1 --resolution 2048"
```

DSP-SIFT feature extraction runs on the CPU, so more `--cpus-per-task` speeds up
step 2. Densification and mesh refinement at full resolution can need tens of GB
of RAM.

The prebuilt `colmap/colmap:latest` image (used by `slurm/start-session_colmap.sh`)
has COLMAP with CUDA but no OpenMVS. It is also based on a CUDA *runtime* image
without cuDNN, so ALIKED/LightGlue may not run on the GPU there.
