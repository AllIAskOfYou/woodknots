#!/bin/bash
# Builds containers/reconstruction.sqsh with everything reconstruct.py needs. Run from the repo
# root on the login node:
#     bash scripts/reconstruction/build_container.sh
# Takes ~25 min with 32 CPUs; needs no GPU. Settings via env vars, e.g. CPUS=32 MEM=128G bash ...
set -euo pipefail

PARTITION=${PARTITION:-dev}
CPUS=${CPUS:-16}
MEM=${MEM:-64G}  # CUDA compilation needs ~3-4 GB per parallel job
TIME=${TIME:-08:00:00}
GPUS=${GPUS:-0}  # compiling needs no GPU; GPUS=1 only if you build with CUDA_ARCHS=native
BASE_IMAGE=${BASE_IMAGE:-nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04}
OUTPUT=$(realpath -m "${OUTPUT:-containers/reconstruction.sqsh}")
LOG="${OUTPUT%.sqsh}_build.log"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ -e "$OUTPUT" ]; then
    echo "$OUTPUT exists; delete it or set OUTPUT=... first"
    exit 1
fi
mkdir -p "$(dirname "$OUTPUT")"

echo "Building $OUTPUT from $BASE_IMAGE on partition $PARTITION ($CPUS CPUs, $MEM, $GPUS GPUs)"
echo "Full output: $LOG"
GRES=()
[ "$GPUS" -gt 0 ] && GRES=(--gres=gpu:"$GPUS")
srun -p "$PARTITION" "${GRES[@]}" --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
     --job-name=build-reconstruction \
     --container-image="$BASE_IMAGE" \
     --container-save="$OUTPUT" \
     --container-mounts="$HERE:/mnt/setup:ro" \
     --container-remap-root \
     bash /mnt/setup/install_tools.sh 2>&1 | tee "$LOG" && status=0 || status=${PIPESTATUS[0]}

if [ "$status" -ne 0 ]; then
    echo "Build failed (exit $status); see $LOG"
    rm -f "$OUTPUT"  # pyxis saves the image even after a failure
    exit "$status"
fi
echo
echo "Done: $OUTPUT"
echo "Run with (on frida: wrap it in sbatch, see INSTALL.md): srun -p dev --gres=gpu:1 --cpus-per-task=16 --mem=64G \\"
echo "    --container-image=$OUTPUT --container-mounts=\$PWD:\$PWD --container-workdir=\$PWD \\"
echo "    python3 scripts/reconstruction/reconstruct.py --data_path ... --output ... --resolution 2048"
