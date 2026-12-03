#!/bin/bash
#SBATCH --job-name=litkit_resume
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --output=litkit_resume_%j.out
#SBATCH --error=litkit_resume_%j.err
#SBATCH --export=NONE

# ============================================================================
# Resume script: Ingest remaining embedding segments after a timeout/failure
# 
# Use this when:
#   - A multi-node build timed out during segment ingestion
#   - The DB merge completed but segment files remain
#   - validate_build.sh shows "unconsumed segment files"
#
# This script:
#   1. Reads the producer shard count and checks for remaining segments
#   2. Writes the producer completion markers (producer_N.done) that are missing,
#      for example after a producer crashed, for the shards you confirm. Without
#      confirmation it lists what each such shard left and stops, so no shard is
#      dropped without a decision.
#   3. Runs the consumer, which still waits for every running producer to exit
#
# Arguments (passed through sbatch, which this script's --export=NONE allows):
#   num_shards=N                the producer shard count the job ran (required;
#                               for vector_build_multi.sbatch, nodes minus one)
#   confirm=1,2 | confirm=all   resume these shards without their markers
#   e.g. sbatch vector_resume_consumer.sbatch num_shards=3 confirm=1,2
# ============================================================================

set -euo pipefail

CONFIRM=""
GIVEN_SHARDS=""
for arg in "$@"; do
    case "$arg" in
        confirm=*) CONFIRM="${arg#confirm=}" ;;
        num_shards=*) GIVEN_SHARDS="${arg#num_shards=}" ;;
        *)
            echo "[resume] ERROR: unknown argument '$arg'; use confirm=1,2 (or all) and num_shards=N" >&2
            exit 1
            ;;
    esac
done

# Load Charliecloud
module purge
module load charliecloud/0.42 2>/dev/null || true

# Find arch-correct ch-run
want_arch="$(uname -m)"
CHRUN=""
for p in \
  "/opt/site/aarch64/rhel8/charliecloud/0.42/bin/ch-run" \
  "/opt/site/centos8/${want_arch}/charliecloud/0.42/bin/ch-run" \
  "$(command -v ch-run 2>/dev/null || true)"
do
  if [[ -x "$p" ]] && file -L "$p" 2>/dev/null | grep -qi "$want_arch"; then
    CHRUN="$p"
    break
  fi
done
[[ -n "$CHRUN" ]] || { echo "FATAL: no arch-correct ch-run found" >&2; exit 2; }
echo "[resume] Using ch-run: $CHRUN"

# Paths (same as vector_build_multi.sbatch; CUSTOMIZE FOR YOUR CLUSTER)
export LITKIT_REPO="${LITKIT_REPO:-/path/to/litkit}"
export LITKIT_WORKSPACE="${LITKIT_WORKSPACE:-${LITKIT_REPO}/workspace}"
export IMG="${LITKIT_REPO}/sqfs/litkit-v0.3.36-aarch64-lean.sqfs"
export CDI_SPEC_DIR="/path/to/cdi-v100"
export CUDA_BASE="/path/to/cuda-12.5-host/cuda-12.5"
export CUDA_LIBA="${CUDA_BASE}/targets/sbsa-linux/lib"
export CUDA_LIBB="${CUDA_BASE}/lib64"
export HF_HOST="/path/to/hf_cache_persist"
export CORPUS_DIR="${CORPUS_DIR:-/path/to/PMC-OA}"

SEG_DIR="${LITKIT_WORKSPACE}/emb_segments"

# Debug mode for parallelism verification (set to 0 for quiet production runs)
export LITKIT_DEBUG="${LITKIT_DEBUG:-1}"

# Include committed transfers that the consumer can finish publishing under lock.
discovery="${LITKIT_REPO}/src/litkit/segments/discovery.py"
n_shards=$(python3 "$discovery" resume "$SEG_DIR")

if [[ "$n_shards" -eq 0 ]]; then
    echo "[resume] No shard databases, committed transfers or finalized segments to consume."
    echo "[resume] Run ./validate_build.sh to check status."
    exit 0
fi

# The consumer waits for producer_0.done ... producer_<N-1>.done. A producer that
# crashed, or whose marker was removed, never writes one, and the consumer would
# poll for 10 hours (#40). A shard without a marker is resumed only when the
# operator confirms it (confirm=1,2 or confirm=all): the consumer would then
# index only what that producer published, and leftover files can't tell this
# job's output from an earlier build's. Otherwise the script lists what each such
# shard left and stops. The operator also gives the shard count (num_shards=):
# a count guessed from files misses a producer that crashed before writing
# anything, and build_meta.json may be left from an earlier job. Writing the markers is safe while a producer is still
# running: the consumer merges nothing until every producer that took its shard
# lock has exited. The consumer removes the markers when it finishes.
# Earlier versions of this script wrote .shard_NN_complete files, which the
# consumer never read.
plan=$(python3 "$discovery" plan -- "$SEG_DIR" "$n_shards" "$CONFIRM" "$GIVEN_SHARDS")
{ read -r n_shards; read -r resumed || true; } <<< "$plan"

echo "[resume] Resuming $n_shards producer shard(s)"

mkdir -p "$SEG_DIR"
rm -f "$SEG_DIR"/.shard_*_complete
for i in $resumed; do
    marker="$SEG_DIR/producer_${i}.done"
    printf 'shard_id=%d\nresumed=1\n' "$i" > "$marker"
    echo "[resume] Wrote $marker (confirmed)"
done

### ----- CLEAN STALE WRITER GUARD (SLURM RESTART SAFE) ------------------------
# If a prior job crashed on a different node, the guard file may persist.
# Cross-host auto-eviction is disabled for safety (we can't verify remote PID).
# This unconditional cleanup is safe BECAUSE:
#   1. This runs at job START (no concurrent writer for this workspace)
#   2. Any prior writer is dead (SLURM guarantees our allocation is exclusive)
# WARNING: Do NOT add this mid-job or if running concurrent writers.
rm -f "${LITKIT_WORKSPACE}/sqlite/faiss_writer.guard" 2>/dev/null || true

echo ""
echo "=== Resume Consumer Starting ==="
echo "Shards: $n_shards"
echo "Workspace: $LITKIT_WORKSPACE"
echo "================================"
echo ""

# Run the consumer
"$CHRUN" \
    --unset-env='*' \
    --set-env=HOME=/root \
    --cdi-dirs="$CDI_SPEC_DIR" \
    --cdi=nvidia.com/gpu=all \
    --bind "$CUDA_LIBA:$CUDA_LIBA" \
    --bind "$CUDA_LIBB:$CUDA_LIBB" \
    --bind "${CORPUS_DIR}:${CORPUS_DIR}" \
    --bind "${LITKIT_WORKSPACE}:/workspace" \
    --bind "$HF_HOST:/app/hf_cache" \
    --set-env="LD_LIBRARY_PATH=$CUDA_LIBA:$CUDA_LIBB" \
    --set-env="PATH=/root/.local/share/uv/tools/litkit/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    --set-env="LITKIT_WORKSPACE=/workspace" \
    --set-env="HF_HOME=/app/hf_cache" \
    --set-env="TRANSFORMERS_USE_SAFE_TENSORS=1" \
    --set-env="LITKIT_SQLITE_BUSY_TIMEOUT_MS=300000" \
    --set-env="LITKIT_SAVE_EVERY_SEC=300" \
    --set-env="LITKIT_DEBUG=${LITKIT_DEBUG}" \
    "$IMG" -- \
    litkit \
        --faiss-writer \
        --consume-only \
        --tar-manifest "/workspace/medium_test.manifest" \
        --embed-outdir "/workspace/emb_segments" \
        --papers-index hnsw \
        --chunks-index flat \
        --num-shards "$n_shards"

echo ""
echo "=== Resume Complete ==="
echo "Run: ./validate_build.sh"
