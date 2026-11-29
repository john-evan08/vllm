#!/bin/bash
# Submit only through scripts/submit_job.sh; all runtime scripts are snapshotted.
#SBATCH --job-name=nixl-proj-model
#SBATCH --partition=GAIA
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --time=08:00:00
set -euo pipefail
PROJ=${DCP_EXPERIMENT_ROOT:-${SLURM_SUBMIT_DIR:?}}
source "$PROJ/scripts/workspace_env.sh"
: "${IMAGE:?}" "${VLLM_SOURCE_COMMIT:?}" "${VLLM_SOURCE_SHA256:?}"
if [[ -n ${DSV3_IMAGE_HASH_FILE:-} ]]; then
  read -r CONTAINER_SHA256 recorded_image < "$DSV3_IMAGE_HASH_FILE"
  test "$recorded_image" = "$IMAGE"
  export CONTAINER_SHA256
fi
: "${CONTAINER_SHA256:?}"
: "${DSV3_STAGE:?}"
if [[ -n ${DSV3_REUSE_STAGED_JOB:-} ]]; then
  [[ $DSV3_REUSE_STAGED_JOB =~ ^[0-9]+$ ]]
  test "$DSV3_REUSE_STAGED_JOB" != "$SLURM_JOB_ID"
fi
case "$DSV3_STAGE" in
  qualify) ;;
  benchmark) : "${DSV3_QUALIFICATION:?}"; test -f "$DSV3_QUALIFICATION/validation.json" ;;
  *) exit 2 ;;
esac
: "${DSV3_DATA:?}" "${MOONCAKE_AUDIT:?}" "${MOONCAKE_AUDIT_SHA256:?}"
: "${MOONCAKE_PROBES:?}" "${MOONCAKE_PROBES_SHA256:?}" "${MOONCAKE_QUALIFICATION_DATA:?}"
: "${DSV3_REPOSITORY_EXTRAS:?}" "${DSV3_REPOSITORY_EXTRAS_SHA256:?}"
printf '%s  %s\n' "$DSV3_REPOSITORY_EXTRAS_SHA256" "$DSV3_REPOSITORY_EXTRAS/manifest.json" | sha256sum --check
ROOT=/mnt/lustre/jkarcenty/dcp_nixl
NAME="nixl-projection-model-$DSV3_STAGE-$SLURM_JOB_ID"
export OUTDIR="$ROOT/run_artifacts/$NAME"
RUNDIR="$PROJ/.runscripts/$SLURM_JOB_ID"
mkdir "$OUTDIR" "$RUNDIR"
ln -s "$OUTDIR" "$PROJ/results/$NAME"
cp "${NIXL_MODEL_HARNESS:?}/"* "$RUNDIR/"
(cd "$RUNDIR" && sha256sum --check harness.sha256) > "$OUTDIR/harness-verification.txt"
export DSV3_HARNESS_SHA256
DSV3_HARNESS_SHA256=$(sha256sum "$RUNDIR/harness.sha256" | cut -d' ' -f1)
cp "$RUNDIR/harness.sha256" "$OUTDIR/harness-sha256.txt"
printf 'job=%s\nstage=%s\nnodes=%s\nimage=%s\nimage_sha256=%s\nsource_commit=%s\nsource_sha256=%s\nharness_sha256=%s\ndata=%s\nqualification=%s\noutput=%s\n' \
  "$SLURM_JOB_ID" "$DSV3_STAGE" "$SLURM_JOB_NODELIST" "$IMAGE" "$CONTAINER_SHA256" \
  "$VLLM_SOURCE_COMMIT" "$VLLM_SOURCE_SHA256" "$DSV3_HARNESS_SHA256" "${DSV3_DATA:-none}" \
  "${DSV3_QUALIFICATION:-none}" "$OUTDIR" > "$RUNDIR/run-paths.txt"
printf 'reuse_staged_model_job=%s\n' "${DSV3_REUSE_STAGED_JOB:-none}" >> "$RUNDIR/run-paths.txt"
printf 'repository_extras_manifest_sha256=%s\n' "${DSV3_REPOSITORY_EXTRAS_SHA256:-none}" >> "$RUNDIR/run-paths.txt"
printf "overlay_sha256=%s\n" "$NIXL_OVERLAY_SHA256" >> "$RUNDIR/run-paths.txt"
cp "$RUNDIR/run-paths.txt" "$OUTDIR/provenance.txt"
printf '%s  %s\n' "$CONTAINER_SHA256" "$IMAGE" | sha256sum --check
if [[ $DSV3_STAGE != functional ]]; then
  test -f "$ROOT/preparation/20261111/model-verified.json"
  test -f "$DSV3_DATA/manifest.json"
fi
export SCRATCH="/raid/users/$USER/dcp_nixl/$SLURM_JOB_ID"
export MODEL_MANIFEST="$ROOT/preparation/20261111/model-verified.json"
export DSV3_ROOT="$ROOT" DSV3_SOURCE_IMAGE="$IMAGE"
env -u TMPDIR srun --kill-on-bad-exit=1 bash -c '
  set -euo pipefail
  previous=""
  if [[ -n ${DSV3_REUSE_STAGED_JOB:-} ]]; then
    previous="/raid/users/$USER/dcp_nixl/$DSV3_REUSE_STAGED_JOB/hf_cache/hub"
  fi
  available=$(df -B1 --output=avail /raid | tail -n 1)
  if [[ $DSV3_STAGE == functional || -d $previous ]]; then test "$available" -ge 107374182400
  else test "$available" -ge 858993459200; fi
  mkdir -p "$SCRATCH/ctmp" "$SCRATCH/tmp" "$SCRATCH/image" "$SCRATCH/hf_cache" \
           "$SCRATCH/enroot/tmp" "$SCRATCH/enroot/data" "$SCRATCH/enroot/cache"
  if [[ $DSV3_STAGE != functional ]]; then
    if [[ -d $previous ]]; then
      # Both jobs retain independent directory entries for the immutable blobs.
      # The container mounts them read-only and rehashes all files below.
      cp -al "$previous" "$SCRATCH/hf_cache/"
      printf "mode=reused_hardlinks\nsource=%s\n" "$previous" > "$OUTDIR/model-staging-node$SLURM_PROCID.txt"
    else
      cp -a "$DSV3_ROOT/hf_cache/hub" "$SCRATCH/hf_cache/"
      printf "mode=fresh_copy\nsource=%s\n" "$DSV3_ROOT/hf_cache/hub" > "$OUTDIR/model-staging-node$SLURM_PROCID.txt"
    fi
    if [[ $DSV3_STAGE == benchmark || $DSV3_STAGE == qualify ]]; then
      # Complete the AIperf repository cache in the new job directory.
      # Existing immutable runtime files and previous jobs remain untouched.
      snapshot="$SCRATCH/hf_cache/hub/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb"
      for entry in .gitattributes figures inference; do
        cp -an "$DSV3_REPOSITORY_EXTRAS/$entry" "$snapshot/"
      done
    fi
  fi
  cp "$DSV3_SOURCE_IMAGE" "$SCRATCH/image/runtime.sqsh"
  printf "%s  %s\n" "$CONTAINER_SHA256" "$SCRATCH/image/runtime.sqsh" | sha256sum --check
  df -h /raid > "$OUTDIR/storage-node$SLURM_PROCID.txt"
  hostname > "$OUTDIR/hostname-node$SLURM_PROCID.txt"
'
export TMPDIR="$SCRATCH/tmp" ENROOT_TEMP_PATH="$SCRATCH/enroot/tmp"
export ENROOT_DATA_PATH="$SCRATCH/enroot/data" ENROOT_CACHE_PATH="$SCRATCH/enroot/cache"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((20000 + SLURM_JOB_ID % 15000))
DSV3_HTTP_PORT=$((40000 + SLURM_JOB_ID % 15000))
export MASTER_ADDR MASTER_PORT DSV3_HTTP_PORT
export NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
srun --kill-on-bad-exit=1 --container-image="$SCRATCH/image/runtime.sqsh" \
  --no-container-mount-home \
  --container-mounts="$PROJ:/work,$ROOT:$ROOT,$SCRATCH/hf_cache:/hf_cache:ro,$SCRATCH/ctmp:/ctmp,$TMPDIR:$TMPDIR,/dev/infiniband:/dev/infiniband" \
  --container-workdir=/opt/dcp/vllm \
  bash "/work/.runscripts/$SLURM_JOB_ID/nixl_projection_model_inner.sh" \
  "/work/.runscripts/$SLURM_JOB_ID" "$OUTDIR"
touch "$OUTDIR/job-complete"
