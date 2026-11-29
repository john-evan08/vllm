#!/bin/bash
# Usage: bash scripts/submit_job.sh sbatch_<task>.sh [sbatch options...]
# Unlike a batch script's BASH_SOURCE (Slurm spool), this path is the checkout.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/workspace_env.sh"
SCRIPT=${1:?Expected an sbatch_<task>.sh filename}
shift
case "$SCRIPT" in
  */*|*[!A-Za-z0-9_.-]*) echo "FATAL: pass a batch filename, not a path" >&2; exit 1 ;;
  sbatch_*.sh) ;;
  *) echo "FATAL: expected sbatch_<task>.sh" >&2; exit 1 ;;
esac
test -f "$PROJ/scripts/$SCRIPT"
# --chdir and the absolute output path are intentionally controlled here.
# ALL keeps the explicit root exported by workspace_env.sh and caller controls.
command=(sbatch "$@" --chdir="$PROJ" --output="$PROJ/logs/%x_%j.log"
         "$PROJ/scripts/$SCRIPT")
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
mkdir -p "$PROJ/logs" "$PROJ/results" "$PROJ/.runscripts"
cd "$PROJ"
exec "${command[@]}"
