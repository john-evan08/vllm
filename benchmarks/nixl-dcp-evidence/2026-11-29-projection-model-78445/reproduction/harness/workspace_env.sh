#!/bin/bash
# Host-side paths only. Containers continue to see this checkout at /work.
# Source from the actual checkout, never discover a repo using the caller's cwd.
_DCP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return 1
if [ -n "${DCP_EXPERIMENT_ROOT:-}" ] &&
   [ "$(realpath -m -- "$DCP_EXPERIMENT_ROOT")" != "$_DCP_ROOT" ]; then
  echo "FATAL: DCP_EXPERIMENT_ROOT belongs to another checkout: $DCP_EXPERIMENT_ROOT" >&2
  echo "Open a fresh shell or unset DCP_EXPERIMENT_ROOT before switching workspaces." >&2
  return 1
fi
export DCP_EXPERIMENT_ROOT=$_DCP_ROOT
PROJ=$_DCP_ROOT
# Explicit overrides are supported; defaults stay in the current workspace.
export DCP_VLLM_SRC=${DCP_VLLM_SRC:-$(realpath -m -- "$PROJ/../vllm")}
export DCP_BUILD_ROOT=${DCP_BUILD_ROOT:-$(realpath -m -- "$PROJ/../build")}
unset _DCP_ROOT
