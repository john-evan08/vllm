#!/bin/bash
set -euo pipefail
RUNDIR=${1:?}; OUTDIR=${2:?}
export VIRTUAL_ENV=/opt/dcp/.venv
export PATH="$VIRTUAL_ENV/bin:/opt/dcp/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$RUNDIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
unset NIXL_HOME UCX_HOME NIXL_PLUGIN_DIR UCX_MODULE_DIR
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64
export TMPDIR=/ctmp/tmp HF_MODULES_CACHE=/ctmp/hf_modules
export XDG_CACHE_HOME=/ctmp/cache CUDA_CACHE_PATH=/ctmp/cuda-cache
export AIPERF_DATASET_MMAP_CACHE_DIR=/ctmp/aiperf-dataset-cache
export HF_HOME=/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export VLLM_USE_DIRECT_DCP_A2A=0 VLLM_USE_DIRECT_DCP_Q_GATHER=0 VLLM_USE_DIRECT_DCP_KV_GATHER=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_SERVER_DEV_MODE=1 VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT=300
export NCCL_NET=IB NCCL_DEBUG=INFO UCX_LOG_LEVEL=info
[[ ${DSV3_STAGE:?} == benchmark ]]
rank=${SLURM_PROCID:?}
MODEL=/hf_cache/hub/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb
CONFIG="$RUNDIR/nixl-projection-model.json"
export VLLM_HOST_IP
VLLM_HOST_IP=$(.venv/bin/python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')
mkdir -p "$TMPDIR" "$HF_MODULES_CACHE"
test "$(cat /opt/dcp/vllm-source-commit)" = "$VLLM_SOURCE_COMMIT"
test "$(cat /opt/dcp/vllm-source-sha256)" = "$VLLM_SOURCE_SHA256"
test "$(cat /opt/dcp/vllm-native-source-sha256)" = d2c1689feea7ed573a0ed5c19c9205d165be5c04049bb0e17f65ff8c0e7bbbde
printf '%s  %s\n' "$NIXL_OVERLAY_SHA256" "$RUNDIR/overlay.tar" | sha256sum --check
tar -xf "$RUNDIR/overlay.tar" -C /opt/dcp/vllm
(cd /opt/dcp/vllm && sha256sum --check "$RUNDIR/overlay-files.sha256") > "$OUTDIR/overlay-verify-node$rank.txt"
if [[ $DSV3_STAGE != functional ]]; then
.venv/bin/python -B - "$MODEL_MANIFEST" "$MODEL" "$OUTDIR/model-verified-node$rank.json" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,sys
from pathlib import Path
manifest=json.loads(Path(sys.argv[1]).read_text())
root=Path(sys.argv[2])
assert root.name == manifest['revision']
def verify(row):
    path=root/row['path']
    assert path.stat().st_size==row['size'],path
    with path.open('rb') as source:
        digest=hashlib.file_digest(source,'sha256').hexdigest()
    assert digest==row['sha256'],path
    return {'path':row['path'],'sha256':digest}
with ThreadPoolExecutor(max_workers=4) as pool:
    records=list(pool.map(verify,manifest['files']))
Path(sys.argv[3]).write_text(json.dumps({'passed':True,'revision':manifest['revision'],'files':records},indent=2)+'\n')
PY
fi
if [[ $DSV3_STAGE == benchmark || $DSV3_STAGE == qualify ]]; then
.venv/bin/python -B - "$DSV3_REPOSITORY_EXTRAS/manifest.json" "$MODEL" "$OUTDIR/repository-extras-verified-node$rank.json" <<'PY'
import hashlib,json,os,sys
from pathlib import Path
path=Path(sys.argv[1]); raw=path.read_bytes()
assert hashlib.sha256(raw).hexdigest()==os.environ['DSV3_REPOSITORY_EXTRAS_SHA256']
manifest=json.loads(raw); root=Path(sys.argv[2])
assert manifest['repository']=='deepseek-ai/DeepSeek-V3' and manifest['revision']==root.name
assert len(manifest['files'])==12
for row in manifest['files']:
    relative=Path(row['path'])
    assert not relative.is_absolute() and '..' not in relative.parts
    assert row['path']=='.gitattributes' or relative.parts[0] in ('figures','inference')
    data=(root/relative).read_bytes()
    assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']
Path(sys.argv[3]).write_text(json.dumps({'passed':True,'manifest_sha256':hashlib.sha256(raw).hexdigest(),**manifest},indent=2)+'\n')
PY
fi
nvidia-smi -q > "$OUTDIR/nvidia-smi-node$rank.txt"
nvidia-smi topo -m > "$OUTDIR/topology-node$rank.txt"
/opt/ucx/bin/ucx_info -d > "$OUTDIR/ucx-devices-node$rank.txt"
if command -v ibv_devinfo >/dev/null; then ibv_devinfo > "$OUTDIR/ibv-devinfo-node$rank.txt"; fi
if command -v ibstat >/dev/null; then ibstat > "$OUTDIR/ibstat-node$rank.txt"; fi
.venv/bin/python -B - "$OUTDIR/nic-sysfs-node$rank.json" <<'PY'
import json,sys
from pathlib import Path
records=[]
for nic in sorted(Path('/sys/class/infiniband').iterdir()):
    ports=[]
    for port in sorted((nic/'ports').iterdir()):
        values={p:(port/p).read_text().strip() for p in ('state','phys_state','rate','link_layer')}
        ports.append({'port':port.name,**values})
    records.append({'device':nic.name,'firmware':(nic/'fw_ver').read_text().strip(),
                    'pci_device':str((nic/'device').resolve()),'ports':ports})
assert any('ACTIVE' in p['state'] for n in records for p in n['ports'])
Path(sys.argv[1]).write_text(json.dumps(records,indent=2)+'\n')
PY
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,clocks.sm,utilization.gpu,clocks_throttle_reasons.active,power.draw \
  --format=csv --loop=10 --filename="$OUTDIR/telemetry-node$rank.csv" &
sampler=$!; server=""
stop_server() {
  if [[ -n $server ]]; then
    kill -TERM -- "-$server" 2>/dev/null || true
    for _ in $(seq 1 60); do
      if ! kill -0 "$server" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -KILL -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
  fi
}
stop_sampler() {
  if [[ -n $sampler ]]; then
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    sampler=""
  fi
}
cleanup() { stop_server; stop_sampler; }
trap cleanup EXIT
finish_health() {
  stop_sampler
  .venv/bin/python -B "$RUNDIR/check_model_pilot_health.py" \
    "$OUTDIR/telemetry-node$rank.csv" "$OUTDIR/sustained-health-node$rank.json" \
    > "$OUTDIR/sustained-health-node$rank.log" 2>&1
}
barrier() {
  local prefix=$1 limit=${2:-300} deadline=$((SECONDS + ${2:-300}))
  touch "$prefix-node$rank"
  until [[ -f $prefix-node0 && -f $prefix-node1 ]]; do
    if [[ $SECONDS -ge $deadline ]]; then echo "Barrier timed out: $prefix" >&2; return 1; fi
    sleep 1
  done
}
.venv/bin/python -B - "$OUTDIR/preflight-node$rank.json" <<'PYDEV'
import json,sys,torch
from pathlib import Path
names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert len(names)==8 and all(n=='NVIDIA H100 80GB HBM3' for n in names), names
Path(sys.argv[1]).write_text(json.dumps({'passed':True,'devices':names,'scope':'device enumeration; no synthetic thermal admission gate'},indent=2)+'\n')
PYDEV
barrier "$OUTDIR/health-passed" 1800
if [[ $rank == 0 ]]; then
  uv venv --python "$VIRTUAL_ENV/bin/python" /ctmp/aiperf-venv
  uv pip install --python /ctmp/aiperf-venv/bin/python --require-hashes \
    -r "$RUNDIR/aiperf-0.12.0-py312.lock" > "$OUTDIR/aiperf-install.log" 2>&1
  uv pip freeze --python /ctmp/aiperf-venv/bin/python > "$OUTDIR/aiperf-packages.txt"
  /ctmp/aiperf-venv/bin/python -B - "$MODEL" > "$OUTDIR/aiperf-preflight.json" <<'PY'
import importlib.metadata,json,sys
from pathlib import Path
from aiperf.common.environment import Environment
from aiperf.common.tokenizer import Tokenizer
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
repo='deepseek-ai/DeepSeek-V3'; revision='e815299b0bcbac849fa540c768ef21845365c9eb'
assert importlib.metadata.version('aiperf')=='0.12.0'
# AIperf's resolver requires a complete repository snapshot, including
# ancillary files. Runtime and supplementary files were verified separately.
snapshot=snapshot_download(repo,revision=revision,local_files_only=True)
assert Path(snapshot)==Path(sys.argv[1])
a=Tokenizer.from_pretrained(repo,revision=revision)
b=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
assert a.encode('DCP benchmark tokenizer preflight')==b.encode('DCP benchmark tokenizer preflight',add_special_tokens=False)
assert Environment.DATASET.MMAP_CACHE_DIR==Path('/ctmp/aiperf-dataset-cache')
print(json.dumps({'aiperf':'0.12.0','tokenizer':repo,'revision':revision,'passed':True}))
PY
fi
barrier "$OUTDIR/prepared" 1800
.venv/bin/python -B "$RUNDIR/nixl_mooncake.py" server-args --config "$CONFIG" > "/ctmp/server-args-$rank.bin"
mapfile -d '' -t base_args < "/ctmp/server-args-$rank.bin"
run_pass() {
  local action=$1 backend=$2 repetition=$3 index=$4 directory=$5 qualification=${6:-}
  export VLLM_USE_NIXL_DCP_A2A=0
  if [[ $backend != nccl ]]; then export VLLM_USE_NIXL_DCP_A2A=1; fi
  export DCP_EXPERIMENT_POLICY="$backend"
  # Separate equally cold JIT caches for each backend/pass. Startup and one
  # matching warmup wave are excluded from every measurement cell.
  export VLLM_CACHE_ROOT="/ctmp/cache-$index/vllm" TRITON_CACHE_DIR="/ctmp/cache-$index/triton"
  export FLASHINFER_WORKSPACE_BASE="/ctmp/cache-$index/flashinfer"
  mkdir -p "$directory"
  extension=nixl_projection_model_worker.ProjectionWorkerExtension
  args=(serve "$MODEL" --served-model-name deepseek-v3 "${base_args[@]}"
        --node-rank "$rank" --master-addr "$MASTER_ADDR" --master-port "$((MASTER_PORT + 20 + index))"
        --worker-extension-cls "$extension")
  if [[ $action == pilot || $action == benchmark ]]; then
    mkdir -p "$directory/watchdog-node$rank"
    args+=(--watchdog-config "{\"timeout\":30,\"check_interval\":5,\"dump_dir\":\"$directory/watchdog-node$rank\"}")
  fi
  if [[ $action == qualify ]]; then
    mkdir -p "$directory/traces"
    args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$directory/traces\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":true}")
  fi
  if [[ $rank == 0 ]]; then args+=(--host 127.0.0.1 --port "$DSV3_HTTP_PORT"); else args+=(--headless); fi
  test ! -e "$directory/server-rank$rank.log"
  printf '%q ' .venv/bin/vllm "${args[@]}" > "$directory/command-rank$rank.txt"
  setsid .venv/bin/vllm "${args[@]}" > "$directory/server-rank$rank.log" 2>&1 &
  server=$!
  if [[ $rank == 0 ]]; then
    extra=()
    if [[ -n $qualification ]]; then extra+=(--qualification "$qualification"); fi
    .venv/bin/python -B "$RUNDIR/nixl_projection_model.py" "$action" --config "$CONFIG" \
      --directory "$directory" --policy "$backend" --repetition "$repetition" \
      --data "$DSV3_DATA" --url "http://127.0.0.1:$DSV3_HTTP_PORT" --server-pid "$server" \
      --timeout "${DSV3_REQUEST_TIMEOUT:-14400}" "${extra[@]}" > "$directory/client.log" 2>&1
    touch "$directory/client-done"
  else
    until [[ -f $directory/client-done ]]; do
      if ! kill -0 "$server" 2>/dev/null; then
        tail -n 60 "$directory/server-rank$rank.log" >&2
        return 1
      fi
      sleep 2
    done
  fi
  stop_server
  barrier "$directory/stopped" 300
}
if [[ $DSV3_STAGE == qualify ]]; then
  run_pass qualify qualify 0 0 "$OUTDIR/shared"
  barrier "$OUTDIR/model-qualified" 1200
  run_pass pilot nccl 0 1 "$OUTDIR/pilot-nccl" "$OUTDIR/shared"
  run_pass pilot before 0 2 "$OUTDIR/pilot-before" "$OUTDIR/shared"
  run_pass pilot after 0 3 "$OUTDIR/pilot-after" "$OUTDIR/shared"
  run_pass pilot nccl 2 4 "$OUTDIR/pilot-nccl-repeat2" "$OUTDIR/shared"
else
  run_pass benchmark nccl 1 0 "$OUTDIR/repeat1-nccl" "$DSV3_QUALIFICATION"
  run_pass benchmark before 1 1 "$OUTDIR/repeat1-before" "$DSV3_QUALIFICATION"
  run_pass benchmark after 1 2 "$OUTDIR/repeat1-after" "$DSV3_QUALIFICATION"
  run_pass benchmark after 2 3 "$OUTDIR/repeat2-after" "$DSV3_QUALIFICATION"
  run_pass benchmark before 2 4 "$OUTDIR/repeat2-before" "$DSV3_QUALIFICATION"
  run_pass benchmark nccl 2 5 "$OUTDIR/repeat2-nccl" "$DSV3_QUALIFICATION"
fi
finish_health
