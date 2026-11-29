"""Continue this authorized study after chat interruption; stop on failed gates."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from prepare_nixl_projection_subset import forecast, freeze

ROOT = Path("/mnt/lustre/jkarcenty/dcp_nixl")
WORK = Path("/auto/swgwork1/jkarcenty/projects/dcp_opti/nixl/dcp_experiments")
PREP = ROOT / "preparation/full-benchmark-20261125"
ANALYSIS = ROOT / "tools/analysis-20261111/.venv/bin/python"
UV = WORK.parent / "build/bin/uv"
SOURCE = "f0311094893c3bdee51d3bb74b3d23459a78c0db"


def read(path):
    return json.loads(path.read_text())


def fixed_dataset(path, durations):
    """Verify an already selected workload; never resample after a retry."""
    manifest = read(path / "manifest.json")
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest
    raw = (path / "trace.jsonl").read_bytes()
    audit = read(path / "rendered-prompts.json")
    assert audit["passed"]
    assert audit["trace_sha256"] == manifest["source_trace_sha256"]
    assert audit["trace_sha256"] == hashlib.sha256(raw).hexdigest()
    count = manifest["requests"]
    assert len(audit["records"]) == count
    lines = raw.splitlines(keepends=True)
    assert (path / "selected-trace.jsonl").read_bytes() == b"".join(lines[:count])
    rows = [json.loads(line) for line in lines]
    assert len(rows) == manifest["source_requests"] >= count
    return manifest, forecast(rows, durations, count)


def status(path, phase, **details):
    value = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": phase,
        **details,
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps(value), flush=True)


def faults(root):
    for path in root.glob("telemetry-node*.csv"):
        with path.open() as source:
            for row in csv.reader(source):
                try:
                    if len(row) == 7 and int(row[5].strip(), 16) & 0xC8:
                        return {"kind": "hardware", "file": str(path), "row": row}
                except ValueError:
                    pass
    pattern = re.compile(
        r"Capturing CUDA graphs|Compiling.*graph|torch\.compile takes|Dynamo bytecode transform|JIT compilation|Building JIT module|Triton autotuning"
    )
    for manifest in root.glob("*/c*/measurement_manifest.json"):
        meta = read(manifest)
        done = manifest.parent / "completed.json"
        ends = read(done)["server_log_end_offsets"] if done.exists() else {}
        for name, start in meta["server_log_begin_offsets"].items():
            path = manifest.parent.parent / name
            end = ends.get(name, path.stat().st_size)
            with path.open("rb") as source:
                source.seek(start)
                text = source.read(end - start).decode(errors="replace")
            match = pattern.search(text)
            if match:
                return {
                    "kind": "compilation_during_measurement",
                    "file": str(path),
                    "cell": str(manifest.parent),
                    "match": match.group(),
                    "context": text[max(0, match.start() - 100) : match.end() + 200],
                }
    return None


def wait_job(job, stage, status_path):
    root = ROOT / f"run_artifacts/nixl-projection-model-{stage}-{job}"
    while True:
        fault = faults(root)
        if fault:
            proof = dict(
                line.split("=", 1)
                for line in (root / "provenance.txt").read_text().splitlines()
            )
            assert proof["job"] == str(job) and proof["source_commit"] == SOURCE
            assert proof["harness_sha256"] == "6f50aaf1661c867b1376f24b57cd7879bf592da81878d044faa5930d6a7636c2"
            (root / "controller-rejection.json").write_text(
                json.dumps(fault, indent=2) + "\n"
            )
            status(status_path, "own_job_gate_failed_cancelling", job=job, fault=fault)
            subprocess.run(["scancel", str(job)], check=True)
            raise RuntimeError("Own job failed an agreed gate; diagnose before retry")
        state = subprocess.check_output(
            [
                "sacct",
                "-X",
                "-j",
                str(job),
                "-n",
                "-P",
                "--format=State,ExitCode,ElapsedRaw",
            ],
            text=True,
            timeout=30,
        ).strip()
        status(
            status_path,
            stage,
            job=job,
            slurm=state,
            completed_cells=len(list(root.glob("*/c*/completed.json"))),
        )
        if state.startswith("COMPLETED|0:0|"):
            assert (root / "job-complete").exists()
            for rank in (0, 1):
                assert read(root / f"preflight-node{rank}.json")["passed"]
                assert read(root / f"sustained-health-node{rank}.json")["passed"]
            return root, int(state.split("|")[2])
        if state.split("|")[0].split(" ")[0] in {
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "PREEMPTED",
        }:
            raise RuntimeError(
                f"Job {job} ended {state}; preserve evidence and diagnose"
            )
        time.sleep(42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification-job", type=int, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--run-label", default="")
    parser.add_argument("--nodes", default="dgx-gaia-35,dgx-gaia-44")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z0-9-]*", args.run_label)
    assert re.fullmatch(r"dgx-gaia-\d+,dgx-gaia-\d+", args.nodes)
    assert len(set(args.nodes.split(","))) == 2
    suffix = f"-{args.run_label}" if args.run_label else ""
    prefix = PREP / f"follow-{args.qualification_job}{suffix}"
    lock = prefix.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = prefix.with_suffix(".json")
    try:
        qualified, elapsed = wait_job(args.qualification_job, "qualify", status_path)
        assert read(qualified / "shared/validation.json")["passed"]
        assert {
            (qualified / f"hostname-node{rank}.txt").read_text().strip()
            for rank in (0, 1)
        } == set(args.nodes.split(","))
        durations = {}
        for policy in ("nccl", "before", "after"):
            durations[policy] = {}
            for c in (16, 64):
                point = qualified / f"pilot-{policy}/c{c}"
                done = read(point / "completed.json")
                assert done["passed"] and done["pilot"] and done["requests"] == 128
                usage = read(point / "kv_usage.json")
                durations[policy][str(c)] = (
                    usage["request_end_ns"] - usage["request_start_ns"]
                ) / 1e9
        if args.dataset is not None:
            data = args.dataset
            manifest, forecast_seconds = fixed_dataset(data, durations)
        else:
            data = (
                ROOT
                / f"datasets/deepseek-v3-projection-prefix-{args.qualification_job}"
            )
            manifest = freeze(
                ROOT / "datasets/deepseek-v3-mooncake-v1-20261115",
                ROOT / "preparation/20261115-mooncake-v1/rendered-prompts.json",
                data,
                durations,
                # Six hours for starts/contingency, two for analysis, one for rounding.
                budget_hours=min(36, 48 - elapsed / 3600 - 9),
            )
            forecast_seconds = manifest["forecast_seconds"]
        # Include fresh server starts + contingency, leave two hours for analysis.
        hours = math.ceil(forecast_seconds / 3600 + 6)
        if elapsed / 3600 + hours + 2 > 48:
            raise RuntimeError(
                "Conservative total exceeds48h; discuss before expanding budget"
            )
        audit = data / "rendered-prompts.json"
        digest = hashlib.sha256(audit.read_bytes()).hexdigest()
        status(
            status_path,
            "pilot_passed_subset_frozen",
            qualification=args.qualification_job,
            requests=manifest["requests"],
            forecast_hours=forecast_seconds / 3600,
            main_walltime_hours=hours,
            dataset=str(data),
            nodes=args.nodes,
        )
        guard = prefix.with_suffix(".submission-started.json")
        with guard.open("x") as stream:
            json.dump(
                {
                    "qualification": args.qualification_job,
                    "hours": hours,
                    "dataset": str(data),
                },
                stream,
                indent=2,
            )
        command = """set -euo pipefail
cd /auto/swgwork1/jkarcenty/projects/dcp_opti/nixl/dcp_experiments
source configs/nixl-20261119-projection-model.env
export DSV3_STAGE=benchmark DSV3_REUSE_STAGED_JOB="$1"
export DSV3_QUALIFICATION="$2" DSV3_DATA="$3" MOONCAKE_AUDIT="$3/rendered-prompts.json"
export MOONCAKE_AUDIT_SHA256="$4"
export NIXL_MODEL_HARNESS="$6"
bash scripts/submit_job.sh sbatch_nixl_projection_model.sh --nodelist="$7" --exclusive --time="$5:00:00" --export=ALL
"""
        result = subprocess.check_output(
            [
                "bash",
                "-c",
                command,
                "projection-controller",
                str(args.qualification_job),
                str(qualified / "shared"),
                str(data),
                digest,
                str(hours),
                str(args.harness),
                args.nodes,
            ],
            text=True,
            timeout=60,
        )
        prefix.with_suffix(".submission.txt").write_text(result)
        match = re.fullmatch(r"Submitted batch job (\d+)\s*", result)
        assert match, result
        job = int(match[1])
        status(
            status_path,
            "benchmark_submitted",
            job=job,
            qualification=args.qualification_job,
            dataset=str(data),
            walltime_hours=hours,
        )
        measured, _ = wait_job(job, "benchmark", status_path)
        output = ROOT / f"figures/nixl-projection-model-{job}"
        environment = {
            **os.environ,
            "PYTHONPATH": str(args.snapshot),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with prefix.with_suffix(".analysis.log").open("x") as log:
            subprocess.run(
                [
                    str(UV),
                    "run",
                    "--no-project",
                    "--python",
                    str(ANALYSIS),
                    str(ANALYSIS),
                    "-B",
                    str(args.snapshot / "plot_nixl_projection_model.py"),
                    "--run",
                    str(measured),
                    "--audit",
                    str(audit),
                    "--output",
                    str(output),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        status(
            status_path,
            "results_ready_for_policy_discussion",
            job=job,
            figures=str(output),
            qualification=args.qualification_job,
            dataset=str(data),
        )
    except Exception as error:
        status(
            status_path,
            "failed_needs_diagnosis",
            error=repr(error),
            qualification=args.qualification_job,
        )
        raise


if __name__ == "__main__":
    main()
