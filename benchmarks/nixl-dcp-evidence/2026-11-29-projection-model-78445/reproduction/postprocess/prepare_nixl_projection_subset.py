"""Size and freeze one byte-preserving Mooncake prefix after the model pilot."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def distribution(rows):
    counts = {}
    seen = set()
    reused, blocks = 0, 0
    for row in rows:
        for value in row["hash_ids"]:
            reused += value in seen
            blocks += 1
            seen.add(value)
    for key in ("input_length", "output_length"):
        values = sorted(r[key] for r in rows)
        counts[key] = {
            "sum": sum(values),
            "median": statistics.median(values),
            "p90": values[math.ceil(0.9 * len(values)) - 1],
            "max": max(values),
        }
    return {
        "requests": len(rows),
        **counts,
        "input_ge_64k_fraction": sum(r["input_length"] >= 65536 for r in rows)
        / len(rows),
        "input_lt_8k_fraction": sum(r["input_length"] < 8192 for r in rows) / len(rows),
        "repeated_hash_fraction": reused / blocks,
        "hash_count": blocks,
        "scope": "Trace hash repetition, not measured runtime prefix-cache hit rate",
    }


def forecast(rows, pilot_seconds, count):
    pilot = rows[:128]
    selected = rows[:count]
    ratio = max(
        sum(r[k] for r in selected) / sum(r[k] for r in pilot)
        for k in ("input_length", "output_length")
    )
    # Slowest arm per concurrency; three policies, two repetitions, 20% margin.
    seconds = (
        1.2
        * 6
        * ratio
        * sum(max(pilot_seconds[p][str(c)] for p in pilot_seconds) for c in (16, 64))
    )
    return seconds


def freeze(source, audit_path, output, pilot_seconds, budget_hours=30):
    original_manifest = json.loads((source / "manifest.json").read_text())
    raw = (source / "trace.jsonl").read_bytes()
    assert sha(raw) == original_manifest["files"]["trace.jsonl"]
    audit_raw = audit_path.read_bytes()
    audit = json.loads(audit_raw)
    assert audit["passed"] and audit["trace_sha256"] == sha(raw)
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    assert len(rows) == len(audit["records"]) == 3250
    assert set(pilot_seconds) == {"nccl", "before", "after"}
    assert all(
        math.isfinite(t) and t > 0 for ps in pilot_seconds.values() for t in ps.values()
    )
    estimates = {
        n: forecast(rows, pilot_seconds, n) for n in (1536, 1280, 1024, 768, 512)
    }
    candidates = [
        n for n, seconds in estimates.items() if seconds <= budget_hours * 3600
    ]
    if not candidates:
        raise RuntimeError(f"No complete-request subset fits the budget: {estimates}")
    count = candidates[0]
    subset = b"".join(lines[:count])
    output.mkdir(parents=True, exist_ok=False)
    # AIperf scopes hash-ID content to the SHA256 of the entire input file.
    # Physically truncating that file changes the generated prompt text, even
    # for unchanged leading rows. Load the original bytes and select the first
    # N sessions with sequential sampling + --request-count instead.
    (output / "trace.jsonl").write_bytes(raw)
    (output / "selected-trace.jsonl").write_bytes(subset)
    prefix_audit = {
        **audit,
        "trace_sha256": sha(raw),
        "records": audit["records"][:count],
        "input_tokens": sum(r["input_tokens"] for r in audit["records"][:count]),
        "output_tokens": sum(r["output_tokens"] for r in audit["records"][:count]),
        "derivation": {
            "source_audit_sha256": sha(audit_raw),
            "method": "Full source file loaded; sequential request-count selects prefix",
            "selected_trace_sha256": sha(subset),
        },
    }
    (output / "rendered-prompts.json").write_text(
        json.dumps(prefix_audit, indent=2) + "\n"
    )
    manifest = {
        "schema_version": 1,
        "requests": count,
        "max_context": 131072,
        "input_tokens": sum(r["input_length"] for r in rows[:count]),
        "output_tokens": sum(r["output_length"] for r in rows[:count]),
        "source_trace_sha256": sha(raw),
        "source_manifest_sha256": sha((source / "manifest.json").read_bytes()),
        "selection": "Load full source; replay first N sessions sequentially, no request truncation",
        "source_requests": len(rows),
        "pilot_seconds": pilot_seconds,
        "forecast_seconds": estimates[count],
        "candidate_forecast_seconds": estimates,
        "measurement_budget_hours": budget_hours,
        "full_distribution": distribution(rows),
        "subset_distribution": distribution(rows[:count]),
        "files": {
            "trace.jsonl": sha(raw),
            "selected-trace.jsonl": sha(subset),
            "rendered-prompts.json": sha(
                (output / "rendered-prompts.json").read_bytes()
            ),
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for path in output.iterdir():
        path.chmod(0o444)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    durations = {}
    for policy in ("nccl", "before", "after"):
        durations[policy] = {}
        for c in (16, 64):
            point = args.pilot / f"pilot-{policy}" / f"c{c}"
            done = json.loads((point / "completed.json").read_text())
            assert done["passed"] and done["pilot"] and done["requests"] == 128
            usage = json.loads((point / "kv_usage.json").read_text())
            durations[policy][str(c)] = (
                usage["request_end_ns"] - usage["request_start_ns"]
            ) / 1e9
    print(json.dumps(freeze(args.source, args.audit, args.output, durations), indent=2))


if __name__ == "__main__":
    main()
