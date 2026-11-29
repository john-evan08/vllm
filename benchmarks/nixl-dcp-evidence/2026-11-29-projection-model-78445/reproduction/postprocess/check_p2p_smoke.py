"""Compare saved smoke generations and verify actual direct CUDA kernels.

This is a bounded integration check, not a benchmark or a model accuracy eval.
After a greedy-token divergence, contexts differ, so compare only the common
prefix and the first divergent step (mutual top-five membership).
"""

import argparse
import gzip
import json
import math
import statistics
from pathlib import Path


def compare(
    control,
    treatment,
    tolerance=0.5,
    mean_tolerance=0.1,
    greedy_tolerance=0.25,
    *,
    treatment_backend="direct",
):
    for key in ("tp", "dcp", "backend", "enforce_eager", "source_commit"):
        if control[key] != treatment[key]:
            raise ValueError(f"Mismatched configuration: {key}")
    expected = {"direct": ("1", "0"), "nixl": ("0", "1")}[treatment_backend]
    if (control["direct_a2a"], control.get("nixl_a2a", "0")) != ("0", "0"):
        raise ValueError("Expected NCCL control")
    if (treatment["direct_a2a"], treatment.get("nixl_a2a", "0")) != expected:
        raise ValueError(f"Expected {treatment_backend} A2A treatment")
    if len(control["outputs"]) != len(treatment["outputs"]) or not control["outputs"]:
        raise ValueError("Mismatched or empty output lists")
    exact = 0
    compared = 0
    max_delta = 0.0
    divergences = []
    prompt_mean_deltas = []
    for index, (left, right) in enumerate(
        zip(control["outputs"], treatment["outputs"])
    ):
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            raise ValueError(f"Prompt {index}: mismatched input tokens")
        if len(left["token_ids"]) != len(right["token_ids"]) or not left["token_ids"]:
            raise ValueError(f"Prompt {index}: mismatched or empty generation length")
        for output in (left, right):
            if len(output["logprobs"]) != len(output["token_ids"]):
                raise ValueError(f"Prompt {index}: missing logprobs")
            if not all(
                math.isfinite(p) for step in output["logprobs"] for p in step.values()
            ):
                raise ValueError(f"Prompt {index}: nonfinite logprob")
        exact += left["token_ids"] == right["token_ids"]
        deltas = []
        for step, (a, b) in enumerate(zip(left["token_ids"], right["token_ids"])):
            lp, rp = left["logprobs"][step], right["logprobs"][step]
            if str(a) not in rp or str(b) not in lp:
                raise ValueError(
                    f"Prompt {index}, token {step}: predictions not in mutual top-five"
                )
            delta = max(abs(lp[token] - rp[token]) for token in {str(a), str(b)})
            if delta > tolerance:
                raise ValueError(
                    f"Prompt {index}, token {step}: logprob delta {delta} > {tolerance}"
                )
            max_delta = max(max_delta, delta)
            deltas.append(delta)
            compared += 1
            if a != b:
                gap = max(lp[str(a)] - lp[str(b)], rp[str(b)] - rp[str(a)])
                if gap > greedy_tolerance:
                    raise ValueError(
                        f"Prompt {index}, token {step}: greedy gap {gap} > {greedy_tolerance}"
                    )
                divergences.append({"prompt": index, "step": step})
                break
        mean_delta = statistics.mean(deltas)
        if mean_delta > mean_tolerance:
            raise ValueError(
                f"Prompt {index}: mean logprob delta {mean_delta} > {mean_tolerance}"
            )
        prompt_mean_deltas.append(mean_delta)
    return {
        "prompts": len(control["outputs"]),
        "exact_generations": exact,
        "comparable_steps": compared,
        "max_logprob_delta": max_delta,
        "prompt_mean_logprob_deltas": prompt_mean_deltas,
        "first_divergences": divergences,
        "tolerances": {
            "max_logprob_delta": tolerance,
            "per_prompt_mean_logprob_delta": mean_tolerance,
            "first_divergence_greedy_gap": greedy_tolerance,
        },
    }


def direct_kernels(directory):
    traces = sorted(directory.rglob("*.pt.trace.json*"))
    if not traces:
        raise ValueError(f"No profiler traces in {directory}")
    records = []
    for path in traces:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as source:
            events = json.load(source)["traceEvents"]
        counts = {
            name: sum(
                event.get("cat") == "kernel" and name in event.get("name", "")
                for event in events
            )
            for name in ("dispatch_output_lse_kernel", "wait_lse_combine_kernel")
        }
        records.append({"trace": str(path), **counts})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("--control-traces", type=Path, required=True)
    parser.add_argument("--treatment-traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control = json.loads(args.control.read_text())
    treatment = json.loads(args.treatment.read_text())
    result = compare(control, treatment)
    result["control_traces"] = direct_kernels(args.control_traces)
    result["treatment_traces"] = direct_kernels(args.treatment_traces)
    for variant in ("control", "treatment"):
        traces = result[f"{variant}_traces"]
        if len(traces) != control["tp"]:
            raise ValueError(
                f"Expected {control['tp']} worker traces for {variant}, got {len(traces)}"
            )
        for trace in traces:
            for name in ("dispatch_output_lse_kernel", "wait_lse_combine_kernel"):
                if (trace[name] > 0) != (variant == "treatment"):
                    raise ValueError(
                        f"Unexpected direct-kernel count for {variant}: {trace}"
                    )
    with args.output.open("x") as destination:
        json.dump(result, destination, indent=2)
        destination.write("\n")
    print(json.dumps(result, indent=2))
    print("[validation] numerical comparison and direct-kernel execution PASSED")


if __name__ == "__main__":
    main()
