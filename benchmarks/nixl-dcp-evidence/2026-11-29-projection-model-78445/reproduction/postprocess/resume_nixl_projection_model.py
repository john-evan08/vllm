"""Monitor an explicitly submitted retry with the existing gates and report."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess

from follow_nixl_projection_model import ANALYSIS, PREP, ROOT, UV, status, wait_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    prefix = PREP / f"follow-retry-{args.job}"
    lock = prefix.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = prefix.with_suffix(".json")
    try:
        measured, _ = wait_job(args.job, "benchmark", state)
        output = ROOT / f"figures/nixl-projection-model-{args.job}"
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
                    str(args.audit),
                    "--output",
                    str(output),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONPATH": str(args.snapshot),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
        status(
            state,
            "results_ready_for_policy_discussion",
            job=args.job,
            figures=str(output),
            audit=str(args.audit),
        )
    except Exception as error:
        status(state, "failed_needs_diagnosis", job=args.job, error=repr(error))
        raise


if __name__ == "__main__":
    main()
