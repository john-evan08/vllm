# Completed DeepSeek-V3 projection-order serving comparison

Job 78445 completed 12/12 cells and 12,288 requests on Gaia35/44 (two 8xH100
nodes), TP16/DCP16, native FP8 model, BF16 KV, prefix caching enabled, fixed
16-GiB/rank KV budget. Each cell replays the same contiguous 1,024-request
prefix of the filtered 3,250-request Mooncake trace, preserving lengths and
prefix sharing. Two reversed repeats on one physical pair. Other collectives
retain NCCL. Compare stock NCCL, forced NIXL-before and forced NIXL-after.

See README.md/results.csv/results.json and comparison.png for all repeats,
tails, query distributions, memory, scheduling and sampled health. This is
a complete subset study, not a new full 3,250-request replay. Source/overlay,
image and harness hashes are recorded in results.json and raw manifests.
No failed or partial allocation was mixed in. Both nodes recorded zero sampled
hardware slowdown or software thermal events; all cells had no preemptions
and 100% KV metric coverage.

raw/ contains original completion/measurement manifests, AIperf aggregate raw
exports, worker manifests, command lines and health reports, independently
checked against every published throughput and p95 TPOT row. Full per-request
exports, server logs and telemetry remain unchanged on Gaia at
/mnt/lustre/jkarcenty/dcp_nixl/run_artifacts/nixl-projection-model-benchmark-78445/.
They are not included in this compact public evidence package. The original
final analyzer validated per-request counts and token hashes and rejected JIT
compilation/capture inside measurement windows. reproduction/ contains the
frozen harness and analyzer; rerunning full analysis needs those full raw files
and the pinned dataset/qualification paths from provenance.txt.

Same-order transport checks pass; cross-order BF16 differences failed original
bounds and were explicitly accepted for this performance-only study. This is
not task-accuracy equivalence. Forced orders do not directly time the dynamic
eight-query-token policy. Tail latency varies across repeats; throughput gains
do not imply every latency percentile improved. H100 results do not establish
Blackwell performance or a universally optimal projection threshold.

The original report's final-policy discussion remains historical; this
publication does not change the implementation's existing threshold heuristic.
AI assistance: OpenAI Codex validated and published this evidence.
