| Concurrency | NCCL tok/s/GPU | NIXL before | NIXL after | Before/after paired ratio |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16.788 | 17.228 | 16.928 | 1.018× |
| 64 | 47.089 | 49.566 | 47.129 | 1.052× |

Each cell replays the same 1024 complete requests, selected once as a contiguous prefix of the existing 3,250-request filtered trace. No input/output length or hash was changed. This is a subset study, not the full-trace result. KV budget is 16 GiB/rank for every arm. NCCL keeps its upstream projection threshold; NIXL before/after are fixed experimental policies with independent allocation. Both NIXL policies use mapped local stores and RDMA puts remotely. Other collectives use NCCL. This compares complete serving paths, not equal-byte transport speed. Same-order NIXL/NCCL numerical checks pass exactly. Differences between projection orders were explicitly accepted for this performance study after diagnostic77210; this report does not establish equivalent task accuracy. Inspect results.csv for memory, cache hits, scheduler metrics, tails and preemptions. Complement with kernel microbenchmarks77121/77128; H100 results do not establish B200 policy. Final policy remains for discussion.

![Comparison](comparison.png)
