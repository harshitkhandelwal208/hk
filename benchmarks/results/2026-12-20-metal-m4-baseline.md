# Early Metal measurements on Apple M4

Qwen3-0.6B, 15 prompt tokens, 64 generated tokens, four CPU threads.
Prompt was “What is the capital of France?” with `--chat --temp 0 --seed 1`.
These CLI timings are separate from the later synthetic hk-probe benchmarks.

## Initial Metal implementation

| Run | Prefill tok/s | Decode tok/s | Peak RSS bytes | Peak footprint bytes |
|---:|---:|---:|---:|---:|
| 1 | 30.7 | 5.6 | 37748736 | 1056949712 |
| 2 | 37.1 | 5.7 | 38387712 | 1056900536 |
| 3 | 40.1 | 5.7 | 38338560 | 1056753080 |

## Command batching only

| Run | Prefill tok/s | Decode tok/s | Peak RSS bytes | Peak footprint bytes |
|---:|---:|---:|---:|---:|
| 1 | 22.4 | 14.0 | 37896192 | 1056916944 |
| 2 | 68.9 | 14.5 | 38486016 | 1056916968 |
| 3 | 68.7 | 14.6 | 38502400 | 1056884128 |

## Command batching and SIMD matrix products

| Backend | Run | Prefill tok/s | Decode tok/s | Peak RSS bytes | Peak footprint bytes |
|---|---:|---:|---:|---:|---:|
| CPU | 1 | 15.4 | 46.4 | 1239236608 | 37094864 |
| Metal | 1 | 77.4 | 18.5 | 38748160 | 1057162728 |
| CPU | 2 | 163.8 | 52.1 | 1238990848 | 36849104 |
| Metal | 2 | 80.0 | 18.8 | 38567936 | 1056916920 |
| CPU | 3 | 167.4 | 52.4 | 1238958080 | 36816336 |
| Metal | 3 | 81.1 | 18.8 | 38486016 | 1056851360 |

All three CPU and Metal text comparisons matched.
Metal test suite: 17/17 passed.
Median Metal decode: 18.8 tok/s, 3.30x the initial Metal baseline.

## Single compute encoder experiment — reverted

| Run | Prefill tok/s | Decode tok/s | Peak RSS bytes | Peak footprint bytes |
|---:|---:|---:|---:|---:|
| 1 | 30.3 | 18.1 | 38584320 | 1056900536 |
| 2 | 64.6 | 18.8 | 38486016 | 1056835000 |
| 3 | 65.2 | 18.8 | 38420480 | 1056769512 |

17/17 tests passed. No median decode improvement.
Lower median prefill throughput. Restored the multiple-encoder implementation.

## Four SIMD groups per threadgroup — reverted

| Run | Prefill tok/s | Decode tok/s | Peak RSS bytes | Peak footprint bytes |
|---:|---:|---:|---:|---:|
| 1 | 34.7 | 18.5 | 38731776 | 1057080760 |
| 2 | 78.3 | 18.8 | 38584320 | 1056966096 |
| 3 | 80.4 | 18.8 | 38666240 | 1056998840 |

17/17 existing tests passed.
The additional grouped boundary-test patch did not execute.
No median decode improvement. Restored the one-SIMD-group implementation.
