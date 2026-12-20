# Metal SIMD attention benchmark — Apple M4

## Environment

- Apple M4, 10-core GPU, 16 GB unified memory
- macOS 27.2.1
- ReleaseFast
- Qwen3-0.6B BF16
- Four CPU threads
- Batch capacity 256
- hk-probe synthetic benchmark
- 32 generated tokens per run
- Three repetitions per configuration

## Decode throughput

All values in tokens per second.

| Prompt | CPU median | Original Metal median | SIMD Metal runs | SIMD median | Speedup |
|---:|---:|---:|---|---:|---:|
| 16 | 50.8 | 22.2 | 35.0, 35.2, 35.2 | 35.2 | 1.59x |
| 256 | 49.4 | 5.6 | 24.2, 24.0, 24.0 | 24.0 | 4.29x |
| 512 | 47.5 | 3.1 | 18.0, 18.0, 18.0 | 18.0 | 5.81x |

Speedups compare the reported median Metal rates before
and after SIMD attention on the same workload.

## Prefill throughput

| Prompt | CPU median | Original Metal median | SIMD Metal runs | SIMD median |
|---:|---:|---:|---|---:|
| 16 | 151.8 | 64.9 | 47.5, 71.0, 69.9 | 69.9 |
| 256 | 320.1 | 127.0 | 134.4, 134.0, 134.1 | 134.1 |
| 512 | 304.4 | 123.4 | 133.0, 133.2, 132.8 | 133.0 |

## Memory

Maximum observed bytes across three SIMD runs.

| Prompt | Peak RSS | Peak memory footprint |
|---:|---:|---:|
| 16 | 27164672 | 544572952 |
| 256 | 32473088 | 550045280 |
| 512 | 36601856 | 550045280 |

RSS and physical footprint are different macOS metrics.

## Correctness

31/31 Metal tests passed. Test process peak RSS reported as 1G.

Final-logit comparisons against CPU using deterministic
synthetic token sequences.

| Tokens | Relative L2 error | Maximum absolute error | Argmax match |
|---:|---:|---:|---|
| 16 | 0.029560% | 0.003144 | Yes |
| 256 | 0.026037% | 0.002172 | Yes |
| 512 | 0.021243% | 0.001954 | Yes |
| 513 | 0.026897% | 0.002313 | Yes |
| 1024 | 0.021971% | 0.001900 | Yes |

All five checks passed the 1% relative error threshold
and selected the same highest-scoring token.

## Limitations

Verified on one Apple M4 and one BF16 Qwen3 model.
CPU remains faster on all measured workloads.
Longer contexts, other models and other hardware remain
unverified by these measurements.
