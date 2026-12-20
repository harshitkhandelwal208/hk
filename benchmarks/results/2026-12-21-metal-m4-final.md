# Apple M4 Metal backend benchmark

## Environment

- Apple M4, 10-core GPU, 16 GB unified memory
- macOS 27.2.1
- Qwen3-0.6B BF16
- ReleaseFast
- Four CPU threads
- Batch capacity 256
- Context capacity 4096
- hk-probe synthetic benchmark
- 32 generated tokens
- Six repetitions per configuration
- All six execution order permutations

## Decode throughput

Median tokens per second and population standard deviation.

| Prompt | CPU | CPU SD | Metal | Metal SD | Metal/CPU |
|---:|---:|---:|---:|---:|---:|
| 16 | 50.27 | 0.19 | 58.93 | 0.04 | 1.172x |
| 256 | 48.56 | 0.90 | 52.24 | 0.22 | 1.076x |
| 512 | 44.88 | 1.64 | 44.51 | 0.71 | 0.992x |

## Prefill throughput

| Prompt | CPU | CPU SD | Metal | Metal SD |
|---:|---:|---:|---:|---:|
| 16 | 151.66 | 2.85 | 77.29 | 1.28 |
| 256 | 288.47 | 5.45 | 156.10 | 0.72 |
| 512 | 240.38 | 39.69 | 153.64 | 1.93 |

## Peak memory measurements

Maximum observed bytes across six benchmark runs.

| Prompt | CPU RSS | Metal RSS | CPU footprint | Metal footprint |
|---:|---:|---:|---:|---:|
| 16 | 1219411968 | 27148288 | 18335328 | 544802376 |
| 256 | 1268154368 | 32653312 | 62686792 | 548488800 |
| 512 | 1302659072 | 36782080 | 92472928 | 550159968 |

RSS and physical footprint are distinct macOS metrics.
Neither is presented as total unified memory consumption.

## Numerical correctness

Final-logit comparison against CPU using deterministic
synthetic token sequences.

| Input tokens | Relative L2 error | Argmax match |
|---:|---:|---|
| 16 | 0.02863% | Yes |
| 256 | 0.02275% | Yes |
| 257 | 0.03018% | Yes |
| 512 | 0.02251% | Yes |
| 513 | 0.02678% | Yes |
| 1025 | 0.01799% | Yes |

34/34 Metal tests passed on the retained implementation.
Peak test RSS reported as 1G.

## Kernel fusion experiment

Residual addition and RMSNorm were combined experimentally.

| Prompt | Existing decode | Fused decode | Fused SD |
|---:|---:|---:|---:|
| 16 | 58.93 | 58.50 | 0.05 |
| 256 | 52.24 | 51.99 | 0.11 |
| 512 | 44.51 | 43.57 | 3.62 |

35/35 experimental tests passed.
The experiment was discarded because median decode
throughput did not improve on any tested workload.

## Reproduction

Build using:

    zig build -Dmetal-sdk="$(xcrun --sdk macosx --show-sdk-path)" -Doptimize=ReleaseFast

Example benchmark commands:

    HK_BACKEND=cpu HK_THREADS=4 HK_BATCH=256 ./zig-out/bin/hk-probe model.hk --bench 256 32
    HK_BACKEND=metal HK_THREADS=4 HK_BATCH=256 ./zig-out/bin/hk-probe model.hk --bench 256 32

Replace model.hk with the local Qwen3-0.6B model path.
Repeat for prompt lengths 16, 256 and 512.

## Limitations

Verified on one Apple M4 and one BF16 Qwen3 model.
Metal improved median decode throughput for the 16-token
and 256-token prompts. CPU prefill remained faster across
all measured workloads.

Quantized Metal inference, multiple concurrent sequences,
other Apple hardware and other model architectures remain
unsupported or unverified.
