# Portability checks

Run `./validation/docker.sh` from the repository. The build downloads dependencies and installs a wheel. Test containers run offline outside the source tree. A passing run includes a packed FP4 append and attention graph compiled from StableHLO, a tiled retrieval comparison and a small CPU benchmark. The separate GitHub Actions workflow runs on pushes, pull requests and manual dispatch for native Windows, macOS and Linux coverage.

## Apple M4 CPU measurements

macOS 27.3, ARM64, Python 3.13.3, JAX 0.12.2. Batch 1, eight query heads, two KV heads, width 128, 128 local tokens, 262,144 slots, k=64. Each time is the median of ten synchronized calls after three warmups. The bank size counts resident arrays for one layer. Process peak RSS includes initialization and compilation.

| Key format | Bank MB | Peak RSS MB | Retrieval ms | Attention ms | Mean synthetic recall@8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | 202.637 | 1682 | 12.54 | 12.49 | 99.15% |
| FP4 | 172.229 | 1770 | 22.45 | 22.79 | 89.25% |

Latency measurements use separate compiled calls. Recall is a separate experiment averaging six projection profiles over 256 slots. Exact key replay and slot relocation scored 100% for both formats. These probes establish indexing behavior. Test actual document retrieval and answer quality before choosing the format.

## Release checks still needed

1. Compare no-memory decoder logits against reference implementations for several real checkpoints. Then enable memory and check retrieval, distractor rejection, source attribution and accuracy across context lengths.
2. Exercise actual accelerator backends with the same stored inputs. Compare scores and attention outputs within tolerances, allowing ties at the cutoff. Record device, driver, compiler, peak allocation and synchronized latency. StableHLO lowering alone cannot establish backend support.
3. Measure multi-device retrieval with disjoint slot shards, including communication and exact merging of local top-k results. Verify that global slot IDs survive wraparound and that each request can see only its authorized records.

## Docker results

Both final images ran on Docker Desktop Linux ARM64 with JAX 0.12.2. Both exported FP4 StableHLO successfully. Smoke timings use 4,096 slots and k=16.

| Distribution | Python | Tests | Retrieval ms | Attention ms |
| --- | --- | --- | ---: | ---: |
| Debian 12 | 3.12.16 | 15 passed | 0.459 | 0.492 |
| Ubuntu 24.04.5 | 3.12.3 | 15 passed | 0.426 | 0.481 |
