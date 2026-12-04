# Unidirectional P2P bandwidth

Tests on 2026-12-12 KST. The benchmark compares payload bytes per host nanosecond with the aggregate one-way rate of the physical links between the two chips. Each direction is measured separately. [Build and run instructions](../README.md#benchmark)

| Host | Physical IDs for ranks 0, 1 | Mesh | SDK checkout | Physical peak | 80% threshold |
|---|---|---|---|---:|---:|
| nauvis (Wormhole) | 0, 1 | 2×1 | Tenstorrent `a3a9fb4229a` | 25 GB/s | 20 GB/s |
| vulcanus (Blackhole) | 3, 0 | 2×2 | Installed Metalium `e3be29b06e` | 100 GB/s | 80 GB/s |

The vulcanus SDK is built from the node's existing Moreh fork. TXCCL uses Metalium and its Fabric runtime. No Moreh operation is loaded by the benchmark. The machines have different SDK revisions and dispatch modes.

## Tuning

[Development samples](tuning.csv) are for 256 MiB transfers from rank 0 to 1, with 32 KiB DRAM pages. Each reported rate uses the median of five calls.

- Blackhole delivered 23.34 GB/s with one link. Using four adjacent sender workers raised this to 65.53 GB/s. Spacing the workers across both dimensions of the NoC grid produced 88.68 GB/s.
- Wormhole fast dispatch reserves the last link. A single workload link delivered 11.35 GB/s. Requesting both links in that mode stalled. After a locked soft reset, slow dispatch with an even split reached 19.58 GB/s.
- We tested 51%, 52% and 53% of pages on the first link to account for UMD traffic on the second. The 51% and 52% trials both reached 20.56 GB/s, versus 20.08 GB/s for 53%. This exploratory sweep checked the last output per split. The implementation uses 52% and aligns the split to four-page groups where possible.
- Re-launching the remote sender limited reverse transfers. The resident path loads the sender once, then signals each new transfer with an L1 command. Every timed call waits for the destination counter to reach the number of links.

## Final sweep

Channel benchmark revision `0deeb32`. The timed sequence was `recv(output)`, `send(input)`, then `wait()`. On both machines the separate 17-page channel test passed with both posting orders, duplicate and unmatched call checks, changed buffers, automatic completion on destruction and the legacy blocking API. Each case has two warmups and five samples. Input staging and verification are outside the timer. Each iteration has a new payload and a full destination comparison. All runs use tt-lock. [Wormhole samples](wh.csv) · [Blackhole samples](bh.csv)

All eight 256 MiB cases passed the 80% threshold. The 1 and 16 MiB cases fell below it. The timing includes submission and completion overhead. Each cell gives median-based throughput in GB/s and percent of the chip pair's one-way line rate. The CSV direction labels are `txccl` for 0 → 1 and `reverse` for 1 → 0.

| Device | MiB | Page KiB | 0 → 1 | 1 → 0 |
|---|---:|---:|---:|---:|
| Wormhole | 256 | 32 | 21.32 (85.30%) | 21.42 (85.66%) |
| Wormhole | 256 | 4 | 21.35 (85.38%) | 21.57 (86.29%) |
| Wormhole | 16 | 32 | 14.36 (57.45%) | 13.91 (55.65%) |
| Wormhole | 16 | 4 | 15.70 (62.79%) | 13.92 (55.68%) |
| Wormhole | 1 | 32 | 2.83 (11.32%) | 1.59 (6.38%) |
| Wormhole | 1 | 4 | 2.64 (10.56%) | 1.57 (6.28%) |
| Blackhole | 256 | 32 | 84.21 (84.21%) | 85.37 (85.37%) |
| Blackhole | 256 | 4 | 85.88 (85.88%) | 83.97 (83.97%) |
| Blackhole | 16 | 32 | 23.20 (23.20%) | 24.05 (24.05%) |
| Blackhole | 16 | 4 | 22.17 (22.17%) | 24.27 (24.27%) |
| Blackhole | 1 | 32 | 3.65 (3.65%) | 3.30 (3.30%) |
| Blackhole | 1 | 4 | 3.53 (3.53%) | 3.32 (3.32%) |
