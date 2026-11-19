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

Source revision `e2589fd`. Each case has two warmups and five samples. Input staging and verification are outside the timer. Each iteration has a new payload and a full destination comparison. All runs use tt-lock. [Wormhole samples](wh.csv) · [Blackhole samples](bh.csv)

All eight 256 MiB cases passed the 80% threshold. The 1 and 16 MiB cases fell below it. The timing includes submission and completion overhead. Each cell gives median-based throughput in GB/s and percent of the chip pair's one-way line rate. The CSV direction labels are `txccl` for 0 → 1 and `reverse` for 1 → 0.

| Device | MiB | Page KiB | 0 → 1 | 1 → 0 |
|---|---:|---:|---:|---:|
| Wormhole | 256 | 32 | 21.32 (85.29%) | 21.57 (86.26%) |
| Wormhole | 256 | 4 | 21.32 (85.27%) | 21.58 (86.30%) |
| Wormhole | 16 | 32 | 14.98 (59.92%) | 13.63 (54.51%) |
| Wormhole | 16 | 4 | 15.25 (61.00%) | 13.53 (54.11%) |
| Wormhole | 1 | 32 | 2.54 (10.14%) | 1.57 (6.29%) |
| Wormhole | 1 | 4 | 2.70 (10.82%) | 1.69 (6.76%) |
| Blackhole | 256 | 32 | 89.38 (89.38%) | 88.64 (88.64%) |
| Blackhole | 256 | 4 | 88.63 (88.63%) | 84.23 (84.23%) |
| Blackhole | 16 | 32 | 64.13 (64.13%) | 34.85 (34.85%) |
| Blackhole | 16 | 4 | 39.87 (39.87%) | 23.20 (23.20%) |
| Blackhole | 1 | 32 | 5.29 (5.29%) | 3.05 (3.05%) |
| Blackhole | 1 | 4 | 5.12 (5.12%) | 3.21 (3.21%) |
