# P2P measurements, 2026-12-12 KST

Code revision `4aa7903`. Both hosts used Clang 17 Release builds, one Fabric link, worker (0,0), and 2D routing. Every run below acquired and released tt-lock. Rank 0 sent to rank 1 for the comparison. The last column is a separate TXCCL run with ranks exchanged. The [measurement procedure](../README.md#benchmark) measures synchronized host calls, including Python and allocation overhead on the reference side.

| Host | Hardware | Visible PCIe IDs | Mesh | Installed TT-Metal checkout | Samples |
|---|---|---|---|---|---|
| nauvis | Wormhole | 1 | 2×1 | `fcc27d5726` | [wh.csv](wh.csv) |
| vulcanus | Blackhole | 0,1,2,3 | 2×2 | `e3be29b06e` | [bh.csv](bh.csv) |

The Moreh endpoint was `ttnn.wh.moreh_bench_bandwidth_p2p` on Wormhole and the installed `ttnn.experimental.moreh_bench_bandwidth_p2p` on Blackhole. Compare within each host. The Blackhole reference predates the local checkout's architecture-specific bindings. This run does not establish performance against that newer Blackhole build.

| Hardware | MiB | Page KiB | TXCCL GB/s | Moreh GB/s | Relative | Reverse GB/s |
|---|---:|---:|---:|---:|---:|---:|
| Wormhole | 1 | 4 | 4.95 | 4.20 | 118.0% | 3.45 |
| Wormhole | 1 | 32 | 3.52 | 2.53 | 139.1% | 3.55 |
| Wormhole | 16 | 4 | 6.40 | 6.14 | 104.2% | 6.43 |
| Wormhole | 16 | 32 | 6.20 | 6.05 | 102.5% | 6.42 |
| Wormhole | 256 | 4 | 6.71 | 6.80 | 98.7% | 6.92 |
| Wormhole | 256 | 32 | 6.70 | 6.59 | 101.7% | 6.91 |
| Blackhole | 1 | 4 | 4.87 | 3.63 | 134.4% | 3.05 |
| Blackhole | 1 | 32 | 2.84 | 1.43 | 198.9% | 2.94 |
| Blackhole | 16 | 4 | 18.78 | 8.07 | 232.8% | 15.16 |
| Blackhole | 16 | 32 | 15.15 | 13.67 | 110.8% | 14.99 |
| Blackhole | 256 | 4 | 22.59 | 9.29 | 243.3% | 22.58 |
| Blackhole | 256 | 32 | 23.16 | 21.81 | 106.2% | 23.23 |

## Separate upstream SDK check

The same TXCCL code also built and passed all 15 measured forward transfers on nauvis with the Tenstorrent upstream checkout at `a3a9fb4229a`, 32 KiB pages and the same PCIe selection. At 256 MiB the median was 11.36 GB/s. [Upstream samples](wh-upstream.csv) are separate from the matched-runtime ratios above.
