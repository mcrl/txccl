# txccl
Thunder Research Group's Collective Communication Library for xPU

## Tenstorrent point-to-point transfer

`txccl::Transfer` copies one rank's interleaved DRAM buffer to another rank on the same 2D Fabric mesh. Rank numbers are row-major. Each forwarding link gets a separate sender worker and a contiguous range of DRAM pages. The sender streams up to 4096 bytes per packet and flushes local writes before reusing its packet header. Each worker sends an ordered atomic increment after its last payload. The blocking call returns after all links signal completion.

```cpp
#include "p2p.hpp"

// On an open FABRIC_2D mesh, input and output are shared_ptr<MeshBuffer>.
txccl::Transfer copy(input, output, 0, 1);
copy.run();
```

**Blackhole** uses the standard mesh enqueue above. Sender workers occupy different NoC rows and columns. A receiver kernel waits on a shared semaphore.

**Wormhole N300** uses `TT_METAL_SLOW_DISPATCH_MODE=1` from process startup to free the second Ethernet link from fast dispatch. Pass `true` as the fifth constructor argument for resident operation. The first call launches the workers, subsequent calls alternate L1 command values and the host waits for the destination semaphore. Destruction signals shutdown and finishes the queue. The transfer owns the slow dispatch queue while resident. Use direct buffer I/O between calls as in [the benchmark](bench/main.cpp). Queue operations that wait for idle will block until the transfer is destroyed. Leave the dispatch mode unchanged throughout the process.

Use replicated mesh buffers of equal nonzero local size, equal page size and a whole number of pages. Pages must be multiples of 64 bytes up to 32 KiB. The runtime must support at least 4096 payload bytes. Serialize calls, keep the mesh open and retain the kernel sources at their build-time location for JIT compilation. Tests cover directly connected ranks 0 and 1 in both directions.

Only the three [upstream unicast kernels](https://github.com/tenstorrent/tt-metal/tree/a3a9fb4229a045ad9361b4e39ad854b491346ea9/tests/tt_metal/tt_fabric/benchmark/collectives/unicast/kernels) were imported. Their [Apache license and notices](third_party/tenstorrent/) apply. The host library links the installed Metalium SDK. The benchmark calls TXCCL directly and has no TTNN dependency.

## Build

Use a Release Metalium SDK and its matching runtime source. Set `TT_METAL_RUNTIME_ROOT` to the root of that checkout. The tested compiler was Clang 17.

```bash
prefix="$TT_METAL_RUNTIME_ROOT/build"
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++-17 -DCMAKE_CXX_FLAGS=-fsized-deallocation \
  -DCMAKE_PREFIX_PATH="$prefix" -DTT-Metalium_DIR="$prefix/lib/cmake/tt-metalium"
cmake --build build -j 2
```

## Benchmark

Run from the repository root. The wrapper uses `python -m tt_lock` for each process and defaults to the checkout at `$HOME/tt-lock`. Set `TT_LOCK_ROOT` for other locations. The measured chip pairs use the following settings.

| Host | arch | TT_VISIBLE_DEVICES | Mesh | Links per direction | Physical peak | 80% |
|---|---|---|---|---|---|---|
| nauvis | wh | 1 | 2×1 | 2 × 100 Gbit/s | 25 GB/s | 20 GB/s |
| vulcanus | bh | 0,1,2,3 | 2×2 | 4 × 200 Gbit/s | 100 GB/s | 80 GB/s |

The denominators include the entire directly connected chip pair. They stay fixed even if a link goes unused. See the [Wormhole Ethernet guide](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/EthernetMultichip/BasicEthernetGuide.md) and [Blackhole PCIe card specifications](https://github.com/tenstorrent/tenstorrent.github.io/blob/main/core/aibs/blackhole/index.md). Check the physical topology before applying these numbers to another machine.

```bash
set -e
export PYTHON="$HOME/miniconda3/envs/tt/bin/python"
arch=wh
export TT_VISIBLE_DEVICES=1
# On vulcanus instead use arch=bh and export TT_VISIBLE_DEVICES=0,1,2,3
for page in 32768 4096; do
    for source_rank in 0 1; do
        bench/run.sh "$arch" "$source_rank" "$page"
    done
done >"build/$arch.log" 2>&1
python3 bench/peak.py "$arch" "build/$arch.log" --csv "build/$arch.csv"
python3 bench/test_peak.py
```

The sweep tests 1, 16 and 256 MiB. Each case runs two warmups and five timed calls. Every iteration changes the input and verifies every destination word. The timer spans the blocking transfer, excluding input staging and readback. The rate is payload bytes divided by median host nanoseconds in decimal GB/s. Both directions run separately. Full readback through slow dispatch can take several minutes for a sweep.

The report shows utilization for every size. It requires all four **256 MiB** cases to reach 80% for the bulk bandwidth check. Smaller sizes show the effect of fixed submission and synchronization costs. Missing samples, duplicates, nonpositive times or a reduced link count invalidate the sweep. See [measurements and tuning](results/README.md).
