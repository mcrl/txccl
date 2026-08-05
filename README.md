# txccl
Thunder Research Group's Collective Communication Library for xPU

## Tenstorrent point-to-point transfer

`txccl::Transfer` copies one rank's interleaved DRAM buffer to another rank on the same 2D Fabric mesh. Rank numbers are row-major. Each transfer uses one forwarding link, a reader and writer on worker (0,0), and a receiver waiting for a completion semaphore. The writer sends packets of up to 4096 bytes and flushes local writes before reusing the header and circular buffer. A blocking mesh enqueue covers both endpoints.

```cpp
#include "p2p.hpp"

// input and output are shared_ptr<MeshBuffer> on an open FABRIC_2D mesh.
txccl::Transfer copy(input, output, 0, 1);
copy.run();
```

Use replicated mesh buffers of equal nonzero local size, equal page size and a whole number of pages. Pages must be multiples of 64 bytes up to 32 KiB. The runtime must support at least 4096 payload bytes. Serialize calls, keep the mesh open and retain the kernel sources at their build-time location for JIT compilation. Tests cover directly connected ranks 0 and 1 in both directions.

Only the three [upstream unicast kernels](https://github.com/tenstorrent/tt-metal/tree/a3a9fb4229a045ad9361b4e39ad854b491346ea9/tests/tt_metal/tt_fabric/benchmark/collectives/unicast/kernels) were imported. Their [Apache license and notices](third_party/tenstorrent/) apply. The host library links the installed Metalium SDK. The Moreh operation is called only by the optional benchmark.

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

Run from the repository root. Set `PYTHON` to the interpreter that can import `tt_lock` and, for comparisons, the matching Moreh TTNN. The wrapper searches `$HOME/tt-lock` by default and accepts `TT_LOCK_ROOT`. Each invocation holds the selected PCIe locks through child process exit.

```bash
export PYTHON="$HOME/miniconda3/envs/tt/bin/python"
# nauvis, one N300 pair on a 2x1 mesh
arch=wh
export TT_VISIBLE_DEVICES=1
# On vulcanus use the following instead for the 2x2 mesh
# arch=bh
# export TT_VISIBLE_DEVICES=0,1,2,3

bench/run.sh "$arch" txccl 32768
```

For the Wormhole **reference only**, build the optional destination reader using the same nanobind version as TTNN. The two-chip Moreh factory encounters an empty route list when scheduled on the receiver. Passing only the source shard schedules the sender, while TTNN's returned view hides the remote shard. The helper reads rank (1,0) from the result allocation through Metalium. The wrapper starts a fresh process per reference size to avoid a partial-mesh dispatch limit (MAF-21425). Blackhole uses the normal replicated input and TTNN readback.

```bash
cmake -S . -B build -DWH_REFERENCE=ON -DPython_EXECUTABLE="$PYTHON" \
  -Dnanobind_DIR="$(sed -n 's/^nanobind_SOURCE_DIR:STATIC=//p' "$prefix/CMakeCache.txt")/cmake" \
  -DTTNN_LIB="$prefix/lib/_ttnncpp.so"
cmake --build build -j 2
```

To reproduce the comparison on either host, run the following after setting the variables above. The report exits unsuccessfully for missing samples, duplicates or any forward case below 80%.

```bash
set -e
for mode in reverse both; do
    for page in 32768 4096; do
        bench/run.sh "$arch" "$mode" "$page"
    done
done >"build/$arch.log" 2>&1
python3 bench/compare.py "build/$arch.log" --csv "build/$arch.csv"
```

Each case uses two warmups and five samples. Every iteration changes the source and checks all destination words outside the timer. Throughput is payload bytes divided by median host nanoseconds (decimal GB/s). The ratio compares rank 0 → 1 only. Reverse bandwidth covers a separate rank 1 → 0 run. The C++ path reuses a prepared transfer and output. The Python reference includes TTNN dispatch, output creation and synchronization. Small-message ratios therefore reflect host overhead too. The reference sender's internal cycle count is recorded separately. [Hardware results](results/README.md)
