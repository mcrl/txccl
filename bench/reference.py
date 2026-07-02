"""Optional comparison via the installed Moreh operation, timed through device sync."""
import sys
from time import perf_counter_ns

import torch
import ttnn


def run(mesh, page_bytes, count):
    namespace = getattr(ttnn, sys.argv[1], ttnn.experimental)
    transfer = namespace.moreh_bench_bandwidth_p2p
    first, last = (ttnn.MeshCoordinate(0, i) for i in range(2))
    worker = ttnn.CoreCoord(0, 0)
    for mib in (1, 16, 256):
        size = mib << 20
        for i in range(-2, count):
            host = torch.rand(size // page_bytes, page_bytes // 4)
            data = ttnn.from_torch(host, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                                   dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.synchronize_device(mesh)
            start = perf_counter_ns()
            result, stats = transfer(data, first, worker, last)
            ttnn.synchronize_device(mesh)
            elapsed = perf_counter_ns() - start
            received = ttnn.to_torch(ttnn.get_device_tensors(result)[1])
            if not torch.equal(received, host):
                raise ValueError("incorrect destination")
            cycles = ttnn.to_torch(ttnn.get_device_tensors(stats)[0]).flatten()[0].item()
            if i >= 0:
                print(f"moreh,{size},{page_bytes},{i},{elapsed},{cycles}", flush=True)
            del data, result, stats, received


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(123)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(2, 4 if sys.argv[1] == "wh" else 2))
    try:
        run(device, int(sys.argv[2]), int(sys.argv[3]))
    finally:
        ttnn.close_mesh_device(device)
