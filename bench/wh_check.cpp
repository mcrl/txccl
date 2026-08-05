#include <nanobind/nanobind.h>
#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace dist = tt::tt_metal::distributed;

// A source-only TTNN view schedules the sender, but hides the receiving rank
// from get_device_tensors. Read its shard in the same symmetric allocation.
NB_MODULE(wh_check, m) {
    m.def("read_destination", [](const ttnn::Tensor &result) {
        const auto &buffer = result.mesh_buffer();
        // ReadShard takes a non-const handle. The tensor owns it until blocking readback completes.
        auto view = std::shared_ptr<dist::MeshBuffer>(const_cast<dist::MeshBuffer *>(&buffer),
                                                      [](dist::MeshBuffer *) {});
        std::vector<uint32_t> data(buffer.device_local_size() / sizeof(uint32_t));
        dist::ReadShard(buffer.device()->mesh_command_queue(), data, view, dist::MeshCoordinate(1, 0), true);
        return nanobind::bytearray(data.data(), buffer.device_local_size());
    });
}
