#include "p2p.hpp"
#include <chrono>
#include <iostream>
#include <numeric>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tt_metal.hpp>

namespace dist = txccl::dist;
using Clock = std::chrono::steady_clock;

void measure(dist::MeshDevice &mesh, uint32_t bytes, uint32_t page, int samples, unsigned from) {
    auto &queue = mesh.mesh_command_queue();
    const auto cols = mesh.shape()[1];
    dist::DeviceLocalBufferConfig config{.page_size = page, .buffer_type = tt::tt_metal::BufferType::DRAM};
    auto make = [&] {
        return dist::MeshBuffer::create(dist::ReplicatedBufferConfig{.size = bytes}, config, &mesh);
    };
    auto input = make(), output = make();
    const bool resident = cols == 1;
    const dist::MeshCoordinate src(from / cols, from % cols), dst((1 - from) / cols, (1 - from) % cols);
    txccl::Channel channel(from, 1 - from, resident);
    std::vector<uint32_t> expected(bytes / 4), actual(bytes / 4);
    for (int i = -2; i < samples; ++i) {
        std::iota(expected.begin(), expected.end(), (i + 3) * 0x9e3779b9u);
        if (resident)
            tt::tt_metal::detail::WriteToBuffer(*input->get_device_buffer(src), expected);
        else
            dist::WriteShard(queue, input, expected, src, true);
        const auto start = Clock::now();
        channel.recv(output);
        channel.send(input);
        channel.wait();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        if (resident)
            tt::tt_metal::detail::ReadFromBuffer(*output->get_device_buffer(dst), actual);
        else
            dist::ReadShard(queue, actual, output, dst, true);
        if (expected != actual)
            throw std::runtime_error("destination mismatch");
        if (i >= 0)
            std::cout << (from == 0 ? "txccl," : "reverse,") << bytes << ',' << page << ',' << i << ',' << ns
                      << ',' << channel.link_count() << std::endl;
    }
}

int main(int argc, char **argv) {
    const uint32_t page = argc > 1 ? std::stoul(argv[1]) : 4096;
    const int count = argc > 2 ? std::stoi(argv[2]) : 7;
    const unsigned from = argc > 3 ? std::stoul(argv[3]) : 0;
    if ((page != 4096 && page != 32768) || count <= 0 || from > 1)
        throw std::invalid_argument("expected 4096 or 32768 byte pages, positive samples and rank 0 or 1");
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_2D);
    auto mesh =
        dist::MeshDevice::create(dist::MeshDeviceConfig(dist::MeshShape(2, argc > 4 ? std::stoi(argv[4]) : 2)));
    std::cerr << "payload limit " << tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() << std::endl;
    const unsigned cols = mesh->shape()[1];
    auto *a = mesh->get_device(from / cols, from % cols);
    auto *b = mesh->get_device((1 - from) / cols, (1 - from) % cols);
    std::cerr << "physical " << a->id() << " -> " << b->id() << std::endl;
    for (unsigned mib : {1, 16, 256})
        measure(*mesh, mib << 20, page, count, from);
    mesh->close();
}
