#include "p2p.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tt_metal.hpp>

namespace dist = txccl::dist;

template <class Error = std::logic_error> void rejects(auto action) {
    try {
        action();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error("expected operation to be rejected");
}

void exercise(dist::MeshDevice &mesh, bool resident) {
    constexpr uint32_t page = 4096;
    constexpr uint32_t pages = 17; // Uneven split across both two and four links.
    auto allocate = [&](uint32_t count) {
        dist::DeviceLocalBufferConfig config{.page_size = page, .buffer_type = tt::tt_metal::BufferType::DRAM};
        return dist::MeshBuffer::create(dist::ReplicatedBufferConfig{.size = count * page}, config, &mesh);
    };
    auto input = allocate(pages), output = allocate(pages), other = allocate(pages), small = allocate(1);
    const dist::MeshCoordinate src(0, 0), dst(resident ? 1 : 0, resident ? 0 : 1);
    auto &queue = mesh.mesh_command_queue();
    std::vector<uint32_t> expected(pages * page / sizeof(uint32_t)), actual(expected.size());
    auto stage = [&](uint32_t seed) {
        std::iota(expected.begin(), expected.end(), seed);
        if (resident)
            tt::tt_metal::detail::WriteToBuffer(*input->get_device_buffer(src), expected);
        else
            dist::WriteShard(queue, input, expected, src, true);
    };
    auto verify = [&](auto &buffer) {
        if (resident)
            tt::tt_metal::detail::ReadFromBuffer(*buffer->get_device_buffer(dst), actual);
        else
            dist::ReadShard(queue, actual, buffer, dst, true);
        if (actual != expected)
            throw std::runtime_error("incorrect channel payload");
    };

    rejects<std::invalid_argument>([] { txccl::Channel invalid(0, 0); });
    rejects<std::invalid_argument>([&] { txccl::Channel(0, 99).recv(output); });
    {
        txccl::Channel channel(0, 1, resident);
        rejects([&] { channel.wait(); });
        rejects<std::invalid_argument>([&] { channel.send(nullptr); });
        channel.recv(small);
        rejects<std::invalid_argument>([&] { channel.send(input); });

        stage(100);
        channel.send(input);
        rejects([&] { channel.send(input); });
        rejects([&] { channel.wait(); });
        channel.recv(output);
        rejects([&] { channel.recv(other); });
        channel.wait();
        verify(output);
        rejects([&] { channel.wait(); });

        stage(200);
        channel.recv(output);
        rejects([&] { channel.recv(other); });
        channel.send(input);
        channel.wait();
        verify(output);

        // Replace both bindings, and let channel destruction drain the pair.
        std::swap(input, output);
        stage(300);
        channel.send(input);
        channel.recv(other);
    }
    verify(other);
    stage(400);
    {
        txccl::Transfer legacy(input, output, 0, 1, resident);
        legacy.run();
    }
    verify(output);
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const auto cols = std::stoul(argv[1]);
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_2D);
    auto mesh = dist::MeshDevice::create(dist::MeshDeviceConfig(dist::MeshShape(2, cols)));
    exercise(*mesh, cols == 1);
    mesh->close();
    std::cout << "channel tests passed\n";
}
