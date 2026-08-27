#include "p2p.hpp"
#include <stdexcept>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tt_metal.hpp>

namespace txccl {
using namespace tt::tt_metal;
namespace fabric = tt::tt_fabric;

// Older Metalium releases resolve connections in the default context.
template <class Mesh, class Prog, class Node>
void connect(Mesh &mesh, const Node &src, const Node &dst, Prog &program, CoreCoord core,
             std::vector<uint32_t> &args) {
    if constexpr (requires { fabric::get_forwarding_link_indices(mesh, src, dst); }) {
        auto links = fabric::get_forwarding_link_indices(mesh, src, dst);
        fabric::append_fabric_connection_rt_args(mesh, src, dst, links.at(0), program, core, args);
    } else {
        auto links = fabric::get_forwarding_link_indices(src, dst);
        fabric::append_fabric_connection_rt_args(src, dst, links.at(0), program, core, args);
    }
}

Transfer::Transfer(std::shared_ptr<dist::MeshBuffer> input, std::shared_ptr<dist::MeshBuffer> output,
                   unsigned source_rank, unsigned destination_rank)
    : input_(std::move(input)), output_(std::move(output)) {
    if (!input_ || !output_ || input_->device() != output_->device() || source_rank == destination_rank)
        throw std::invalid_argument("invalid buffers or source");
    auto &mesh = *input_->device();
    if (mesh.shape().dims() != 2 || source_rank >= mesh.shape().mesh_size() ||
        destination_rank >= mesh.shape().mesh_size() ||
        fabric::GetFabricConfig() != fabric::FabricConfig::FABRIC_2D)
        throw std::invalid_argument("expected valid ranks on a 2D FABRIC_2D mesh");
    for (const auto &buffer : {input_, output_}) {
        if (buffer->global_layout() != dist::MeshBufferLayout::REPLICATED ||
            buffer->device_local_config().buffer_type != BufferType::DRAM ||
            buffer->get_reference_buffer()->buffer_layout() != TensorMemoryLayout::INTERLEAVED)
            throw std::invalid_argument("expected replicated interleaved DRAM storage");
    }
    const uint32_t page = input_->page_size();
    if (!page || page % 64 || page > 32768 || fabric::get_tt_fabric_max_payload_size_bytes() < 4096 ||
        page != output_->page_size() || !input_->device_local_size() || input_->device_local_size() % page ||
        output_->device_local_size() != input_->device_local_size())
        throw std::invalid_argument("expected matching whole, 64-byte aligned Fabric pages");
    const uint32_t pages = input_->num_pages();
    const auto cols = mesh.shape()[1];
    const dist::MeshCoordinate src(source_rank / cols, source_rank % cols);
    const dist::MeshCoordinate dst(destination_rank / cols, destination_rank % cols);
    const CoreCoord core{0, 0};
    const auto xy = mesh.worker_core_from_logical_core(core);
    auto cores = CoreRangeSet(CoreRange(core, core));
    [&]<class Mesh>(Mesh &device) {
        if constexpr (std::is_constructible_v<GlobalSemaphore, Mesh &, CoreRangeSet, uint32_t>)
            done_.emplace(device, cores, 0);
        else
            done_.emplace(&device, cores, 0);
    }(mesh);
    auto rx = CreateProgram();
    auto wait = CreateKernel(
        rx, KERNELS "unicast_rx.cpp", core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    SetRuntimeArgs(rx, wait, core, {uint32_t(done_->address()), 1u});
    workload_.add_program(dist::MeshCoordinateRange(dst), std::move(rx));

    auto tx = CreateProgram();
    CircularBufferConfig cb(8 * page, {{0, tt::DataFormat::RawUInt32}});
    CreateCircularBuffer(tx, core, cb.set_page_size(0, page));
    std::vector<uint32_t> read, write;
    TensorAccessorArgs(*input_).append_to(read);
    read.insert(read.end(), {1, pages, page});
    TensorAccessorArgs(*output_).append_to(write);
    write.insert(write.end(), {pages, page});
    auto reader = CreateKernel(tx, KERNELS "unicast_tx_reader_to_cb.cpp", core,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_0,
                                                  .noc = NOC::RISCV_0_default,
                                                  .compile_args = read});
    auto writer = CreateKernel(tx, KERNELS "unicast_tx_writer_cb_to_dst.cpp", core,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_1,
                                                  .noc = NOC::RISCV_1_default,
                                                  .compile_args = write});
    SetRuntimeArgs(tx, reader, core, {uint32_t(input_->address())});
    const auto target = mesh.get_fabric_node_id(dst);
    std::vector<uint32_t> args{
        uint32_t(output_->address()), *target.mesh_id, target.chip_id, uint32_t(xy.x), uint32_t(xy.y),
        uint32_t(done_->address())};
    connect(mesh, mesh.get_fabric_node_id(src), target, tx, core, args);
    SetRuntimeArgs(tx, writer, core, args);
    workload_.add_program(dist::MeshCoordinateRange(src), std::move(tx));
}

void Transfer::run() { dist::EnqueueMeshWorkload(input_->device()->mesh_command_queue(), workload_, true); }
} // namespace txccl
