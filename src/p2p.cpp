#include "p2p.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tt_metal.hpp>

namespace txccl {
using namespace tt::tt_metal;
namespace fabric = tt::tt_fabric;

// Older Metalium releases resolve connections in the default context.
template <class Mesh, class Node> auto routes(Mesh &mesh, const Node &src, const Node &dst) {
    if constexpr (requires { fabric::get_forwarding_link_indices(mesh, src, dst); })
        return fabric::get_forwarding_link_indices(mesh, src, dst);
    else
        return fabric::get_forwarding_link_indices(src, dst);
}

template <class Mesh, class Node>
void connect(Mesh &mesh, const Node &src, const Node &dst, uint32_t link, Program &program,
             tt::tt_metal::CoreCoord core, std::vector<uint32_t> &args) {
    if constexpr (requires { fabric::get_forwarding_link_indices(mesh, src, dst); })
        fabric::append_fabric_connection_rt_args(mesh, src, dst, link, program, core, args);
    else
        fabric::append_fabric_connection_rt_args(src, dst, link, program, core, args);
}

Transfer::Transfer(std::shared_ptr<dist::MeshBuffer> input, std::shared_ptr<dist::MeshBuffer> output,
                   unsigned source_rank, unsigned destination_rank, bool resident)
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
    const auto origin = mesh.get_fabric_node_id(src);
    const auto target = mesh.get_fabric_node_id(dst);
    const auto links = routes(mesh, origin, target);
    // The route list also includes the plane occupied by remote dispatch on N300.
    const size_t axis = src[0] == dst[0] ? 1 : 0;
    const bool local = mesh.get_device(src[0], src[1])->is_mmio_capable() &&
                       mesh.get_device(dst[0], dst[1])->is_mmio_capable();
    const char *mode = std::getenv("TT_METAL_SLOW_DISPATCH_MODE");
    const bool slow = mode && std::string_view(mode) == "1";
    if (resident && !slow)
        throw std::invalid_argument("resident senders require TT_METAL_SLOW_DISPATCH_MODE=1");
    const auto available =
        (local || slow)
            ? links.size()
            : fabric::experimental::get_number_of_available_routing_planes(mesh, axis, src[1 - axis]);
    links_ = std::min<uint32_t>(pages, std::min(links.size(), available));
    if (!links_ || links_ > mesh.compute_with_storage_grid_size().x)
        throw std::runtime_error("no usable Fabric route or too few workers");
    const tt::tt_metal::CoreCoord core{0, 0};
    const auto grid = mesh.compute_with_storage_grid_size();
    std::vector<tt::tt_metal::CoreCoord> positions;
    for (uint32_t i = 0; i < links_; ++i)
        positions.push_back({i * grid.x / links_, i * grid.y / links_});
    const tt::tt_metal::CoreRangeSet workers(positions);
    const auto xy = mesh.worker_core_from_logical_core(core);
    auto cores = workers;
    [&]<class Mesh>(Mesh &device) {
        if constexpr (std::is_constructible_v<GlobalSemaphore, Mesh &, tt::tt_metal::CoreRangeSet, uint32_t>)
            done_.emplace(device, cores, 0);
        else
            done_.emplace(&device, cores, 0);
    }(mesh);
    if (resident) {
        sender_ = mesh.get_device(src[0], src[1]);
        receiver_ = mesh.get_device(dst[0], dst[1]);
        positions_ = positions;
    } else {
        auto rx = CreateProgram();
        auto wait = CreateKernel(
            rx, KERNELS "unicast_rx.cpp", core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        SetRuntimeArgs(rx, wait, core, {uint32_t(done_->address()), links_});
        workload_.add_program(dist::MeshCoordinateRange(dst), std::move(rx));
    }

    auto tx = CreateProgram();
    CircularBufferConfig cb(8 * page, {{0, tt::DataFormat::RawUInt32}});
    CreateCircularBuffer(tx, workers, cb.set_page_size(0, page));
    std::vector<uint32_t> read, write;
    TensorAccessorArgs(*input_).append_to(read);
    read.insert(read.end(), {1, pages, page});
    TensorAccessorArgs(*output_).append_to(write);
    write.insert(write.end(), {pages, page});
    auto reader = CreateKernel(tx, KERNELS "unicast_tx_reader_to_cb.cpp", workers,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_0,
                                                  .noc = NOC::RISCV_0_default,
                                                  .compile_args = read});
    auto writer = CreateKernel(tx, KERNELS "unicast_tx_writer_cb_to_dst.cpp", workers,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_1,
                                                  .noc = NOC::RISCV_1_default,
                                                  .compile_args = write});
    // On N300 the last router also services UMD. A slightly smaller share
    // on that link reduced the tail time in the 256 MiB split sweep.
    const auto boundary = [&](uint32_t lane) -> uint32_t {
        if (slow && !local && links_ == 2 && lane == 1) {
            // Align repeated transfers to full four-page reader groups.
            const uint32_t unit = pages >= 8 && pages % 4 == 0 ? 4 : 1;
            return ((uint64_t(pages / unit) * 52 + 50) / 100) * unit;
        }
        return lane * (pages / links_) + std::min(lane, pages % links_);
    };
    const uint32_t command = resident ? uint32_t(done_->address()) : 0;
    for (uint32_t lane = 0; lane < links_; ++lane) {
        const auto worker = positions[lane];
        const uint32_t begin = boundary(lane);
        const uint32_t count = boundary(lane + 1) - begin;
        SetRuntimeArgs(tx, reader, worker, {uint32_t(input_->address()), begin, count, command});
        std::vector<uint32_t> args{
            uint32_t(output_->address()), *target.mesh_id, target.chip_id, uint32_t(xy.x), uint32_t(xy.y),
            uint32_t(done_->address()),   begin,           count,          command};
        connect(mesh, origin, target, links[lane], tx, worker, args);
        SetRuntimeArgs(tx, writer, worker, args);
    }
    workload_.add_program(dist::MeshCoordinateRange(src), std::move(tx));
}

// The same symmetric L1 allocation holds per-worker commands on the sender
// and the count of completed links on the receiver.
void Transfer::signal(uint32_t command) {
    std::vector<uint32_t> value{command};
    for (auto core : positions_)
        tt::tt_metal::detail::WriteToDeviceL1(sender_, core, done_->address(), value);
}

Transfer::~Transfer() {
    if (epoch_) {
        signal(3);
        dist::Finish(input_->device()->mesh_command_queue());
    }
}

void Transfer::start() {
    auto &queue = input_->device()->mesh_command_queue();
    if (!sender_) {
        dist::EnqueueMeshWorkload(queue, workload_, false);
        return;
    }
    if (!epoch_)
        dist::EnqueueMeshWorkload(queue, workload_, false);
    epoch_ = epoch_ == 1 ? 2 : 1;
    signal(epoch_);
}

void Transfer::finish() {
    if (!sender_) {
        dist::Finish(input_->device()->mesh_command_queue());
        return;
    }
    std::vector<uint32_t> count(1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    do {
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("timeout waiting for Fabric completion");
        tt::tt_metal::detail::ReadFromDeviceL1(receiver_, {0, 0}, done_->address(), 4, count);
        if (count[0] == links_)
            break;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    } while (true);
    count[0] = 0;
    tt::tt_metal::detail::WriteToDeviceL1(receiver_, {0, 0}, done_->address(), count);
}

void Transfer::run() {
    start();
    finish();
}

Channel::Channel(unsigned source_rank, unsigned destination_rank, bool resident)
    : source_(source_rank), destination_(destination_rank), resident_(resident) {
    if (source_ == destination_)
        throw std::invalid_argument("send and recv ranks must differ");
}

Channel::~Channel() {
    if (state_ == State::active)
        wait();
}

void Channel::send(std::shared_ptr<dist::MeshBuffer> input) {
    post(State::sent, std::move(input));
}

void Channel::recv(std::shared_ptr<dist::MeshBuffer> output) {
    post(State::received, std::move(output));
}

void Channel::post(State side, std::shared_ptr<dist::MeshBuffer> buffer) {
    if (state_ == State::active)
        throw std::logic_error("wait for the active transfer before posting another");
    if (state_ == side)
        throw std::logic_error("duplicate send or recv");
    if (!buffer || !buffer->device())
        throw std::invalid_argument("expected a device buffer");
    const auto &shape = buffer->device()->shape();
    if (source_ >= shape.mesh_size() || destination_ >= shape.mesh_size())
        throw std::invalid_argument("rank outside the mesh");
    if (state_ == State::idle) {
        pending_ = std::move(buffer);
        state_ = side;
        return;
    }

    // Consume the pair before validation so a failed match can be retried.
    state_ = State::idle;
    auto input = std::move(pending_);
    auto output = std::move(buffer);
    if (side == State::sent)
        std::swap(input, output);
    if (!plan_ || input != plan_->input_ || output != plan_->output_) {
        // Retire resident workers before allocating another semaphore on the queue.
        plan_.reset();
        plan_ = std::make_unique<Transfer>(std::move(input), std::move(output), source_, destination_, resident_);
    }
    plan_->start();
    state_ = State::active;
}

void Channel::wait() {
    if (state_ != State::active)
        throw std::logic_error("wait requires a matched send and recv");
    state_ = State::idle;
    plan_->finish();
}
} // namespace txccl
