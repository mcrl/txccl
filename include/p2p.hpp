#pragma once
#include <memory>
#include <optional>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/global_semaphore.hpp>
#include <vector>

namespace txccl {
namespace dist = tt::tt_metal::distributed;

// Reusable blocking transfer between two row-major ranks on a 2D Fabric mesh.
// Keep the mesh open and serialize calls until this object is destroyed.
class Transfer {
  public:
    Transfer(std::shared_ptr<dist::MeshBuffer> input, std::shared_ptr<dist::MeshBuffer> output,
             unsigned source_rank, unsigned destination_rank, bool resident = false);
    ~Transfer();
    Transfer(const Transfer &) = delete;
    Transfer &operator=(const Transfer &) = delete;
    void run();
    uint32_t link_count() const { return links_; }

  private:
    friend class Channel;
    void start();
    void finish();
    void signal(uint32_t command);
    tt::tt_metal::IDevice *sender_ = nullptr, *receiver_ = nullptr;
    std::vector<tt::tt_metal::CoreCoord> positions_;
    uint32_t epoch_ = 0;
    uint32_t links_;
    std::shared_ptr<dist::MeshBuffer> input_, output_;
    std::optional<tt::tt_metal::GlobalSemaphore> done_;
    dist::MeshWorkload workload_;
};

// One directed rank pair on a single host. Post in either order. The
// second post launches the transfer and wait() completes it. Serialize
// calls and keep both buffers unmodified until completion.
class Channel {
  public:
    Channel(unsigned source_rank, unsigned destination_rank, bool resident = false);
    ~Channel();
    Channel(const Channel &) = delete;
    Channel &operator=(const Channel &) = delete;

    void send(std::shared_ptr<dist::MeshBuffer> input);
    void recv(std::shared_ptr<dist::MeshBuffer> output);
    void wait();
    uint32_t link_count() const { return plan_ ? plan_->link_count() : 0; }

  private:
    enum class State { idle, sent, received, active };
    void post(State side, std::shared_ptr<dist::MeshBuffer> buffer);
    const unsigned source_, destination_;
    const bool resident_;
    State state_ = State::idle;
    std::shared_ptr<dist::MeshBuffer> pending_;
    std::unique_ptr<Transfer> plan_;
};
} // namespace txccl
