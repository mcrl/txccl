#pragma once
#include <memory>
#include <optional>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/global_semaphore.hpp>

namespace txccl {
namespace dist = tt::tt_metal::distributed;

// Reusable blocking transfer between two row-major ranks on a 2D Fabric mesh.
// Keep the mesh open and serialize calls until this object is destroyed.
class Transfer {
  public:
    Transfer(std::shared_ptr<dist::MeshBuffer> input, std::shared_ptr<dist::MeshBuffer> output,
             unsigned source_rank, unsigned destination_rank);
    void run();
    uint32_t link_count() const { return links_; }

  private:
    uint32_t links_;
    std::shared_ptr<dist::MeshBuffer> input_, output_;
    std::optional<tt::tt_metal::GlobalSemaphore> done_;
    dist::MeshWorkload workload_;
};
} // namespace txccl
