// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
// TXCCL: packet_header_pool.h selects the packet header for the installed SDK.
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/tensor_accessor_args.h"

using namespace tt;
using namespace tt::tt_fabric;

//
// Writer (fabric sender) kernel — sends pages from CB c_0 to the dst device.
// Per page: wait for one CB page → build header to dst → send payload → send header.
// After all pages: flush, then atomic-inc the receiver’s global semaphore (completion signal).
//
// CT args:
//   0: TOTAL_PAGES
//   1: PAGE_SIZE
//
// RT args (must match host):
//   0: dst_base       (u32)  // receiver buffer base (L1 offset or DRAM base)
//   1: dst_mesh_id    (u32)  // logical (truncated to u16)
//   2: dst_dev_id     (u32)  // logical (truncated to u16)
//   3: rx_noc_x       (u32)  // receiver worker XY
//   4: rx_noc_y       (u32)
//   5: sem_l1_addr    (u32)  // receiver L1 semaphore address

void kernel_main() {
    constexpr auto ta_args = TensorAccessorArgs<0>();
    constexpr uint32_t CTA_BASE = ta_args.next_compile_time_args_offset();

    constexpr uint32_t PAGE_SIZE = get_compile_time_arg_val(CTA_BASE + 1);
    constexpr uint32_t CB_ID = tt::CBIndex::c_0;

    size_t idx = 0;
    const uint32_t dst_base = get_arg_val<uint32_t>(idx++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(idx++));
    const uint16_t dst_dev_id = static_cast<uint16_t>(get_arg_val<uint32_t>(idx++));
    const uint32_t rx_noc_x = get_arg_val<uint32_t>(idx++);
    const uint32_t rx_noc_y = get_arg_val<uint32_t>(idx++);
    const uint32_t sem_l1_addr = get_arg_val<uint32_t>(idx++);

    const uint32_t begin = get_arg_val<uint32_t>(idx++);
    const uint32_t TOTAL_PAGES = get_arg_val<uint32_t>(idx++);

    const uint32_t command = get_arg_val<uint32_t>(idx++);

    // Build a fabric send adapter from the runtime args that the host packed.
    // Needed before sending over fabric: binds this core to a specific routing/link.
    auto sender = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(idx);

    // TEMP (2D API): manual packet header. Post-uplift this becomes implicit.
    volatile tt_l1_ptr PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();

    // Fabric route setup (temporary 2D API):
    // Program a fixed unicast route to (dst_mesh_id, dst_dev_id). Dynamic routing is not
    // supported in this path (see guard below). This API will change soon. The future 2D
    // interface will mirror the 1D style. See linear/api.h for the reference shape.
    auto mh = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(header);
    (void)fabric_set_unicast_route(mh, /*dst_dev_id=*/dst_dev_id, /*dst_mesh_id=*/dst_mesh_id);

    sender.open<true>();

    const auto dst_acc = TensorAccessor(ta_args, /*bank_base=*/dst_base);

    // TXCCL: both RISC cores observe the same alternating command.
    // No command address means a single normal mesh enqueue.
    for (uint32_t epoch = 1; ; epoch = 3 - epoch) {
        if (command) {
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(command);
            uint32_t value;
            do {
                invalidate_l1_cache();
                value = *flag;
                if (value == 3) break;
            } while (value != epoch);
            if (value == 3) break;
        }
        for (uint32_t i = 0; i < TOTAL_PAGES; ++i) {
            cb_wait_front(CB_ID, 1);
            const uint32_t src_l1_addr = get_read_ptr(CB_ID);

            // TXCCL: keep the DRAM page layout, splitting large pages into
            // aligned packets. A local flush protects both header and CB reuse
            // without waiting for a round trip for every packet.
            constexpr uint32_t packet = 4096;
            const uint64_t base = dst_acc.get_noc_addr(begin + i, 0, 0);
            for (uint32_t offset = 0; offset < PAGE_SIZE; offset += packet) {
                const uint32_t remaining = PAGE_SIZE - offset;
                const uint32_t bytes = remaining < packet ? remaining : packet;
                sender.wait_for_empty_write_slot();
                header->to_noc_unicast_write(NocUnicastCommandHeader{base + offset}, bytes);
                sender.send_payload_without_header_non_blocking_from_address(src_l1_addr + offset, bytes);
                sender.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
            }
            cb_pop_front(CB_ID, 1);
        }

        noc_async_writes_flushed();

        // Final signal: bump receiver semaphore so the receiver kernel exits.
        // In this benchmark we always have a completion semaphore.
        ASSERT(sem_l1_addr != 0);

        const uint64_t sem_noc = safe_get_noc_addr(rx_noc_x, rx_noc_y, sem_l1_addr, /*NOC_INDEX=*/0);

        (void)fabric_set_unicast_route(mh, /*dst_dev_id=*/dst_dev_id, /*dst_mesh_id=*/dst_mesh_id);
        header->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader(sem_noc, /*inc=*/1));

        sender.wait_for_empty_write_slot();
        sender.send_payload_flush_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));

        if (!command) break;
    }
    sender.close();
}
