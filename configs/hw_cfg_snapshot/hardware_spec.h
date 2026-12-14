/**
 * @file hardware_spec.h
 * @brief Unified hardware parameter base (Hardware Parameters)
 *
 * Defines the data structures for the intrinsic hardware parameters shared across the
 * engines (TAE / DVE / VAE), together with a compile-time parameter table that can hold
 * several hardware versions and configurations.
 *
 * - Selecting a hardware configuration: see kDefaultHardwareId in hw_cfg.h
 * - Adding a hardware version: append a row to kHardwareSpecTable
 * - Adding a parameter: add the field to the matching sub-spec; the resulting compile
 *   errors then force every existing row to be completed
 *
 * C++17 compatible. Table rows use positional initialization, and every line carries a
 * field-name comment so that a misplaced value is easy to spot.
 */

#ifndef ASSEMBLER_HARDWARE_SPEC_H
#define ASSEMBLER_HARDWARE_SPEC_H

#include <cstdint>
#include <string_view>
#include "hw_cfg.h"

namespace assembler::hw {

// ========== Common information ==========

// Hardware version number, semantically aligned with TargetMetadata::IsaVersion
struct HardwareVersion {
    uint16_t major;
    uint16_t minor;
    uint16_t patch;

    constexpr bool operator==(const HardwareVersion& other) const noexcept {
        return major == other.major && minor == other.minor && patch == other.patch;
    }
    constexpr bool operator!=(const HardwareVersion& other) const noexcept {
        return !(*this == other);
    }
};

// Hardware identification
struct HardwareInfo {
    uint32_t hardware_id;        // Unique configuration ID, the lookup key; must not repeat
    std::string_view name;       // Human readable name, for logging and debugging only
    HardwareVersion version;     // Hardware version number
};

// ========== Sub-specs: intrinsic parameters per engine or subsystem ==========
// Number of slices per core. This is the single source of truth for the slice
// count across the slice-addressed engines (TAE/VAE/DMA); the assembler
// references it as hw::kNumSlices instead of defining its own constant.
constexpr uint32_t kNumSlices = 4;
// Memory parameters shared across the engines
struct MemorySpec {
    uint32_t l0_size_bytes;    //the same size per slice
    uint32_t l0_read_bw_bytes;   // Independent read port, bytes/cycle per slice
    uint32_t l0_write_bw_bytes;  // Independent write port, bytes/cycle per slice; adjacent to the read port
    uint32_t l0_bank_size_bytes;    // the same size per bank
    uint32_t l0_bank_num;    // the number of banks,
    uint32_t l0_alignment_size_bytes;    // L0 alignment size, bytes
    uint32_t l1_size_bytes;    // the same size per core
    uint32_t l1_bw_bytes;   // Shared read/write bandwidth, bytes/cycle per core
    uint32_t l1_bank_size_bytes;    // the same size per bank
    uint32_t l1_bank_num;    // the number of banks
    uint32_t l1_alignment_size_bytes;    // L1 alignment size, bytes
    uint32_t l0_base_addr[kNumSlices];   // L0 base address, offset program address
    uint32_t l1_base_addr;   // L1 base address, offset program address
    uint32_t l0_scale_buffer_size_bytes;   // scale buffer size in bytes
    uint32_t l0_scale_buffer_address;   // scale buffer address, offset program address
    uint32_t ddr_capacity_gb;   // Total external DDR capacity in GB
    uint32_t ddr_bw_bytes;      // Shared read/write bandwidth, bytes/cycle
    uint32_t ddr_latency_cycles;
    uint32_t slice_link_bw_bytes;    // Core-local slice direct path, bytes/cycle
    uint32_t tae_vae_link_bw_bytes;  // Intra-slice TAE-to-VAE direct path, bytes/cycle
    uint32_t tae_vae_online_fifo_size_bytes;     // Intra-slice TAE-to-VAE online FIFO total capacity, bytes (ping-pong: 2 * 64 * 32b = 512 B)
    uint32_t tae_vae_online_fifo_slot_bytes;     // Single ping-pong slot size, bytes (64 * 32b = 256 B)
    uint32_t tae_vae_online_fifo_slot_num;       // Ping-pong slot count (2)
    uint32_t tae_vae_online_fifo_slot_elements;  // Elements per ping-pong slot (64)
    uint32_t tae_vae_online_fifo_element_bits;   // Bit width per element (32)
};

// ========== HSU engine IDs (16-bit one-hot masks) ==========
// One-hot per engine. Broadcast within a fixed group selects several bits at
// once. kEngOthers is 0. As an HSU_Write ID, 0 is on-chip direct access, not
// a bit; bit 15 is VAE3. Values match the HSU RTL ID map in npu_hsu_defs.vh
// (2026-10-29: HSU_ID_LDM0=0 through HSU_ID_V3=15, HSU_NA=16).
enum HsuEngineId : uint16_t {
    kEngLdma0  = 0x0001, // LDMA0
    kEngLdSt   = kEngLdma0, // legacy name of LDMA0
    kEngLdma1  = 0x0002, // LDMA1
    kEngTrans  = 0x0004, // TRANS
    kEngDma0   = 0x0008, // DMA0
    kEngDma1   = 0x0010, // DMA1
    kEngDma2   = 0x0020, // DMA2
    kEngDma3   = 0x0040, // DMA3
    kEngTae0   = 0x0080, // TAE0
    kEngTae1   = 0x0100, // TAE1
    kEngTae2   = 0x0200, // TAE2
    kEngTae3   = 0x0400, // TAE3
    kEngDve    = 0x0800, // DVE
    kEngVae0   = 0x1000, // VAE0
    kEngVae1   = 0x2000, // VAE1
    kEngVae2   = 0x4000, // VAE2
    kEngVae3   = 0x8000, // VAE3
    kEngOthers = 0x0000, // As an HSU_Write ID, 0 is on-chip direct access
};

static_assert((kEngLdma0 | kEngLdma1 | kEngTrans) == 0x0007, "LDMA/TRANS broadcast group");
static_assert((kEngDma0 | kEngDma1 | kEngDma2 | kEngDma3) == 0x0078, "DMA broadcast group");
static_assert((kEngTae0 | kEngTae1 | kEngTae2 | kEngTae3) == 0x0780, "TAE broadcast group");
static_assert((kEngVae0 | kEngVae1 | kEngVae2 | kEngVae3) == 0xF000, "VAE broadcast group");
static_assert(kEngDve == 0x0800, "DVE is a single ID, not a broadcast group");
static_assert(kEngOthers == 0, "As an HSU_Write ID, 0 is on-chip direct access");

// TAE compute unit parameters
struct TaeSpec {
    uint32_t description_size_bytes;  // TAE engine Description size (4B index + 208B registers + 1024B LUT)
    uint16_t mac_rows;                // MAC array rows (W8A8 baseline)
    uint16_t mac_cols;                // MAC array columns (W8A8 baseline)
    uint16_t lut_depth;               // PPU LUT depth (256)
    uint32_t peak_macs_w4a4;          // Peak MACs/cycle per slice for W4A4 (2x W8A8)
    uint32_t peak_macs_w4a8;          // Peak MACs/cycle per slice for W4A8 (2x W8A8)
    uint32_t peak_macs_w4a16;         // Peak MACs/cycle per slice for W4A16 (1x W8A8)
    uint32_t peak_macs_w8a8;          // Peak MACs/cycle per slice for W8A8 (1x baseline = mac_rows * mac_cols)
    uint32_t peak_macs_w8a16;         // Peak MACs/cycle per slice for W8A16 (0.5x W8A8)
    uint32_t peak_macs_w16a16;        // Peak MACs/cycle per slice for W16A16 (0.25x W8A8; INT16/FP16/BF16)
};

// DVE compute unit parameters (reserved placeholder: DMA channel count, burst alignment, etc.)
struct DveSpec {};

// VAE compute unit parameters (reserved placeholder: vector unit width, etc.)
struct VaeSpec {};

// ========== Unified base per core==========

struct HardwareSpec {
    HardwareInfo info;
    MemorySpec memory;
    TaeSpec tae;
    DveSpec dve;
    VaeSpec vae;
};

// ========== Parameter table ==========

// Each hardware configuration lives in its own file named
// hardware_spec_<hardware_id>.h, which defines one inline constexpr
// HardwareSpec instance (kHardwareSpec_<hardware_id>). Adding a hardware
// version means adding such a file and listing its instance below. Adding a
// parameter means adding a field to the matching sub-spec; the resulting
// compile errors then force every instance file to be completed.
#include "hardware_spec_0x0001_0001.h"

inline constexpr HardwareSpec kHardwareSpecTable[] = {
    kHardwareSpec_0x0001_0001,
};

// Compile-time constraint: hardware_id must be unique within the table (constexpr O(n^2) scan)
constexpr bool check_hardware_id_unique() noexcept {
    constexpr size_t n = sizeof(kHardwareSpecTable) / sizeof(kHardwareSpecTable[0]);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (kHardwareSpecTable[i].info.hardware_id ==
                kHardwareSpecTable[j].info.hardware_id) {
                return false;
            }
        }
    }
    return true;
}
static_assert(check_hardware_id_unique(),
              "kHardwareSpecTable contains a duplicate hardware_id");

// ========== Lookup interface ==========

// Look up by hardware_id, returning nullptr when not found. constexpr, so it can be
// evaluated at compile time.
constexpr const HardwareSpec* find_spec_by_id(uint32_t hardware_id) noexcept {
    for (const auto& spec : kHardwareSpecTable) {
        if (spec.info.hardware_id == hardware_id) {
            return &spec;
        }
    }
    return nullptr;
}

// Engine kind selector for get_engine_id(). Engines marked "slice-addressed"
// exist once per slice (0..3) and take the slice index as their instance id.
enum class HsuEngine : uint8_t {
    LdSt,  // LDMA0; the name kept for existing callers
    Trans, // TRANS, single engine
    Dma,   // DMA0~DMA3, slice-addressed
    Tae,   // TAE0~TAE3, slice-addressed
    Dve,   // DVE, single engine
    Vae,   // VAE0~VAE3, slice-addressed
    Ldma1, // LDMA1, single engine
};

// Resolve the one-hot HSU engine ID from the HsuEngineId mapping above. For a
// slice-addressed engine the instance ID is the base bit shifted by the slice
// (id << slice_id); single engines return their fixed bit. Software uses this
// one function and never hardcodes engine IDs. kEngOthers is 0; as an
// HSU_Write ID, 0 is on-chip direct access, not a HsuEngine.
constexpr uint16_t get_engine_id(HsuEngine engine, uint32_t slice_id) noexcept {
    switch (engine) {
        case HsuEngine::LdSt:  return kEngLdma0;
        case HsuEngine::Ldma1: return kEngLdma1;
        case HsuEngine::Trans: return kEngTrans;
        case HsuEngine::Dma:   return static_cast<uint16_t>(kEngDma0 << slice_id);
        case HsuEngine::Tae:   return static_cast<uint16_t>(kEngTae0 << slice_id);
        case HsuEngine::Dve:   return kEngDve;
        case HsuEngine::Vae:   return static_cast<uint16_t>(kEngVae0 << slice_id);
    }
    return 0xFFFF; // unreachable: every enumerator above is handled; 0xFFFF is not
                   // a legal mask. kEngOthers stays 0; as an HSU_Write ID, 0 is
                   // on-chip direct access
}

} // namespace assembler::hw

namespace assembler {

// Unified query interface: returns the full parameter set of the hardware selected by
// kDefaultHardwareId in hw_cfg.h. Bound at compile time with no runtime cost; a
// kDefaultHardwareId that is absent from the table is a compile error.
inline const hw::HardwareSpec& get_hardware_spec() noexcept {
    // Compile-time binding: kDefaultHardwareId must exist in the parameter table.
    constexpr const hw::HardwareSpec* spec =
        hw::find_spec_by_id(hw::kDefaultHardwareId);
    static_assert(spec != nullptr,
                  "kDefaultHardwareId in hw_cfg.h is not present in kHardwareSpecTable");
    return *spec;
}

} // namespace assembler

#endif // ASSEMBLER_HARDWARE_SPEC_H
