/**
 * @file hardware_spec_0x0001_0001.h
 * @brief HardwareSpec instance for configuration 0x0001'0001
 *
 * One file per hardware configuration: this file holds the single
 * HardwareSpec instance of the 0x0001'0001 configuration, which
 * hardware_spec.h collects into kHardwareSpecTable. It is included by
 * hardware_spec.h right after the struct definitions; do not include it
 * directly.
 *
 * C++17 positional initialization, with a field-name comment on every line.
 */

// 0x0001'0001 : typical configuration, per the Software Visible Hardware
// Architecture document, sections 1.4, 1.5, 4 and 5.1.
// System configuration: 1 Core = 4 Slices, 1.0 GHz.
inline constexpr HardwareSpec kHardwareSpec_0x0001_0001 = {
    {0x0001'0001, "NPU-A1-Typical-4Slice", {1, 0, 0}}, // info: hardware_id, name, version
    {/*l0_size_bytes*/512 * 1024,                      // section 4.2: L0 512KB per Slice
     /*l0_read_bw_bytes*/320,                           // Independent L0 read port per Slice
     /*l0_write_bw_bytes*/256,                          // Independent L0 write port per Slice
     /*l0_bank_size_bytes*/64,                 // section 4.2: L0 64 bytes per bank
     /*l0_bank_num*/16,                               // section 4.2: L0 16 banks per slice
     /*l0_alignment_size_bytes*/64*1024,                    // L0 allocation alignment, bytes
     /*l1_size_bytes*/4 * 1024 * 1024,                 // section 4.1: L1 4MB, shared per Core
     /*l1_bw_bytes*/1024,                              // Shared L1 read/write bandwidth, bytes/cycle per Core
     /*l1_bank_size_bytes*/64,                 // section 4.2: L1 64 bytes per bank
     /*l1_bank_num*/16,                               // section 4.2: L1 16 banks per core
     /*l1_alignment_size_bytes*/64,                    // L1 allocation alignment, bytes
     /*l0_base_addr*/{0x100000, 0x200000, 0x300000, 0x400000}, // S0~S3_L0: 0x0010_0000..0x0040_0000
     /*l1_base_addr*/0x800000,                                 // CORE_L1 @ 0x0080_0000 (4MB)
    /*l0_scale_buffer_size_bytes*/32*1024,                     // per-slice L0 scale: 32KB
     /*l0_scale_buffer_address*/0x180000,               // S0_L0_SCALE; per slice = l0_base + 0x80000
     /*ddr_capacity_gb*/64,                            // Total external DDR capacity
     /*ddr_bw_bytes*/128,                              // Shared DDR read/write bandwidth
     /*ddr_latency_cycles*/1024,
     /*slice_link_bw_bytes*/128,                       // Core-local Slice direct path
     /*tae_vae_link_bw_bytes*/128,                     // Intra-Slice TAE -> VAE direct link bandwidth, bytes/cycle
     /*tae_vae_online_fifo_size_bytes*/512,            // Intra-Slice TAE -> VAE online FIFO total capacity (2 * 256 B)
     /*tae_vae_online_fifo_slot_bytes*/256,            // Single ping-pong buffer size (64 elements * 32 bits)
     /*tae_vae_online_fifo_slot_num*/2,                // Ping-pong buffer count
     /*tae_vae_online_fifo_slot_elements*/64,          // Elements per ping-pong buffer
     /*tae_vae_online_fifo_element_bits*/32},          // Bits per element
    {1236,                                             // tae: description_size_bytes
                                                       // (index 4B + registers 208B + LUT 1024B)
     /*mac_rows*/64, /*mac_cols*/64,                   // section 5.1.1: 64x64 MAC array
     256,                                              // lut_depth: PPU LUT depth (256 * 4B = 1024B inline)
     /*peak_macs_w4a4*/8192,                           // section 5.1.1: 2x W8A8 (16 TOPS/slice, 64 TOPS/4 slices @1 GHz)
     /*peak_macs_w4a8*/8192,                           // section 5.1.1: 2x W8A8 (16 TOPS/slice, 64 TOPS/4 slices @1 GHz)
     /*peak_macs_w4a16*/4096,                          // section 5.1.1: 1x W8A8 (8 TOPS/slice, 32 TOPS/4 slices @1 GHz)
     /*peak_macs_w8a8*/4096,                           // section 5.1.1: 1x baseline (8 TOPS/slice, 32 TOPS/4 slices @1 GHz)
     /*peak_macs_w8a16*/2048,                          // section 5.1.1: 0.5x W8A8 (4 TOPS/slice, 16 TOPS/4 slices @1 GHz)
     /*peak_macs_w16a16*/1024,                         // section 5.1.1: 0.25x W8A8 (2 TOPS/slice, 8 TOPS/4 slices @1 GHz; INT16/FP16/BF16)
     },
    {},                                                // dve (reserved placeholder)
    {},                                                // vae (reserved placeholder)
};

// SRAM origins in this instance are the core-window offsets of the same rows.
static_assert(kHardwareSpec_0x0001_0001.memory.l0_base_addr[0] == kRegion_S0_L0.offset, "S0_L0");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_base_addr[1] == kRegion_S1_L0.offset, "S1_L0");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_base_addr[2] == kRegion_S2_L0.offset, "S2_L0");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_base_addr[3] == kRegion_S3_L0.offset, "S3_L0");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_size_bytes == kRegion_S0_L0.size_bytes, "L0 size");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_size_bytes == kRegion_S1_L0.size_bytes, "L0 size");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_size_bytes == kRegion_S2_L0.size_bytes, "L0 size");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_size_bytes == kRegion_S3_L0.size_bytes, "L0 size");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_scale_buffer_address == kRegion_S0_L0_SCALE.offset, "S0_L0_SCALE");
static_assert(kHardwareSpec_0x0001_0001.memory.l0_scale_buffer_size_bytes == kRegion_S0_L0_SCALE.size_bytes, "L0 scale size");
static_assert(kHardwareSpec_0x0001_0001.memory.l1_base_addr == kRegion_CORE_L1.offset, "CORE_L1");
static_assert(kHardwareSpec_0x0001_0001.memory.l1_size_bytes == kRegion_CORE_L1.size_bytes, "L1 size");

// Intra-slice TAE -> VAE online FIFO geometry (ping-pong: 2 * 64 elements * 32 bits = 512 B).
static_assert(kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_slot_bytes ==
              kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_slot_elements *
              kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_element_bits / 8u,
              "TAE -> VAE online FIFO slot bytes");
static_assert(kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_size_bytes ==
              kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_slot_num *
              kHardwareSpec_0x0001_0001.memory.tae_vae_online_fifo_slot_bytes,
              "TAE -> VAE online FIFO total bytes");

// TAE peak MAC ratios relative to the W8A8 baseline (hardware/tae.md §5.1.1).
static_assert(kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8 ==
              static_cast<uint32_t>(kHardwareSpec_0x0001_0001.tae.mac_rows) *
              kHardwareSpec_0x0001_0001.tae.mac_cols, "TAE W8A8 baseline");
static_assert(kHardwareSpec_0x0001_0001.tae.peak_macs_w4a4 ==
              2u * kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8, "TAE W4A4 = 2x W8A8");
static_assert(kHardwareSpec_0x0001_0001.tae.peak_macs_w4a8 ==
              2u * kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8, "TAE W4A8 = 2x W8A8");
static_assert(kHardwareSpec_0x0001_0001.tae.peak_macs_w4a16 ==
              kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8, "TAE W4A16 = 1x W8A8");
static_assert(2u * kHardwareSpec_0x0001_0001.tae.peak_macs_w8a16 ==
              kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8, "TAE W8A16 = 0.5x W8A8");
static_assert(4u * kHardwareSpec_0x0001_0001.tae.peak_macs_w16a16 ==
              kHardwareSpec_0x0001_0001.tae.peak_macs_w8a8, "TAE W16A16 = 0.25x W8A8");
