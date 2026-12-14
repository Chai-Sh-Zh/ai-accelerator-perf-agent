/**
 * @file hw_cfg.h
 * @brief Hardware configuration selection
 *
 * To switch the target hardware, change kDefaultHardwareId in this file and rebuild.
 * The valid hardware_id values are the entries of kHardwareSpecTable in hardware_spec.h.
 */

#ifndef ASSEMBLER_HW_CFG_H
#define ASSEMBLER_HW_CFG_H

#include <cstdint>

#include "address_map.h"

namespace assembler::hw {

// ID of the hardware configuration selected for this build. Must exist in kHardwareSpecTable.
inline constexpr uint32_t kDefaultHardwareId = 0x0001'0001;

} // namespace assembler::hw

#endif // ASSEMBLER_HW_CFG_H
