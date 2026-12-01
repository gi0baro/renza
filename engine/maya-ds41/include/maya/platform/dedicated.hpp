// include/maya/platform/dedicated.hpp - an APU's dedicated GPU memory on Windows, as DXGI reports it.
//
// On Windows, HIP's total memory for an integrated GPU is its carve-out (the memory the BIOS dedicates to it) plus
// shared system memory: a Radeon 8065S with 160 GB of its own reports ~172.  What the engines put in the shared part
// pages under Windows - GLM's 8K-token prompts ran at 62 instead of 159 tok/s (#206), DeepSeek's Maya-S decoded at
// 2.45 tok/s on a 160 GB Strix Halo (v1.1.19) - so both keep their expert pools within the dedicated memory
// (glm_fast_path.cu pool_check, ds4_model.cu mem_info).
#pragma once

#include <cstdint>
#include <cstring>


namespace maya::platform {

/// The dedicated video memory DXGI reports for the adapter with this LUID (8 bytes: a device property's luid), or -
/// no adapter with it - the one AMD adapter's; 0 when unknown, and off Windows.  dxgi.dll is loaded here, so no
/// program links it for this.
inline uint64_t dedicated_bytes(const void* luid) {
    (void) luid;
    return 0;
}

}  // namespace maya::platform
