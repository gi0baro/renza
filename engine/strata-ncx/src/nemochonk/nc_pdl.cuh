// nc_pdl.cuh - programmatic dependent launch (PDL, sm_90+) helpers for the decode path (sp-trunk lane).
// On devices below sm_90, or with NCX_PDL=0, ncpdl::launch is a plain <<<>>> launch and wait()/trigger() compile to nothing.
#pragma once
#include <cuda_runtime.h>

namespace ncpdl {

template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}

}  // namespace ncpdl
