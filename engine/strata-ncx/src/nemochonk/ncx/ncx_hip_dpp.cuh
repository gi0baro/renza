// ncx_hip_dpp.cuh - RDNA2 lane exchange for the warp reductions and Walsh-Hadamard transforms.
//
// HIP's __shfl_xor is ds_bpermute_b32: a trip through the LDS pipeline for every exchange. The kernels here only exchange lanes at a constant
// power-of-two distance, which gfx10.3 does in the register file (v_permlanex16 / v_permlane16 / dpp8). The value received is the same, so every
// result is bit-identical; a distance the compiler cannot prove constant, another width or another type keeps HIP's own path.
// Include after the hip_compat headers. NCX_HIP_DPP=0 at compile time leaves __shfl_xor_sync alone.
#pragma once
#ifndef NCX_HIP_DPP
#define NCX_HIP_DPP 1
#endif
