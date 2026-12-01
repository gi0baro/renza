// include/maya/kernels/lane_xor.hpp - a 32-lane warp's value from lane ^ M, in registers on RDNA.
//
// HIP compiles __shfl_xor_sync to ds_bpermute_b32: an LDS round trip for every step of a warp sum, five dependent
// ones a sum.  On RDNA (gfx10 and later, 32-lane waves) the same value moves in registers: DPP quad_perm for 1 and 2,
// row_xmask for 4 and 8, v_permlanex16 for 16 (exl3.cu's xor_lane, commit 1662a28).  The same value is moved, so a sum
// built from it keeps its order of operations and its bits.  For whole-warp calls only (every lane active), which is
// what __shfl_xor_sync(0xffffffffu, ...) already asks for.  MAYA_XOR_BPERMUTE keeps the shuffle; CUDA, wave64 HIP
// builds and older AMD GPUs take the shuffle as before.
#pragma once

template <int M>
__device__ __forceinline__ float maya_lane_xor(float v) {
    return __shfl_xor_sync(0xffffffffu, v, M);
}
