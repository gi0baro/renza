// engine/src/nemochonk/nc_elastic.hpp - Per-GPU CUDA Virtual Memory Management (VMM) for Elastic VRAM (--elastic).
// Reserves fixed virtual address ranges for DSA KV caches and MoE expert pools on each GPU,
// dynamically borrowing 2 MiB physical chunks from tail MoE expert slots as context grows
// and returning them on reset_state().
#pragma once


#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcVmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const NcVmmApi& get() {
        static NcVmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

inline uint64_t nc_vmm_granularity(int dev_id) {
    const auto& a = NcVmmApi::get();
    if (!a.ok) return 0;
    int vmm = 0;
    if (a.dev_attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice)dev_id) != CUDA_SUCCESS || !vmm)
        return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    size_t g = 0;
    if (a.get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return 0;
    return (uint64_t)g;
}

}  // namespace strata::nemochonk
