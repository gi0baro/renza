#pragma once

namespace maya::kernels::cpu {

/// AVX2 + FMA, with the OS saving the YMM state (the AVX2 kernels' gate).
bool cpu_avx2_ok();
}  // namespace maya::kernels::cpu
