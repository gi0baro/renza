#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Draw a fresh 64-bit random seed for --serve / --port requests that omit an explicit `seed`.
// Mixes std::random_device with steady_clock and a monotonic counter via SplitMix64 so
// rapid consecutive requests never collide even if std::random_device is 32-bit or coarse.
inline uint64_t nc_random_seed() {
    static std::atomic<uint64_t> counter{0};
    uint64_t x = 0;
    try {
        std::random_device rd;
        x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    const uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    x ^= t ^ (seq * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

}  // namespace strata::nemochonk
