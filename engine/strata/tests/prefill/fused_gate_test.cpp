// renza: STRATA_PF_FUSED as the native gate and requested() parse it, without a device.  Unset and "1" reach the device
// query, "0" is declined before it.  Empty is upstream's unset: native_supported's card-class default rule (the one
// reader of STRATA_PF_FUSED_SM40), which queries the device, and not requested().
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>

static bool queried = false;
static bool card_rule = false;
extern "C" cudaError_t __wrap_cudaGetDevice(int*) {
    queried = true;
    return cudaErrorNoDevice;
}
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
// moe_fused.cu's dev_info ignores cudaGetDevice's error: no card may answer for device 0.
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int) {
    *value = 0;
    return cudaErrorNoDevice;
}
extern "C" char* __real_getenv(const char* name);
extern "C" char* __wrap_getenv(const char* name) {
    if (std::strcmp(name, "STRATA_PF_FUSED_SM40") == 0) card_rule = true;
    return __real_getenv(name);
}

static bool native() { return strata::prefill::fused::native_supported(21, 20); }   // IQ3_S / IQ4_NL
static bool requested() { return strata::prefill::fused::requested(); }

struct Case {
    const char* gate;
    bool (*on)();
    const char* value;   // nullptr: unset
    bool query, rule;
};

static bool check(const Case& c) {
    // Each child gets the uninitialized switch caches.
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        if (c.value) setenv("STRATA_PF_FUSED", c.value, 1);
        else unsetenv("STRATA_PF_FUSED");
        unsetenv("STRATA_PF_FUSED_NATIVE");
        const bool on = c.on();
        if (!on && queried == c.query && card_rule == c.rule) _exit(0);
        std::fprintf(stderr, "%s, STRATA_PF_FUSED=%s: on=%d queried=%d card_rule=%d, want 0 %d %d\n", c.gate,
                     c.value ? c.value : "(unset)", on, queried, card_rule, c.query, c.rule);
        _exit(1);
    }
    int status;
    return waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main() {
    const Case cases[] = {
        {"native_supported", native, nullptr, true, false},
        {"native_supported", native, "1", true, false},
        {"native_supported", native, "0", false, false},
        {"native_supported", native, "", true, true},
        {"requested", requested, nullptr, true, false},
        {"requested", requested, "1", true, false},
        {"requested", requested, "0", false, false},
        {"requested", requested, "", false, false},
    };
    int failed = 0;
    for (const Case& c : cases) failed += !check(c);
    if (failed) return 1;
    std::puts("fused_gate_test: unset and 1 reached device setup in both gates, 0 in neither, empty only through the card rule");
    return 0;
}
