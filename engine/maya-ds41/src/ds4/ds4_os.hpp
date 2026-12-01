// src/ds4/ds4_os.hpp - the few OS services maya-ds4 needs, on Linux and on Windows: files read at an offset and
// mapped read-only (the experts read in place), page-cache hints, anonymous host memory on a NUMA node, thread pinning,
// each NUMA node's physical cores, the RAM this process can still get.  (On Windows as src/core/expert_source.cpp
// does it for GLM: no FILE_FLAG_RANDOM_ACCESS - the page cache must keep what it read.)
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace maya::ds4::os {

using fd_t = intptr_t;
constexpr fd_t kBadFd = -1;


/// A file opened for reading (kBadFd: it could not be).
inline fd_t open_ro(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// The same file opened for unbuffered reads (Linux: O_DIRECT - no page cache, the disk straight into the buffer;
/// kBadFd where the filesystem refuses it, or on Windows, whose unbuffered reads of a mapped file take a slow path)
inline fd_t open_direct(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// [off, off + n) through an unbuffered descriptor into dst, a kDirectAlign-aligned buffer of at least
/// direct_span(off, n) bytes: the file read from off rounded down, so the bytes land at dst + (off % kDirectAlign).
/// False if a read fails (the caller reads buffered instead, the same bytes). A descriptor whose read the system
/// refused (any errno but EFAULT) takes no more unbuffered reads - each later call returns false at once - and the first
/// refusal is logged with its errno and file. EFAULT (#1076) is the destination's doing, memory O_DIRECT cannot pin:
/// that call alone returns false (logged once) and the descriptor keeps its unbuffered reads.
constexpr uint64_t kDirectAlign = 4096;
inline uint64_t direct_span(uint64_t off, uint64_t n) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), a1 = (off + n + kDirectAlign - 1) & ~(kDirectAlign - 1);
    return a1 - a0;
}
struct DirectRefused {
    std::mutex mu;
    std::vector<int> fds;      // (the refused descriptors)
    std::atomic<int> n{0};     // (their count: 0 - the reads take no lock)
    bool said = false;
    std::atomic<bool> said_dst{false};   // (the EFAULT line: once)
};
inline DirectRefused& direct_refused() {
    static DirectRefused r;
    return r;
}
inline bool direct_is_refused(int fd) {
    DirectRefused& r = direct_refused();
    if (r.n.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(r.mu);
    return std::find(r.fds.begin(), r.fds.end(), fd) != r.fds.end();
}
inline void direct_refuse(int fd, int err) {
    DirectRefused& r = direct_refused();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (std::find(r.fds.begin(), r.fds.end(), fd) != r.fds.end()) return;
        r.fds.push_back(fd);
        r.n.store((int) r.fds.size(), std::memory_order_release);
        if (r.said) return;
        r.said = true;
    }
    char link[48], path[4096];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t k = ::readlink(link, path, sizeof path - 1);
    path[k > 0 ? (size_t) k : 0] = '\0';
    std::fprintf(stderr, "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - a file whose unbuffered "
                 "read is refused is read through the page cache from then on (the same bytes)\n",
                 k > 0 ? path : link, err, std::strerror(err));
}
inline void direct_forget(int fd) {   // (the descriptor closed: its number may name another file next)
    DirectRefused& r = direct_refused();
    if (r.n.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(r.mu);
    r.fds.erase(std::remove(r.fds.begin(), r.fds.end(), fd), r.fds.end());
    r.n.store((int) r.fds.size(), std::memory_order_release);
}
inline bool pread_direct(fd_t f, void* dst, uint64_t n, uint64_t off) {
    if (direct_is_refused((int) f)) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = ::pread((int) f, p + got, (size_t) std::min<uint64_t>(need - got, 1ull << 30), (off_t) (a0 + got));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            if (errno == EFAULT) {   // the destination's doing (memory O_DIRECT cannot pin), not the file's: this call only, the descriptor keeps its unbuffered reads
                if (!direct_refused().said_dst.exchange(true))
                    std::fprintf(stderr, "ds4: an unbuffered (O_DIRECT) read was refused with EFAULT: the destination memory cannot be pinned "
                                 "by O_DIRECT (a hipHostMalloc staging buffer, say) - that read goes through the page cache (the same bytes), "
                                 "the file's other unbuffered reads go on\n");
                return false;
            }
            direct_refuse((int) f, errno);
            return false;
        }
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
}
/// Read an arbitrarily aligned expert span through O_DIRECT into a reusable aligned staging buffer,
/// then copy its exact bytes to the NUMA destination. A failure leaves the caller to use buffered I/O.
inline bool copy_direct(fd_t f, uint64_t off, uint64_t n, void* dst, std::vector<uint8_t>& staging) {
    if (f == kBadFd || n == 0 || off > UINT64_MAX - n || off + n > (uint64_t) INT64_MAX - kDirectAlign) return false;
    const uint64_t span = direct_span(off, n);
    if (span > SIZE_MAX - kDirectAlign) return false;
    staging.resize((size_t) span + kDirectAlign);
    auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(staging.data()) + kDirectAlign - 1) & ~(uintptr_t)(kDirectAlign - 1));
    if (!pread_direct(f, aligned, n, off)) return false;
    std::memcpy(dst, aligned + off % kDirectAlign, (size_t) n);
    return true;
}

/// Windows: the file opened for unbuffered reads (FILE_FLAG_NO_BUFFERING), for a file no view of this process maps -
/// unbuffered reads of a mapped file take a slow path there (open_direct); kBadFd elsewhere
inline fd_t open_unbuffered(const std::string& path) {
    (void) path;
    return kBadFd;
}
/// [off, off + n) through open_unbuffered's handle (one thread's) into buf, kDirectAlign-aligned and at least
/// direct_span(off, n) bytes: the bytes land at buf + off % kDirectAlign
inline bool pread_unbuffered_aligned(fd_t f, void* buf, uint64_t n, uint64_t off, uint64_t alignment) {
    (void) f, (void) buf, (void) n, (void) off, (void) alignment;
    return false;
}
inline bool pread_unbuffered(fd_t f, void* buf, uint64_t n, uint64_t off) {
    return pread_unbuffered_aligned(f, buf, n, off, kDirectAlign);
}
/// The same file opened for reads from many threads at once (Windows runs the reads of a synchronous handle one at a
/// time, so an overlapped one; Linux: a plain descriptor, pread is concurrent anyway)
inline fd_t open_par(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// n bytes at off through open_par's handle (any thread, concurrently)
inline bool pread_par(fd_t f, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread((int) f, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
        if (r <= 0) return false;
        p += r, off += (uint64_t) r, n -= (uint64_t) r;
    }
    return true;
}
/// `from` renamed to `to`, replacing `to` if it exists (rename(2) does; Windows' rename fails on an existing file, so
/// MoveFileExW with MOVEFILE_REPLACE_EXISTING)
inline bool replace_file(const std::string& from, const std::string& to) {
    return std::rename(from.c_str(), to.c_str()) == 0;
}
inline void close_fd(fd_t f) {
    if (f == kBadFd) return;
    direct_forget((int) f);
    ::close((int) f);
}
inline uint64_t file_size(fd_t f) {
    struct stat sb;
    return ::fstat((int) f, &sb) == 0 && sb.st_size > 0 ? (uint64_t) sb.st_size : 0;
}
/// n bytes at offset off into dst (any thread, concurrently); false if the file ends first or a read fails.
inline bool pread_full(fd_t f, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const uint64_t want = std::min<uint64_t>(n, 1ull << 30);
        const ssize_t rr = ::pread((int) f, p, (size_t) want, (off_t) off);
        if (rr <= 0) return false;
        const uint64_t r = (uint64_t) rr;
        p += r, off += r, n -= r;
    }
    return true;
}
/// The whole file mapped read-only (nullptr: it could not be).
inline void* map_ro(fd_t f, uint64_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, (int) f, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void unmap(void* p, uint64_t bytes) {
    if (p == nullptr) return;
    ::munmap(p, (size_t) bytes);
}
/// Demote [p, p + n)'s whole interior pages of this process's working set to the standby list (Windows: VirtualUnlock
/// on unlocked pages removes them from the working set even though it reports ERROR_NOT_LOCKED - the working set
/// documentation; a clean file-backed page stays resident and soft-faults back with its contents, so this only makes
/// it count as available again). Returns the bytes accepted. Interior pages only: an edge page may hold a neighbour's
/// bytes. Linux has no equivalent for a shared map - its page cache already counts as available.
inline uint64_t unlock_range(const void* p, uint64_t n) {
    (void) p, (void) n;
    return 0;
}

/// A hint that [off, off + n) of the file is needed soon (need) or not again soon (!need); nothing where the OS has
/// no such hint for a file. Windows' !need, where this process maps the file, demotes the range's interior pages out
/// of its working set (Linux: the page cache is reclaimable and counts as available, so the hint stays a no-op there).
inline void advise(fd_t f, uint64_t off, uint64_t n, bool need) {
    posix_fadvise((int) f, (off_t) off, (off_t) n, need ? POSIX_FADV_WILLNEED : POSIX_FADV_DONTNEED);
}

/// This process's resident working-set bytes (the trimmer's measure; 0: it could not be read).
inline uint64_t working_set_bytes() {
    std::FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0;
    unsigned long long size = 0, resident = 0;
    const int got = std::fscanf(f, "%llu %llu", &size, &resident);
    std::fclose(f);
    return got == 2 ? resident * 4096ull : 0;
}

/// Release only whole source-file pages after their bytes have been copied to private RAM.
/// Edge pages may contain another tensor or a concurrent reader's bytes: leave them cached.
/// Windows trims those pages from this process's working set with VirtualUnlock: clean file-backed contents stay
/// recoverable by a later fault, unlike MEM_RESET. Linux advises DONTNEED. Returns bytes accepted as a hint;
/// neither interface promises global cache eviction (another process may still map the pages).
inline uint64_t release_copied_cache(fd_t f, const void* mapped_base, uint64_t off, uint64_t n) {
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t p = page > 0 ? (uint64_t) page : 0;
    (void) mapped_base;
    if (f == kBadFd || p == 0 || n == 0 || off > UINT64_MAX - n || off + n > (uint64_t) INT64_MAX - p) return 0;
    const uint64_t rem = off % p;
    const uint64_t skip = rem == 0 ? 0 : p - rem;
    if (skip >= n) return 0;
    const uint64_t begin = off + skip, end = (off + n) / p * p;
    if (end <= begin || end > (uint64_t) INT64_MAX) return 0;
    return posix_fadvise((int) f, (off_t) begin, (off_t) (end - begin), POSIX_FADV_DONTNEED) == 0
               ? end - begin : 0;
}

/// Ranges of a file's mapping about to be read: the OS reads them in now, with large requests side by side, instead of
/// a page fault at a time later (Windows: PrefetchVirtualMemory - cold expert-sized pieces came in 5x faster on an NVMe;
/// Linux: madvise WILLNEED, the kernel's read-ahead of the whole range).  Best effort: a failure changes nothing.
inline void prefetch(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
    const uintptr_t pg = 4096;
    for (const auto& x : ranges) {
        const uintptr_t a = (uintptr_t) x.first, b = a & ~(pg - 1);
        madvise((void*) b, x.second + (a - b), MADV_WILLNEED);
    }
}

/// Whether every page of [p, p + n) of a file's mapping is in the page cache (Linux mincore; elsewhere false: the
/// caller reads buffered anyway, which the cache serves)
inline bool resident(const void* p, size_t n) {
    const uintptr_t pg = 4096, a = (uintptr_t) p, b = a & ~(pg - 1);
    const size_t len = n + (a - b), np = (len + pg - 1) / pg;
    thread_local std::vector<unsigned char> v;
    if (v.size() < np) v.resize(np);
    if (mincore((void*) b, len, v.data()) != 0) return false;
    for (size_t i = 0; i < np; ++i)
        if ((v[i] & 1) == 0) return false;
    return true;
}

/// Whether a range of a file's mapping looks resident, so that prefetch() would only cost CPU time (it walks every page:
/// ~50 ns a 4 KiB page on Windows - 0.34 ms for a 6.3 MB expert matrix on a Strix Halo): `samples` pages spread over
/// it all resident (Linux: mincore, the page cache; Windows: QueryWorkingSetEx, the process's working set - a page on
/// the standby list counts as not resident, and prefetch() is what brings those back cheaply).  An expert's pages are
/// read together, so they come and go together: a wrong "yes" costs page faults, a wrong "no" a prefetch.
inline bool resident_sampled(const void* p, size_t bytes, int samples = 8) {
    if (bytes == 0) return true;
    const uintptr_t pg = 4096, a = (uintptr_t) p, span = bytes - 1;
    samples = std::max(1, std::min(samples, 16));
    for (int i = 0; i < samples; ++i) {
        unsigned char v = 0;
        const uintptr_t at = (a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1);
        if (mincore((void*) at, pg, &v) != 0 || !(v & 1)) return false;
    }
    return true;
}
/// prefetch() of the ranges that do not look resident (resident_sampled) - on Windows, where PrefetchVirtualMemory walks
/// every page of a resident range (0.34 ms a 6.3 MB expert matrix on a Strix Halo); Linux's madvise(WILLNEED) on cached
/// pages costs ~1 us a matrix (a Core i5-12600T), less than the residency check (2.5 us): every range there
inline void prefetch_cold(const std::vector<std::pair<const void*, size_t>>& ranges) {
    prefetch(ranges);
}

/// Whether [p, p + n) of a file's mapping is in RAM now: every page (Linux, one mincore), sampled pages of the working
/// set (Windows; a page on the standby list counts as not in RAM)
inline bool in_ram(const void* p, size_t n) {
    return resident(p, n);
}

/// (a test of DISK_SKIP_AUTO's switch back) this process's file mappings out of RAM: Linux - its pages unmapped
/// (madvise DONTNEED) and the files' cached pages dropped (posix_fadvise DONTNEED; clean pages, no root needed);
/// Windows - the mapped views out of the working set (VirtualUnlock of unlocked pages), then the rest of it
inline void drop_cached(const std::vector<std::pair<uint8_t*, size_t>>& maps, const std::vector<fd_t>& fds) {
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) madvise((void*) m.first, m.second, MADV_DONTNEED);
    for (fd_t f : fds)
        if (f != kBadFd) posix_fadvise((int) f, 0, 0, POSIX_FADV_DONTNEED);
}

/// Anonymous memory on NUMA node `node` of `nodes` (node < 0 or nodes < 2: wherever the first touch puts it), on huge
/// pages where the OS gives them and `thp` asks for them; nullptr if it cannot be had.  Linux: the node is preferred,
/// not required (MPOL_PREFERRED) - a node that fills up (locked Engram tables, another program's memory) lends the rest
/// from the other nodes, where MPOL_BIND had the kernel end the process with RAM free on the other node (#507)
inline void* anon_alloc(size_t bytes, int node, int nodes, bool thp = true) {
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (thp) madvise(m, bytes, MADV_HUGEPAGE);
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        if (syscall(SYS_mbind, m, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0) != 0) {
            // (said once: without it the per-node copies land wherever first touch puts them and nothing shows it -
            //  Docker's default seccomp profile refuses mbind to a container without CAP_SYS_NICE)
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "ds4: mbind to NUMA node %d failed (%s): the RAM copies do not prefer their node "
                                     "(a container needs SYS_NICE)\n", node, std::strerror(errno));
        }
    }
    return m;
}
inline void anon_free(void* p, size_t bytes) {
    if (p == nullptr) return;
    ::munmap(p, bytes);
}

/// A NUMA node's memory as the kernel counts it, bytes: free, and the file cache on its LRU lists - what a reclaim
/// can take - less the part of it mapped into processes (a model another engine reads in place stays)
struct NodeMem {
    uint64_t free = 0, file = 0;
};
/// Linux: /sys/devices/system/node/node<N>/meminfo; false where it cannot be read (another OS, no such node)
inline bool node_mem(int node, NodeMem& m) {
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", node);
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return false;
    unsigned long long fr = 0, act = 0, inact = 0, mapped = 0, v = 0;
    bool got_free = false;
    char line[160], key[64];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::sscanf(line, "Node %*d %63[^:]: %llu", key, &v) != 2) continue;
        if (std::strcmp(key, "MemFree") == 0) fr = v, got_free = true;
        else if (std::strcmp(key, "Active(file)") == 0) act = v;
        else if (std::strcmp(key, "Inactive(file)") == 0) inact = v;
        else if (std::strcmp(key, "Mapped") == 0) mapped = v;
    }
    std::fclose(f);
    if (!got_free) return false;
    m.free = (uint64_t) fr << 10;
    m.file = (uint64_t) (act + inact > mapped ? act + inact - mapped : 0) << 10;
    return true;
}

/// The file cache to release on a node before `need` bytes are first touched there: what its free memory lacks (and
/// `slack` for whatever else lands there meanwhile), at most nine tenths of its reclaimable file cache - none where
/// the node holds the bytes already, or where less than `least` could be released (nothing worth a pass)
inline uint64_t node_room_short(const NodeMem& m, uint64_t need, uint64_t slack, uint64_t least) {
    if (m.free >= need + slack) return 0;
    const uint64_t take = std::min(need + slack - m.free, m.file / 10 * 9);
    return take >= least ? take : 0;
}

/// Makes room on NUMA node `node` for `need` bytes about to be first touched there with the node preferred
/// (anon_alloc).  A node whose free memory is short but whose file cache is not - another model's files read before
/// this one, the usual state after a switch of models - would lend the bytes from the other nodes (MPOL_PREFERRED falls
/// back before it reclaims), so a NUMA part's copies end up on the wrong node and what is left for them is too
/// fragmented for huge pages.  Here a scratch mapping bound to the node, on small pages, is touched - the node's free
/// memory, then what its reclaim releases of the file cache - and unmapped: the bytes are free on the node, in whole
/// 2 MB runs where the cache lay in them.  In steps, each only while the node still has that much to give (a bound
/// allocation the node cannot serve ends in the kernel's OOM killer, #507).  Returns the file cache released, bytes
/// (0: nothing to do, or the node cannot be bound - a container without SYS_NICE).  Linux only.
inline uint64_t node_make_room(int node, uint64_t need, int threads) {
    constexpr uint64_t kSlack = (uint64_t) 1 << 30, kLeast = (uint64_t) 256 << 20, kStep = (uint64_t) 4 << 30;
    NodeMem m;
    if (node < 0 || node >= 256 || !node_mem(node, m)) return 0;
    const uint64_t take = node_room_short(m, need, kSlack, kLeast);
    if (take == 0) return 0;
    const uint64_t free0 = m.free, want = free0 + take;   // (the mapping takes the node's free memory first)
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t ps = page > 0 ? (uint64_t) page : 4096;
    std::vector<std::pair<void*, uint64_t>> held;
    uint64_t done = 0;
    unsigned long mask[4] = {0, 0, 0, 0};
    mask[node / 64] = 1ul << (node % 64);
    while (done < want) {
        const uint64_t step = std::min(kStep, want - done);
        // (the node's memory now: a step it can no longer give is not asked of it)
        if (!node_mem(node, m) || m.free + m.file / 10 * 9 < step) break;
        void* p = ::mmap(nullptr, step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) break;
        madvise(p, step, MADV_NOHUGEPAGE);
        if (syscall(SYS_mbind, p, step, 2 /* MPOL_BIND */, mask, 256, 0) != 0) {
            ::munmap(p, step);
            break;
        }
        const int nt = (int) std::max<uint64_t>(1, std::min<uint64_t>((uint64_t) std::max(1, threads), step / ps));
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([=] {
                volatile uint8_t* b = (volatile uint8_t*) p;
                const uint64_t pages = step / ps, a = pages * (uint64_t) t / (uint64_t) nt * ps,
                               e = pages * (uint64_t) (t + 1) / (uint64_t) nt * ps;
                for (uint64_t o = a; o < e; o += ps) b[o] = 1;
            });
        for (auto& t : th) t.join();
        held.push_back({p, step});
        done += step;
    }
    for (auto& h : held) ::munmap(h.first, h.second);
    return done > free0 ? done - free0 : 0;
}

/// First touches a fresh anonymous mapping now (its own policy and page size decide where and how the pages land):
/// the kernel's MADV_POPULATE_WRITE (Linux 5.14), else a zero written a page - so only before anything is stored
/// there.  Linux only; elsewhere nothing.
inline void populate_fresh(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    if (madvise(p, bytes, 23 /* MADV_POPULATE_WRITE */) == 0) return;
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t ps = page > 0 ? (uint64_t) page : 4096;
    volatile uint8_t* b = (volatile uint8_t*) p;
    for (uint64_t o = 0; o < bytes; o += ps) b[o] = 0;
}

/// The kernel's pool of explicit 2 MB huge pages (reserved by the admin: `sysctl vm.nr_hugepages=N`): the bytes a new
/// mapping can still take from it (free less already reserved); 0 where there is none or it cannot be read, and on
/// Windows.  MemAvailable does not count this pool.
constexpr size_t kHuge2M = (size_t) 2 << 20;
inline uint64_t huge2m_free() {
    auto num = [](const char* path) -> uint64_t {
        std::FILE* f = std::fopen(path, "r");
        if (f == nullptr) return 0;
        unsigned long long v = 0;
        const bool ok = std::fscanf(f, "%llu", &v) == 1;
        std::fclose(f);
        return ok ? (uint64_t) v : 0;
    };
    const uint64_t fr = num("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages"),
                   rs = num("/sys/kernel/mm/hugepages/hugepages-2048kB/resv_hugepages");
    return fr > rs ? (fr - rs) * kHuge2M : 0;
}

/// Anonymous memory on explicit 2 MB pages from that pool (MAP_HUGETLB): `bytes` rounded up to whole pages, `*got` the
/// size mapped (what anon_free takes back), NUMA node `node` of `nodes` preferred as anon_alloc does.  The pages are
/// reserved at the call, so a mapping it returns does not fault for want of them later; nullptr: the pool cannot hold
/// it (or Windows).  Unlike a transparent-huge-page arena, a pin (cudaHostRegister) of it keeps its 2 MB pages.
inline void* huge_alloc(size_t bytes, int node, int nodes, size_t* got) {
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
    const size_t hb = (bytes + kHuge2M - 1) / kHuge2M * kHuge2M;
    void* m = ::mmap(nullptr, hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT),
                     -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, m, hb, 1 /* MPOL_PREFERRED */, mask, 256, 0);
    }
    if (got != nullptr) *got = hb;
    return m;
}

/// The calling thread, or `t`, on logical CPU `cpu` (Windows: the first 64 CPUs, processor group 0).
inline void pin_self(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof set, &set);
}
inline void pin_thread(std::thread& t, int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
}

/// A physical core: the logical CPUs of it this process may run on (the first one first), and its efficiency class
/// (Windows' EfficiencyClass - higher is faster; Linux: 1 for a hybrid Intel CPU's performance cores, 0 otherwise).
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};


/// Windows' commit (RAM + page file, what every private allocation is charged to - on an integrated GPU the GPU's
/// own allocations too): the limit, what this process can still commit, the RAM; all ~0 where there is no such limit
/// (Linux overcommits; its RAM is ram_avail's business).
struct Commit {
    uint64_t limit = ~uint64_t{0}, avail = ~uint64_t{0}, ram = ~uint64_t{0};
};
inline Commit commit() {
    Commit c;
    return c;
}

}  // namespace maya::ds4::os
