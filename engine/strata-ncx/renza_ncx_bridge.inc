#include "renza_ncx_bridge.hpp"

#include <cinttypes>
#include <type_traits>

namespace renza_ncx {

struct Handle {
    Engine e;
    bool prefix_cache;
    int max_ckpts;
    int pre_tail, ppc;
    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    Pictures pictures;  // during sync, includes the pictures still to be read
    bool busy = false;
    uint64_t clock = 0;
    std::vector<float> row;
    std::vector<ncx::LogitCand> fallback;
    Occurrence* d_recent = nullptr;
    // Keep the last normalized target hidden even without MTP. An equal
    // prefix hit needs a fresh logits row, not another forward of its tail.
    bf16* last = nullptr;
    std::unique_ptr<Spec2> greedy, sampled;
    Spec2* active = nullptr;
    bool mtp_live = false;
    bool device_fault = false;
    float last_sampled_temp = -1.f;
    Copied copied;

    bool report_request = false;
    Spec2::Stats totals;

    void discard_pending() {
        if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
        // Spec2::begin clears st, even for a sampler change within one sync.
        if (report_request && active) {
            const auto& st = active->st;
            totals.cycles += st.cycles;
            totals.plain += st.plain;
            totals.emitted += st.emitted;
            for (int src : {1, 2}) {  // lookup, MTP (same attribution as ncx serve)
                totals.drafted[src] += st.drafted[src];
                totals.accepted[src] += st.accepted[src];
            }
        }
        active = nullptr;
    }

    void finish_request() {
        discard_pending();
        if (!report_request) return;
        std::fprintf(stderr, "[ncx] request: %" PRIu64 " tokens, %" PRIu64 " windows (%" PRIu64 " plain), "
                     "MTP kept %" PRIu64 " of %" PRIu64 ", lookup kept %" PRIu64 " of %" PRIu64 "\n",
                     totals.emitted, totals.cycles, totals.plain, totals.accepted[2], totals.drafted[2],
                     totals.accepted[1], totals.drafted[1]);
        totals = {};
        report_request = false;
    }

    // A skipped prefill chunk can advance mpos without writing a single cell.
    bool mtp_ok() const {
        const auto& m = e.mtp;
        return mtp_live && m.mpos == e.pos - 1 && (m.mpos == 0 || m.mpos_lo < m.mpos);
    }

    void keep_row(int r) {
        CK(cudaMemcpyAsync(last, e.d_final_h + (size_t)r * H, H * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
    }

    void add_ckpt() {
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos || cuts_picture(pictures, e.pos)) return;
        // The list contains only prefixes of live (pruned on restore).
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        ncx_ckpt_save(e, c);
        c.mtp_ok = c.mtp_ok && mtp_ok();
        if (!c.mtp_ok) {
            c.hprev.resize(H);
            CK(cudaMemcpy(c.hprev.data(), last, H * sizeof(bf16), cudaMemcpyDeviceToHost));
        }
        c.used = ++clock;
        cks.push_back(std::move(c));
    }

    void restore(NcxCkpt& c) {
        ncx_ckpt_restore(e, c);
        copied.rows = std::min(copied.rows, e.pos);
        mtp_live = e.mtp.loaded && g_serve_spec && c.mtp_ok;
        if (!mtp_live) CK(cudaMemcpy(last, c.hprev.data(), H * sizeof(bf16), cudaMemcpyHostToDevice));
        c.used = ++clock;
        live.resize((size_t)e.pos);
        while (!pictures.empty() && pictures.back().end > e.pos) pictures.pop_back();
        cks.erase(std::remove_if(cks.begin(), cks.end(), [&](const NcxCkpt& ck) {
            return ck.toks.size() > live.size();
        }), cks.end());
    }
};

void close(Handle* h) {
    h->finish_request();
    // ncx owns this process's only CUDA context. Its raw allocations include
    // file-static workspaces; drop the context after the workers and VMM pool.
    ncx::g_probe = nullptr;
    g_prof_engine = nullptr;
    Engine& e = h->e;
    if (e.cb) cublasDestroy(e.cb);
    if (e.kv_elastic) e.kv_arena.release_all();
    const bool fault = h->device_fault;
    delete h;
    if (fault) (void)cudaDeviceReset();
    else CK(cudaDeviceReset());
}

Handle* open(const Options& opt, Info& info, bool& started, std::string& why) {
    NcKvType kv_arg = NcKvType::BF16;
    const bool kv_arg_set = !opt.kv.empty();
    if (kv_arg_set && !parse_kv_type_str(opt.kv.c_str(), kv_arg)) {
        why = "invalid ncx --kv type";
        return nullptr;
    }
    started = true;
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int tmax = opt.tmax;
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_vram_rules(ac0, ai0); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; if (!std::getenv("NCX_TMAX") && ai0.vram_bytes < (size_t)10 << 30) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    CK(cudaSetDevice(0));
    std::unique_ptr<Handle, decltype(&close)> h(new Handle, close);
    Engine& e = h->e;
    const double vram_cap = opt.vram_cap, ram_gib_arg = opt.ram_gib_arg;
    const int cpu_experts_arg = opt.cpu_experts_arg;
    const auto& dmtp_path = opt.dmtp_path;
    const auto& taps = opt.taps;
    g_vram_reserve_mib = opt.reserve_mib;
    if (kv_arg_set) {
        e.kv_type = kv_arg;
        e.kv_pinned = true;
        e.kv_source = "from --kv";
    }
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr;
    g_prof_engine = &e;
    if (e.prof) ncx::g_probe = [](const char* t) { g_prof_engine->pmark(t); };
    e.vram_cap_gib = vram_cap;
    e.ram_gib = ram_gib_arg;
    h->max_ckpts = opt.max_ckpts_arg;
    h->prefix_cache = opt.cache();
    g_serve_spec = opt.spec_arg != 0;
    h->d_recent = e.dalloc<Occurrence>(std::min(opt.ctx, VOCAB));
    if (g_serve_spec) {
        e.want_hist = true;
        if (dmtp_path.empty()) reserve_mistral5_mtp(e);
        else {
            size_t fb_m = 0, tb_m = 0;
            ncx_mem_info(&fb_m, &tb_m);
            const double m_bud = (vram_cap > 0 ? std::min(vram_cap, tb_m / 1073741824.0) : tb_m / 1073741824.0);
            const int hot_req = default_mtp_hot_experts(m_bud);
            // Adaptive MTP: all-512 (~1.07 GiB) on >=22 GiB cards; Hot-64 (~0.36 GiB) on <=16 GiB cards.
            // GDP verify-window history (~9 MiB ver_fused) is reserved separately via want_hist / history_reserve.
            e.mtp_gib_plan = (hot_req > 0 && hot_req < NEXP) ? 0.36 : 1.07;
        }
    }
    if (!e.load(opt.model, opt.ctx, tmax)) {
        why = "ncx failed to load " + opt.model;
        return nullptr;
    }
    if (g_serve_spec && !(dmtp_path.empty() ? load_mistral5_mtp(e) : e.load_dmtp(dmtp_path))) {
        why = dmtp_path.empty() ? "ncx failed to load the embedded Mistral MTP head" : "ncx failed to load " + dmtp_path;
        return nullptr;
    }
    if (!opt.mask.empty() && !load_mask(e, opt.mask, why)) return nullptr;
    if (g_serve_spec) gdp_hist_setup(e);
    h->mtp_live = e.mtp.loaded && g_serve_spec;
    h->last = e.mtp.loaded ? e.mtp.h_prev : e.dalloc<bf16>(H);
    const int width = g_serve_spec ? std::min({e.acfg.spec_max_t, HIST_SLOTS, e.logit_rows, e.Tmax}) : 1;
    info = {VOCAB, H, (int)e.L.size(), e.max_ctx, e.Tmax, width};
    info.model = {e.pack.map, e.pack.size};
    info.drafter = {e.mtp.pack.map, e.mtp.pack.size};
    info.layout = {NCX_VERSION, (uint32_t)e.max_ctx, VOCAB, H, 0, 0, DQ, DK, DV, GDP_HEADS, GDP_V, GDP_QK,
                   ATT_HD, IDX_HD, (uint32_t)e.kv_type, (uint32_t)nc_kv_row_bytes(ATT_HD, e.kv_type),
                   e.mtp.loaded ? (uint32_t)e.mtp.W_mtp : 0};
    for (const auto& layer : e.L) {
        if (layer.mixer == 1) ++info.layout.gdp_layers;
        if (layer.mixer == 2) ++info.layout.dsa_layers;
    }
    return h.release();
}

void* borrow(void* context, size_t bytes) {
    Handle& h = *static_cast<Handle*>(context);
    Engine& e = h.e;
    const auto& tier = e.tier;
    if (h.busy || !tier.nhot_active) return nullptr;
    const int last = tier.nhot_active - 1;
    const size_t end = tier.slot_off[last] + tier.slot_cap[last];
    if (!e.pp_take_slots(end, bytes)) return nullptr;
    // No staging slots or replacement row scratch. The encoder can write
    // anywhere in the loan, including on an unsuccessful encode.
    e.pp_arena_lo = e.pp_borrow_start;
    e.pp_arena_hi = e.pp_borrow_start + bytes;
    return tier.d_pool + e.pp_borrow_start;
}

void release(void* context, void*, size_t) {
    auto& e = static_cast<Handle*>(context)->e;
    e.pp_return_slots();
}

void reset(Handle& h) {
    h.finish_request();
    h.e.reset();
    h.e.mtp.reset_ring(0);
    h.mtp_live = h.e.mtp.loaded && g_serve_spec;
    h.live.clear();
    h.pictures.clear();
    h.cks.clear();
    h.copied.rows = 0;
}

bool rewind(Handle& h, int pos) {
    h.discard_pending();
    for (auto& c : h.cks) {
        if ((int)c.toks.size() == pos) {
            h.restore(c);
            if (h.mtp_live) h.e.mtp_begin_request(h.live.data(), pos);
            CK(cudaStreamSynchronize(h.e.st));  // pinned proxy rows may be reused by an immediate sync
            return true;
        }
    }
    return false;
}

int begin(Handle& h, const int* ids, int n, Pictures pictures) {
    Engine& e = h.e;
    h.busy = true;
    h.finish_request();
    const int limit = reuse_limit(h.pictures, pictures, n);
    if (h.prefix_cache && e.pos > 0 && e.pos <= limit && std::equal(h.live.begin(), h.live.end(), ids)) {
        h.mtp_live = h.mtp_ok();
        h.add_ckpt();  // end of generation (covers the prompt and every token fed back)
    } else {
        NcxCkpt* best = nullptr;
        for (auto& c : h.cks) {
            if ((int)c.toks.size() <= limit && (!best || c.toks.size() > best->toks.size()) &&
                std::equal(c.toks.begin(), c.toks.end(), ids)) best = &c;
        }
        if (best) h.restore(*best);
        else reset(h);
    }
    const char* stats = std::getenv("RENZA_NCX_STATS");
    h.report_request = stats && std::atoi(stats) != 0;
    h.pictures = std::move(pictures);
    h.ppc = 0;
    if (e.pos == n) {
        if (h.mtp_live) e.mtp_begin_request(ids, n);
        CK(cudaMemcpyAsync(e.d_final_h, h.last, H * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st));
        e.logits(0, 1);
    }
    return e.pos;
}

void image_line(Handle& h, int pos, const float* rows, int width) {
    auto& e = h.e;
    for (int x = 0; x < width; ++x) e.img_positions.push_back(pos + x);
    const size_t offset = e.img_emb.size();
    e.img_emb.resize(offset + (size_t)width * H);
    std::transform(rows, rows + (size_t)width * H, e.img_emb.data() + offset, f2bf);
    e.img_count = e.img_positions.size();
    e.img_active = true;
}

// Delay the scratch borrow and tail scan until after the first cancel poll.
static void start_prefill(Handle& h, const int* ids, int n) {
    Engine& e = h.e;
    if (h.mtp_live) e.mtp_begin_request(ids, n);
    if (e.img_active) {
        h.pre_tail = -1;
        h.ppc = e.Tmax;
        return;
    }
    const int reused = e.pos;
    const bool prefix_cache = h.prefix_cache;
    // If the prompt ends with trailing [THINK] (34) / [/THINK] (35) tokens (e.g. reasoning_effort=none),
    // split right before them so we save a checkpoint at [/INST]: multi-turn follow-ups omit the empty
    // thinking block on historical turns and would otherwise miss the end-of-prompt checkpoint by 1-2 tokens.
    int pre_tail = -1;
    if (prefix_cache && n >= 18) {
        int pt = n;
        if (pt > 0 && ids[(size_t)(pt - 1)] == 35) --pt;
        if (pt > 0 && ids[(size_t)(pt - 1)] == 34) --pt;
        if (pt < n && pt > reused && pt >= 16) pre_tail = pt;
    }
    const int pp_main_end = (pre_tail > 0 ? pre_tail : n);
    h.pre_tail = pre_tail;
    h.ppc = e.pp_begin(pp_main_end - reused, e.Tmax);
}

int feed(Handle& h, const int* ids, int n) {
    if (!h.ppc) start_prefill(h, ids, n);
    Engine& e = h.e;
    int o = e.pos;
    const int ppc = h.ppc, pre_tail = h.pre_tail, tmax = e.Tmax;
    int T = std::min(ppc, n - o);
    if (pre_tail > o && o + T > pre_tail) T = pre_tail - o;
    const int to4k = 4096 - (o % 4096);
    if (to4k < T) T = to4k;
    if (ppc > tmax && T <= 8 && o + T < n && o + T != pre_tail) T = std::min(n - o, 9);  // never a decode-sized chunk in the middle of a borrowed prefill (it would end the borrow)
    e.forward(ids + o, T);
    if (h.mtp_live) {
        bool have_prev = o != 0;
        // Only the target consumes picture rows. The shifted MTP gather
        // reads [IMG]'s token embedding without touching the target cursor.
        const bool pictures = e.img_active;
        e.img_active = false;
        mtp_prefill_chunk(e, ids, o, T, n, have_prev);
        e.img_active = pictures;
        // Tail-only catch-up skips even the hidden for early chunks. They
        // can still become checkpoints or the last chunk before cancellation.
        if (o + T < n - 1 - e.mtp.W_mtp) h.keep_row(T - 1);
    } else h.keep_row(T - 1);
    h.live.insert(h.live.end(), ids + o, ids + o + T);
    o += T;
    if (o == n) e.logits(T - 1, 1);
    if (o < n && (o % 4096 == 0 || o == pre_tail)) h.add_ckpt();
    return o;
}

// NLL only, between feed and the next feed/finish: d_final_h still holds the whole chunk.
int copy_prompt_logits(Handle& h, int first, int remaining, std::vector<float>& rows) {
    Engine& e = h.e;
    const int count = std::min(remaining, e.logit_rows);
    rows.resize((size_t)count * VOCAB);
    e.logits(first, count);
    CK(cudaMemcpyAsync(rows.data(), e.d_logits, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    return count;
}

int finish(Handle& h, bool interrupted) {
    Engine& e = h.e;
    if (!interrupted) h.add_ckpt();  // end of prompt
    if (e.pp_on) e.pp_end();
    CK(cudaStreamSynchronize(e.st));
    e.img_active = false;
    e.img_count = e.img_next = 0;
    std::vector<uint16_t>().swap(e.img_emb);
    std::vector<int>().swap(e.img_positions);
    if (interrupted && !h.prefix_cache) reset(h);
    else if (interrupted && cuts_picture(h.pictures, e.pos)) {
        // GDP cannot be truncated by moving the KV cursor. All checkpoints
        // are whole-picture prefixes; select the longest one still held.
        auto best = std::max_element(h.cks.begin(), h.cks.end(), [](const auto& a, const auto& b) {
            return a.toks.size() < b.toks.size();
        });
        if (best == h.cks.end()) reset(h);
        else h.restore(*best);
    }
    while (!h.pictures.empty() && h.pictures.back().end > e.pos) h.pictures.pop_back();
    h.busy = false;
    return e.pos;
}

__global__ void penalize(float* logits, const Occurrence* recent, int n, Penalties penalties) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto entry = recent[i];
    logits[entry.id] = penalties.apply(logits[entry.id], entry.count);
}

int pick(Handle& h, int row, float temp, float top_p, float min_p, int top_k,
         const std::vector<Occurrence>& recent, Penalties penalties, std::mt19937_64& rng) {
    Engine& e = h.e;
    float* logits = e.d_logits + (size_t)row * VOCAB;
    if (!recent.empty()) {
        CK(cudaMemcpyAsync(h.d_recent, recent.data(), recent.size() * sizeof(Occurrence), cudaMemcpyHostToDevice, e.st));
        constexpr int threads = 128;
        penalize<<<(recent.size() + threads - 1) / threads, threads, 0, e.st>>>(logits, h.d_recent, (int)recent.size(), penalties);
    }
    if (temp > 0.f) {
        ncx::LogitCand* candidates = nullptr;
        // With top-p on we need the entire top-k mass, even below min-p.
        const float offset = top_p >= 1 && min_p > 0 ? std::log(min_p) - 1e-4f : -1e30f;
        int count = ncx_shortlist(e, logits, offset, top_k, candidates);
        if (!count) {
            h.row.resize(VOCAB);
            h.fallback.resize(VOCAB);
            CK(cudaMemcpy(h.row.data(), logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
            candidates = h.fallback.data();
            for (int i = 0; i < VOCAB; ++i) candidates[i] = {i, std::isfinite(h.row[i]) ? h.row[i] : -1e30f};
            count = VOCAB;
        }
        const int keep = filter(candidates, count, top_p, min_p, top_k);
        return ncx_sample_cands(candidates, keep, temp, 1.f, 0.f, keep, rng);
    }
    if (row == 0) return e.argmax_row0();
    nc_argmax_f32(logits, VOCAB, e.d_amax_id, e.d_amax_val, e.st);
    int32_t r = 0;
    CK(cudaMemcpyAsync(&r, e.d_amax_id, 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    return (int)r;
}

int window(Handle& h, int token, int budget, float temp, const Draw& draw) {
    Engine& e = h.e;
    auto& live = h.live;
    h.busy = true;
    if (!g_serve_spec) {
        e.forward(&token, 1);
        live.push_back(token);
        h.keep_row(0);
        e.logits(0, 1);
        draw(0);
        if (h.report_request) {
            ++h.totals.cycles;
            ++h.totals.plain;
            ++h.totals.emitted;
        }
        h.busy = false;
        return 1;
    }
    auto& slot = temp > 0.f ? h.sampled : h.greedy;
    if (!slot) slot = std::make_unique<Spec2>(e);
    Spec2& S = *slot;
    float& last_sampled_temp = h.last_sampled_temp;
    if (temp > 0.f) {
        if (last_sampled_temp > 0.f && std::fabs(temp - last_sampled_temp) > 0.15f) {
            S.mtp_rate_ratio = 1.0;
            S.since_mtp = 0;
        }
        last_sampled_temp = temp;
    }
    if (h.active != &S || S.H.back() != token) {
        // The caller can substitute another token or change sampler. Neither
        // the precomputed anchor nor the suffix index may keep a stale guess.
        if (h.active) {
            h.discard_pending();
            if (h.mtp_live) e.mtp_begin_request(live.data(), e.pos);
        }
        S.cfg.use_pred = false;
        const size_t local_exp = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
        const bool peer_shrunk = e.peer_pool && (size_t)e.tier.nhot_active * 4 < local_exp;
        S.cfg.use_mtp = h.mtp_live && e.acfg.spec_mtp && !peer_shrunk;
        S.begin(live, token);
        if (h.mtp_live) e.mtp_note_tokens(&token, 1);
        h.active = &S;
    }
    S.cfg.max_t = std::min(e.acfg.spec_max_t, e.Tmax);
    const bool cpu_prev = e.cpu_experts_on;
    e.cpu_experts_on = e.spec_allow_cpu_experts();
    std::vector<int> emitted;
    int y = token;
    bool stop = false;
    const int n = spec2_cycle(S, y, budget, emitted, stop, draw);
    live.push_back(y);  // y was fed
    for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
    if (!S.cfg.use_mtp) h.keep_row(n - 1);  // Spec2 updates h_prev only with the head enabled
    e.cpu_experts_on = cpu_prev;
    h.busy = false;
    return n;
}

static Transfer complete(Handle& h, cudaError_t status) {
    // Drain queued copies before releasing any host storage, even if a
    // later enqueue failed. A rejected copy need not poison the context.
    const auto done = cudaStreamSynchronize(h.e.st);
    if (done != cudaSuccess) status = done;
    if (status == cudaSuccess) return Transfer::ok;
    std::fprintf(stderr, "ncx session transfer: %s\n", cudaGetErrorString(status));
    if (done == cudaSuccess && (status == cudaErrorMemoryAllocation || status == cudaErrorInvalidValue)) {
        (void)cudaGetLastError();
        return Transfer::failed;
    }
    h.device_fault = true;
    return Transfer::dead;
}

Transfer end_request(Handle& h, Ring& ring) {
    if (h.active) {
        h.discard_pending();
        h.mtp_live = h.mtp_ok();
        if (h.mtp_live) {
            h.e.mtp_begin_request(h.live.data(), h.e.pos);
            const auto result = complete(h, cudaSuccess);
            if (result != Transfer::ok) return result;
        }
    }
    const auto& m = h.e.mtp;
    ring = {};
    if (h.mtp_ok() && h.e.pos > 1 && m.kc_i8)
        ring = {1, (uint32_t)m.mpos, (uint32_t)m.mpos_lo, (uint32_t)m.ring_max_written};
    return Transfer::ok;
}

// Like ncx_ckpt_save + ncx_park_save, but always use the current frontier,
// never a cached equal-length checkpoint. Use the same walk in both directions.
// The DSA rows before `from` are left alone on both sides.
template<class Byte>
static Transfer transfer(Handle& h, Ring ring, Byte* data, int from) {
    Engine& e = h.e;
    cudaError_t status = cudaSuccess;
    auto copy = [&](void* device, size_t bytes) {
        if (status == cudaSuccess) {
            if constexpr (std::is_const_v<Byte>)
                status = cudaMemcpyAsync(device, data, bytes, cudaMemcpyHostToDevice, e.st);
            else
                status = cudaMemcpyAsync(data, device, bytes, cudaMemcpyDeviceToHost, e.st);
        }
        data += bytes;
    };
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        copy(l.gdp.q_conv, DQ * 3 * sizeof(bf16));
        copy(l.gdp.k_conv, DK * 3 * sizeof(bf16));
        copy(l.gdp.v_conv, DV * 3 * sizeof(bf16));
        copy(l.gdp.ssm, GDP_HEADS * GDP_V * GDP_QK * sizeof(float));
    }
    auto rows = [&](void* device, size_t row) {
        Byte* const next = data + (size_t)e.max_ctx * row;
        data += (size_t)from * row;
        if (e.pos > from) copy((uint8_t*)device + (size_t)from * row, (size_t)(e.pos - from) * row);
        data = next;
    };
    const size_t kv = nc_kv_row_bytes(ATT_HD, e.kv_type);
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        rows(l.dsa.kc, kv);
        rows(l.dsa.vc, kv);
        rows(l.dsa.ikc, IDX_HD * sizeof(bf16));
    }
    copy(h.last, H * sizeof(bf16));
    auto& m = e.mtp;
    const size_t w = m.W_mtp;
    if (ring.valid) {
        // Copy only the live interval. Other slots can belong to another chat.
        auto plane = [&](void* device, size_t stride) {
            const size_t start = ring.low % w;
            const size_t count = ring.pos - ring.low;
            const size_t first = std::min(count, w - start);
            const size_t wrap = count - first;
            if (wrap) copy(device, wrap * stride);
            if constexpr (!std::is_const_v<Byte>) std::memset(data, 0, (start - wrap) * stride);
            data += (start - wrap) * stride;
            if (first) copy((uint8_t*)device + start * stride, first * stride);
            if constexpr (!std::is_const_v<Byte>) std::memset(data, 0, (w - start - first) * stride);
            data += (w - start - first) * stride;
        };
        plane(m.kc_i8, ATT_HD);
        plane(m.vc_i8, ATT_HD);
        plane(m.ks_f32, sizeof(float));
        plane(m.vs_f32, sizeof(float));
    }
    return complete(h, status);
}

Transfer capture(Handle& h, const std::vector<int>& ids, Ring ring, uint8_t* data, uint64_t image) {
    if (ids != h.live || (int)ids.size() != h.e.pos) return Transfer::failed;
    const int from = h.copied.from(image);
    h.copied = {};
    const auto result = transfer(h, ring, data, from);
    if (result == Transfer::ok) h.copied = {image, h.e.pos};
    return result;
}

Transfer install(Handle& h, const std::vector<int>& ids, Ring ring, const uint8_t* data, bool pending, uint64_t image) {
    reset(h);
    Engine& e = h.e;
    const int n = (int)ids.size();
    if (!e.ensure_kv_for(n)) return Transfer::failed;
    e.kv_ensure(n);
    e.pos = n;
    const auto result = transfer(h, ring, data, 0);
    if (result != Transfer::ok) return result;
    h.copied = {image, n};
    h.live = ids;
    h.mtp_live = e.mtp.loaded && g_serve_spec && ring.valid;
    if (h.mtp_live) {
        e.mtp.mpos = ring.pos;
        e.mtp.mpos_lo = ring.low;
        e.mtp.ring_max_written = ring.high;
        e.mtp_begin_request(ids.data(), n);
    }
    if (pending) {
        const auto status = cudaMemcpyAsync(e.d_final_h, h.last, H * sizeof(bf16), cudaMemcpyDeviceToDevice, e.st);
        if (status != cudaSuccess) return complete(h, status);
        e.logits(0, 1);
    }
    return complete(h, cudaSuccess);
}

} // namespace renza_ncx
