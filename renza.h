#ifndef RENZA_H
#define RENZA_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The session contract between the server (C) and the engine (C++/CUDA behind
 * this C ABI), derived from ds4.h.  See docs/work/renza-h-mapping.md for
 * the Strata implementation.
 *
 * renza_engine is the loaded model; renza_session is one mutable inference
 * timeline over it.  The server hands the session whole token prefixes
 * (sync) and steps generation one decode window at a time; the engine
 * decides how much of its state it can reuse.
 *
 * Pointer arguments must not be NULL unless a function says otherwise.
 *
 * Status codes: functions returning int return RENZA_OK (0) or one of the
 * negative codes below, except where a count is documented.  On error, err
 * (when non-NULL and errlen > 0) holds a NUL-terminated message.
 * RENZA_ENGINE_DEAD means the engine hit a failure it cannot recover from
 * (a sticky CUDA error, a failed restore, a failed window): the call that
 * hit it and every later call on that engine or its sessions fail with it;
 * the only remaining operations are the queries, the free functions and
 * renza_engine_close.  It covers the failures the engine returns; a CUDA
 * fault inside Strata's library code (kernels, the prompt path, the CPU
 * expert pool's stall check) still ends the process.
 *
 * Threading: one thread at a time per engine, its sessions included (the
 * server's inference lock).  Callbacks run on the calling thread, inside the
 * call that invokes them; a cancel callback usually reads a flag another
 * thread sets.  The pure helpers (tokens, think modes, log) are thread-safe. */

enum {
    RENZA_OK = 0,
    RENZA_ERROR = -1,
    /* sync stopped because the cancel callback returned true. */
    RENZA_INTERRUPTED = -2,
    RENZA_ENGINE_DEAD = -3,
    /* No saveable checkpoint, or the engine does not support snapshots. */
    RENZA_UNAVAILABLE = -4,
};

/* decode's token argument: sample from the state sync left, feed nothing. */
#define RENZA_TOKEN_NONE (-1)

#define RENZA_VISION_FINGERPRINT_BYTES 32

typedef struct renza_engine renza_engine;
typedef struct renza_session renza_session;
typedef struct renza_snapshot renza_snapshot;

typedef struct {
    int *v;
    int len;
    int cap;
} renza_tokens;

typedef enum {
    RENZA_MODEL_QWEN4 = 1,       /* Qwen3.8-Flash-Next (GGUF architecture qwen4exp) */
    RENZA_MODEL_DEEPSEEK41 = 2,  /* DeepSeek V4.1 (GGUF architecture deepseek41) */
    RENZA_MODEL_MISTRAL5 = 3,    /* Mistral 5 Nano (GGUF architecture mistral5) */
} renza_model_family;

/* Same values as ds4_think_mode. */
typedef enum {
    RENZA_THINK_NONE,
    RENZA_THINK_HIGH,
    RENZA_THINK_MAX,
    RENZA_THINK_LOW,
    RENZA_THINK_MEDIUM,
} renza_think_mode;
/* An explicit effort level N in [0, 100] is the mode RENZA_THINK_LEVEL_BASE + N. */
#define RENZA_THINK_LEVEL_BASE 1000

typedef enum {
    RENZA_LOG_DEFAULT,
    RENZA_LOG_PREFILL,
    RENZA_LOG_GENERATION,
    RENZA_LOG_KVCACHE,
    RENZA_LOG_TOOL,
    RENZA_LOG_WARNING,
    RENZA_LOG_TIMING,
    RENZA_LOG_OK,
    RENZA_LOG_ERROR,
} renza_log_type;

/* Set fields map to the selected engine's flags.  Numeric fields left at
 * RENZA_OPTION_DEFAULT and NULL strings leave the engine's own defaults in
 * force.  Setting a field or using AUTO where the engine has no meaning for
 * it refuses the open. */
#define RENZA_OPTION_DEFAULT (-1)
#define RENZA_OPTION_AUTO (-2)

/* Flag names in the field comments are Strata's. Mistral 5 takes native_gguf,
 * prefill_chunk (--tmax), max_context (--ctx), vram_reserve_mib, and ncx
 * extra_args. Its embedded drafter is on unless --spec 0; --dmtp5 FILE
 * replaces the embedded weights. */
typedef struct {
    const char *pack_dir;        /* --pack (required for Qwen, optional for DeepSeek V4.1) */
    const char *native_gguf;     /* --native: first shard (required; selects the engine and supplies text metadata) */
    const char *ple_gguf;        /* --ple-gguf */
    const char *expert_profile;  /* --expert-profile */
    int expert_cache;            /* --expert-cache: slots, or AUTO */
    int prefill_chunk;           /* --prefill: tokens, or AUTO */
    int spec;                    /* --spec: the most tokens one decode window holds */
    const char *mtp_dir;         /* --mtp: NULL runs without the MTP drafter */
    double spec_min_p;           /* --spec-min-p */
    int max_context;             /* --max-context */
    const char *kv;              /* --kv: "fp16" or "int8" */
    int kv_resident;             /* --kv-resident */
    const char *mmproj;          /* Vision encoder file; enables --vision for Qwen, passed as --mmproj for DeepSeek V4.1 */
    int vram_reserve_mib;        /* --vram-reserve-mib */
    double pcie_frac;            /* --pcie-frac */
    int pool_workers;            /* --pool-workers */
    int prompt_cache;            /* --prompt-cache: checkpoints kept per conversation */
    /* Further arguments in the selected engine's own flag names, argv style,
     * appended after the flags from the fields above. */
    const char *const *extra_args;
    int n_extra_args;
} renza_engine_options;

/* Sets every numeric field to RENZA_OPTION_DEFAULT and every pointer to NULL. */
void renza_engine_options_init(renza_engine_options *opt);

/* Loads the model with the engine selected by the native GGUF's architecture.
 * On RENZA_OK *out is the engine; otherwise *out is NULL.  Errors: RENZA_ERROR
 * for missing or inconsistent options and for any load failure (the message
 * says which).  One engine per process.  For Strata, once an open has reached
 * the engine (past adapter validation), every later open fails, even after
 * renza_engine_close. */
int renza_engine_open(renza_engine **out, const renza_engine_options *opt,
                      char *err, size_t errlen);
/* Frees the engine.  Its sessions must have been freed.  NULL is a no-op. */
void renza_engine_close(renza_engine *e);

/* Queries: fixed after open, valid on a dead engine. */
renza_model_family renza_engine_model_family(const renza_engine *e);
/* Stable id of the model variant, a cache-compatibility key (ds4's variant
 * numbering: 4 is DeepSeek V4.1 Flash, 5 is Qwen3.8 Flash Next, 8 is Mistral 5 Nano). */
int renza_engine_model_id(const renza_engine *e);
/* Display name of the loaded model; owned by the engine. */
const char *renza_engine_model_name(const renza_engine *e);
int renza_engine_vocab_size(const renza_engine *e);
/* Width of one vision embedding row (the model's n_embd). */
int renza_engine_embd_dim(const renza_engine *e);
int renza_engine_layer_count(const renza_engine *e);
/* The resolved prompt chunk in tokens (after "auto"); for logging. */
int renza_engine_prefill_chunk(const renza_engine *e);
/* The most tokens one renza_session_decode can return; for logging. */
int renza_engine_spec(const renza_engine *e);
/* True when sessions accept image rows.  For Qwen, mmproj or --vision in
 * extra_args enables this, but renza_engine_vision_encode_memory also needs
 * the in-process encoder opened from the mmproj (RENZA_ERROR with --vision
 * alone).  DeepSeek V4.1 reads its tower from the mmproj file; false when
 * the tower is absent, disabled with --vision off in extra_args or failed
 * to load. Mistral 5 opens its embedded encoder when present unless
 * --vision off is passed in extra_args. */
bool renza_engine_has_vision(const renza_engine *e);

/* Pure helpers.  Allocation failure exits the process, as in ds4. */
void renza_tokens_push(renza_tokens *tv, int token);
/* Frees the storage and zeroes the vector. */
void renza_tokens_free(renza_tokens *tv);
/* Replaces dst's contents with src's. */
void renza_tokens_copy(renza_tokens *dst, const renza_tokens *src);
bool renza_tokens_starts_with(const renza_tokens *tokens, const renza_tokens *prefix);

/* Tokenizes rendered chat text, recognizing the model's special tokens, and
 * APPENDS the ids to out.  len is in bytes; the text may contain NULs. */
void renza_engine_tokenize_chat(const renza_engine *e, const char *text, size_t len,
                                renza_tokens *out);
/* The bytes of one token; the caller frees the result.  *len (when non-NULL)
 * excludes the trailing NUL.  An id outside the vocabulary gives "". */
char *renza_engine_token_text(const renza_engine *e, int token, size_t *len);
int renza_engine_token_eos(const renza_engine *e);
int renza_engine_token_user(const renza_engine *e);
int renza_engine_token_assistant(const renza_engine *e);
/* True at EOS (also <|endoftext|> for Qwen) and at <think> / </think> when
 * mode has thinking off. Mistral 5 stops only at EOS. */
bool renza_engine_token_is_stop(const renza_engine *e, int token, renza_think_mode mode);

/* Pure helpers. */
bool renza_think_mode_enabled(renza_think_mode mode);
/* The explicit level N of RENZA_THINK_LEVEL_BASE + N, else -1. */
int renza_think_mode_level(renza_think_mode mode);
/* Parses a decimal level in [0, 100] into *out; false (and *out untouched)
 * otherwise. */
bool renza_think_mode_parse_level(const char *text, renza_think_mode *out);
/* "none", "high", "max", "low", "medium", or the level's digits.  The level
 * string is thread-local and valid until the next call on the thread. */
const char *renza_think_mode_name(renza_think_mode mode);
/* The smallest context in which Qwen keeps RENZA_THINK_MAX. */
uint32_t renza_think_max_min_context(void);
/* Qwen lowers MAX to HIGH below renza_think_max_min_context(); DeepSeek V4.1
 * and Mistral 5 keep MAX at any context size. */
renza_think_mode renza_think_mode_for_context(renza_think_mode mode, int ctx_size,
                                              renza_model_family family);
/* The reasoning-effort system instruction the family's chat template adds
 * for mode, or NULL when it adds none.  Static storage. */
const char *renza_think_effort_text(renza_think_mode mode, renza_model_family family);

/* One encoded image.  rows is token_count x embd_dim floats, row-major,
 * heap memory owned by the embedding and released with free() by
 * renza_vision_embedding_free (so a copy made with malloc is also an
 * embedding).  grid_width x grid_height is the merged patch grid.  For Qwen
 * it equals token_count and supplies Strata's M-RoPE positions.  DeepSeek V4.1
 * includes marker rows in token_count, so it is grid_height * (grid_width + 1)
 * + 2. Mistral 5 includes one separator per grid line when enabled, so
 * token_count is grid_height * (grid_width + 1) with separators.
 * fingerprint identifies the image for the session's prefix checks; key
 * is the 64-bit identity Strata's conversation cache matches on. */
typedef struct {
    float *rows;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
    uint8_t fingerprint[RENZA_VISION_FINGERPRINT_BYTES];
    uint64_t key;
} renza_vision_embedding;

/* An image placed in a prompt: its rows are the prompt positions
 * [token_start, token_start + embedding.token_count). */
typedef struct {
    uint32_t token_start;
    renza_vision_embedding embedding;
} renza_vision_span;

/* Decodes and encodes an image file held in memory (PNG or JPEG only).
 * Precondition: renza_engine_has_vision(e).  On RENZA_OK *out is a new
 * embedding the caller owns; otherwise *out is zeroed.  Errors: RENZA_ERROR
 * (no encoder, undecodable image, insufficient lendable expert cache),
 * RENZA_ENGINE_DEAD. Qwen needs an expert profile and prefill borrowing. */
int renza_engine_vision_encode_memory(renza_engine *e, const uint8_t *encoded,
                                      size_t encoded_len, renza_vision_embedding *out,
                                      char *err, size_t errlen);
/* Appends the image's tokens to prompt and MOVES the embedding into *span
 * (token_start set to the first image row), zeroing *embedding.  Qwen appends
 * vision start, token_count image pads, vision end; DeepSeek V4.1 appends
 * token_count copies of its image token, including for the marker rows.
 * Mistral 5 appends [IMG] per patch row, with [IMG_BREAK] after each
 * grid line and [IMG_END] instead on the last when separators are enabled.
 * Precondition: has_vision.
 * On error prompt, *span and *embedding are unchanged. */
int renza_prompt_append_vision(const renza_engine *e, renza_tokens *prompt,
                               renza_vision_span *span, renza_vision_embedding *embedding,
                               char *err, size_t errlen);
/* Places an image in a prompt without running the encoder.  Appends to
 * prompt exactly the tokens renza_prompt_append_vision appends for the
 * image's embedding and fills *span: token_start, and an embedding with
 * rows == NULL whose token_count, grid_width, grid_height, fingerprint and
 * key equal those renza_engine_vision_encode_memory returns for the same
 * bytes.  With cached == NULL the file is decoded and its rows are counted
 * from its dimensions; otherwise cached is an embedding of these same bytes
 * from an earlier renza_engine_vision_encode_memory (rows are not read) and
 * supplies those fields, and encoded is not read.
 * Reads only what is fixed when the engine opens: unlike every other call on
 * an engine, it may run while another thread is inside a call on the engine
 * or its session, and it never returns RENZA_ENGINE_DEAD.
 * Precondition: has_vision.  Errors: RENZA_ERROR (undecodable image, an
 * image the encoder would refuse for its dimensions).  On error prompt and
 * *span are unchanged. */
int renza_prompt_plan_vision(const renza_engine *e, renza_tokens *prompt,
                             renza_vision_span *span, const uint8_t *encoded,
                             size_t encoded_len, const renza_vision_embedding *cached,
                             char *err, size_t errlen);
/* Frees rows and zeroes the embedding.  NULL is a no-op. */
void renza_vision_embedding_free(renza_vision_embedding *embedding);

/* Called inside sync after each prompt chunk reaches the session state:
 * done is the number of prompt tokens the state now holds, total the prompt
 * length; the first call comes before anything is read, with done the
 * tokens resumed from (renza_session_reused).  Only the session's read-only
 * queries may be called from it; they reflect the state at done. */
typedef void (*renza_progress_fn)(void *ud, int done, int total);
/* Polled inside sync between prompt chunks, between the layers of a chunk and
 * between windows; true stops the sync. A chunk stopped part-way is not
 * counted: the state is the one before it. */
typedef bool (*renza_cancel_fn)(void *ud);

/* Sampling for one decode call.  A zeroed struct is greedy with no filters
 * and no penalties. */
typedef struct {
    float temperature;      /* <= 0: greedy */
    int top_k;              /* 0: off (still capped at 512 candidates for Mistral 5, 64 otherwise) */
    float top_p;            /* <= 0 or >= 1: off */
    float min_p;            /* 0: off */
    int penalty_last_n;     /* 0: no penalties */
    float penalty_repeat;   /* 0 or 1: off */
    float penalty_freq;
    float penalty_present;
    /* Draws are a function of (seed, position), so a replay from the same
     * prefix with the same seed draws the same tokens.  0: the engine draws a
     * seed from the clock where it applies the sampling, at the first decode
     * after a sync and at a decode whose sampling differs from the previous
     * call's: one seed per request, not per call. */
    uint64_t seed;
} renza_sampling;

/* Creates the engine's session for up to ctx_size tokens (prompt plus
 * generation).  Strata holds one live session per engine.  On RENZA_OK the
 * session is empty: pos 0, checkpoint_valid false.  Errors: RENZA_ERROR
 * (ctx_size outside [1, max_context], a session already exists),
 * RENZA_ENGINE_DEAD. */
int renza_session_create(renza_session **out, renza_engine *e, int ctx_size,
                         char *err, size_t errlen);
/* Frees a session made by renza_session_create.  NULL is a no-op. */
void renza_session_free(renza_session *s);

/* Brings the session to exactly prompt.  The engine resumes from the longest
 * state it holds whose tokens (and images) are a whole prefix of prompt (the
 * live state, else one of its checkpoints) and reads the rest; how much it
 * resumed from is renza_session_reused afterwards.  sync(p1) followed by
 * sync(p2), p2 extending p1, ends with the same tokens as sync(p2), not
 * always the same numbers: Strata reads the tail through decode windows or
 * batched depending on where it resumes.  With Strata's prompt cache off
 * (--prompt-cache 0) every sync reads from 0. For Mistral 5 the switch is
 * --prefix-cache 0.
 * Preconditions: 1 <= prompt->len < ctx; every id in the vocabulary.
 * RENZA_OK: tokens == prompt, pos == prompt->len, checkpoint_valid, and the
 * next decode may pass RENZA_TOKEN_NONE.  RENZA_INTERRUPTED: tokens is the
 * prefix of prompt the state holds (possibly empty), the session keeps only
 * the images wholly inside that prefix, and checkpoint_valid is true only
 * when the engine keeps that prefix as its state (for Strata, this requires
 * the prompt cache), so that a sync extending it continues from there;
 * decode needs another sync first.
 * RENZA_ERROR: a refused request (precondition) leaves the session as it
 * was; a failure while reading invalidates it.  RENZA_ENGINE_DEAD. */
int renza_session_sync(renza_session *s, const renza_tokens *prompt,
                       char *err, size_t errlen);
/* sync for a prompt with images.  images (ascending token_start, inside
 * prompt) supply the rows of their positions; their rows need only live for
 * the call.  The session keeps each span's identity (no rows) for the vision
 * queries below.
 * A span may come with rows == NULL (its other fields as from
 * renza_prompt_plan_vision) when it lies wholly inside the state the sync
 * resumes from: the engine holds those positions and does not read them
 * again.  Precondition: every span the sync reads a position of has rows;
 * with the engine's own reuse switched off (--prompt-cache 0 for Strata,
 * --prefix-cache 0 or --max-ckpts 0 for Mistral 5) that is every span. */
int renza_session_sync_multimodal(renza_session *s, const renza_tokens *prompt,
                                  const renza_vision_span *images, size_t image_count,
                                  char *err, size_t errlen);
/* The prompt tokens the last successful or interrupted sync resumed from
 * instead of reading (Strata's RESUME n); 0 before any sync. */
int renza_session_reused(const renza_session *s);

/* Runs one decode window.  token >= 0 is fed first (appended to tokens);
 * RENZA_TOKEN_NONE is allowed only right after a successful sync and samples
 * the token that follows the synced prompt.  Returns n >= 1 sampled tokens in
 * out[0..n), n <= min(budget, cap): out[0] follows token (or the prompt),
 * each out[i] follows out[i-1].  out[0..n-1) are fed by the call (appended
 * to tokens); out[n-1] is not: the server passes it as the next call's
 * token, or stops.  A token of the engine's end-of-generation set ends the
 * run, so it can only be out[n-1].  One call returns more than one token
 * only when the engine drafts (MTP, suffix drafts; renza_engine_spec bounds
 * it); the cancel callback is not polled.  Preconditions: checkpoint_valid;
 * budget >= 1, cap >= 1; room in ctx: with q the position the call reads
 * first (pos for a fed token, pos - 1 for RENZA_TOKEN_NONE), the call is
 * refused when q + 2 > ctx, and when q + renza_engine_spec > ctx the window
 * holds the fed token alone (n is 1).
 * Strata reads the prompt's last token in the first window.  For a token >= 0
 * right after a sync, Strata syncs prompt + token and decodes from there;
 * same tokens, but it reads again what it did not keep (all of it with the
 * prompt cache off), with no progress or cancel callback. Mistral 5 has
 * already fed the last prompt token at sync: NONE samples one token and
 * an explicit token starts a regular window.
 * Errors (negative): RENZA_ERROR (a refused call leaves the session as it
 * was; a failure invalidates it), RENZA_ENGINE_DEAD. */
int renza_session_decode(renza_session *s, int token, const renza_sampling *sampling,
                         int budget, int *out, int cap, char *err, size_t errlen);

/* Truncates tokens to pos (no-op when pos >= renza_session_pos(s)); a
 * negative pos is 0.
 * Keeps the token prefix, restoring the engine state in place where possible.
 * Otherwise (always for a Qwen rewind that truncates tokens), checkpoint_valid
 * becomes false: the next sync of a prompt starting with the kept tokens
 * rebuilds the state.
 * Images not wholly below pos are dropped. */
void renza_session_rewind(renza_session *s, int pos);
/* Empties the session: tokens empty, pos 0, no images, checkpoint_valid
 * false. */
void renza_session_invalidate(renza_session *s);

/* Saved sessions, for a disk cache of conversations (the server's KV
 * store).  A saved session is the engine's state for tokens, bound to the
 * model files and engine settings that give the state its meaning; Strata's
 * is its session file (STRSESS v1). Mistral 5 uses RNZANCX v1 for text,
 * with the same state in RAM snapshots.
 * Not from a callback.
 *
 * Writes the session's state to a new file at path (replacing one there).
 * Available only when checkpoint_valid, which a progress callback never
 * sees: RENZA_UNAVAILABLE otherwise (also with Strata's prompt cache off);
 * no file is written. Mistral 5 can save a valid live state even with
 * --prefix-cache 0. Strata ends the request in flight first, as the next
 * sync would.  The session continues with the same tokens; on Strata the
 * next decode starts a new request as a decode that feeds a token right
 * after a sync does.  Errors: RENZA_ERROR (a session holding images; the
 * engine refused or failed to write the file: path holds no new saved
 * session, and the session continues as for RENZA_OK), RENZA_ENGINE_DEAD. */
int renza_session_save(renza_session *s, const char *path, char *err, size_t errlen);
/* Replaces the session's state with a saved one: bytes bytes at fp's
 * position, as renza_session_save wrote them.  On RENZA_OK tokens are the
 * saved ones, no images, checkpoint_valid; fp is just past the bytes; the
 * next decode may pass RENZA_TOKEN_NONE only when the save followed a sync.
 * Up-front checks refuse a file saved with another model or engine
 * configuration, corruption found before transfer, or a history too long for
 * the session.  Errors (RENZA_ERROR, fp's position unspecified): a refusal
 * or read failure before touching the state leaves the session as it was.
 * A failure after touching the state, including corruption found during
 * transfer, invalidates the session (the engine stays usable).
 * RENZA_ENGINE_DEAD only when the engine was or went dead (a device fault). */
int renza_session_load(renza_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen);

/* A saved conversation in host RAM. Snapshots are not synchronised: capture
 * and install run on the engine thread, outside callbacks. Do not capture
 * into or free a snapshot while another thread writes it.
 *
 * Pass *snap == NULL for a new snapshot, or update an existing one (Strata
 * can reuse its unchanged prefix). Same availability, image refusal and
 * request-ending behaviour as save. RENZA_OK on success; RENZA_UNAVAILABLE
 * without the feature or a saveable checkpoint, RENZA_ERROR on refusal, or
 * RENZA_ENGINE_DEAD. On failure *snap is unchanged or empty (NULL, zero
 * bytes), never a partial snapshot: test *snap afterwards. A failed capture
 * may have freed the snapshot passed, so keep no other pointer to it. */
int renza_session_capture(renza_session *s, renza_snapshot **snap, char *err, size_t errlen);
/* Does not consume snap. Ends the request in flight. As for load, success
 * restores the saved history, unread-token state and checkpoint; a refusal
 * (also a snapshot taken with another model or engine configuration) leaves
 * the history alone, a transfer failure invalidates it. RENZA_OK,
 * RENZA_ERROR, RENZA_ENGINE_DEAD, or RENZA_UNAVAILABLE on an engine without
 * snapshots. */
int renza_session_install(renza_session *s, const renza_snapshot *snap, char *err, size_t errlen);
/* Writes the same file as save, using only snap. May run on another thread
 * while the session serves a request. RENZA_OK, or RENZA_ERROR with no file
 * left at path. */
int renza_snapshot_write(const renza_snapshot *snap, const char *path, char *err, size_t errlen);
/* Host bytes held; zero for NULL. */
size_t renza_snapshot_bytes(const renza_snapshot *snap);
/* Accepts NULL. */
void renza_snapshot_free(renza_snapshot *snap);

/* Read-only queries. */
int renza_session_pos(const renza_session *s);
int renza_session_ctx(const renza_session *s);
/* The exact token history the state corresponds to (what sync was given plus
 * what decode fed); pos == tokens->len.  Owned by the session and changed by
 * the mutating calls. */
const renza_tokens *renza_session_tokens(const renza_session *s);
/* The length of the common prefix of tokens and prompt; 0 when
 * checkpoint_valid is false. */
int renza_session_common_prefix(const renza_session *s, const renza_tokens *prompt);
/* True when the state matches tokens and can be continued by decode or
 * extended by sync without a rebuild. */
bool renza_session_checkpoint_valid(const renza_session *s);

/* One callback each; NULL clears it.  They stay set until changed. */
void renza_session_set_progress(renza_session *s, renza_progress_fn fn, void *ud);
void renza_session_set_cancel(renza_session *s, renza_cancel_fn fn, void *ud);
/* UI-only progress, called inside sync like the progress callback.  It may
 * report inside a prompt chunk: done is not a point the state holds or can
 * be kept at.  Strata makes no such reports. */
void renza_session_set_display_progress(renza_session *s, renza_progress_fn fn, void *ud);

/* Vision identity, pure on the session's spans; the caller checks the token
 * prefix separately.  A session whose checkpoint is not valid never matches.
 *
 * Prefix: every session image equals images[i] in token_start, token_count
 * and fingerprint, and the first extra request image (if any) starts at or
 * after pos. */
bool renza_session_vision_prefix_matches(const renza_session *s,
                                         const renza_vision_span *images, size_t image_count);
/* Prefix, and the same number of images. */
bool renza_session_vision_state_matches(const renza_session *s,
                                        const renza_vision_span *images, size_t image_count);
/* Every session image equals images[i] in token_count and fingerprint,
 * ignoring positions; extra request images allowed. */
bool renza_session_vision_fingerprint_prefix_matches(const renza_session *s,
                                                     const renza_vision_span *images,
                                                     size_t image_count);
/* When images has the session's count and every token_count and fingerprint
 * matches, copies the session's token_start into each span and returns true;
 * otherwise leaves images unchanged.  Says nothing about the text history. */
bool renza_session_rebase_vision_state(const renza_session *s,
                                       renza_vision_span *images, size_t image_count);
/* True while the session holds image-conditioned state or a sync with images
 * is in progress. */
bool renza_session_has_vision_state(const renza_session *s);

/* A session shell holding tokens as a valid checkpoint (ctx 0, no engine),
 * for the server's routing tests: the queries, rewind, invalidate and the
 * vision checks work on it; sync and decode fail.  Free it with
 * renza_session_free_test_checkpoint. */
renza_session *renza_session_new_test_checkpoint(const int *tokens, int n);
void renza_session_free_test_checkpoint(renza_session *s);
/* Replaces the session's image identities with copies of images'
 * (token_start, token_count, grid, fingerprint, key; no rows).  images must
 * be in ascending token_start order, as for sync_multimodal. */
void renza_session_set_test_images(renza_session *s, const renza_vision_span *images,
                                   size_t image_count);
/* The server's canonical-rewrite rule, pure: true unless 0 <= common ==
 * live_len <= canonical_len. */
bool renza_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common);

/* Writes the formatted message to fp, coloured by type when fp is a
 * terminal. */
void renza_log(FILE *fp, renza_log_type type, const char *fmt, ...);
void renza_vlog(FILE *fp, renza_log_type type, const char *fmt, va_list ap);
bool renza_log_is_tty(FILE *fp);

#ifdef __cplusplus
}
#endif

#endif
