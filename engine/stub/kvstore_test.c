/* ds4's KV store (server/ds4_kvstore.c) over the ds4 shim and the stub
 * engine's saved sessions: an evicted conversation is stored, and a later
 * prompt that starts with its text finds it, loads it and reuses its tokens.
 * Then the store's RAM copies, with the writer run on this thread: the sync's
 * wait writes the oldest queued file, as the server's writer would.
 * The tokenizer comes from the native GGUF (argv[1]). */

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_kvstore.h"

static int failures;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                  \
        }                                                                \
    } while (0)

enum { SKIPPED = 77, MIN_TOKENS = 4, BUDGET_MB = 64, KV_QUANT_TAG = 8 };

static const char CONVERSATION[] =
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
    "<|im_start|>assistant\nParis.<|im_end|>\n";
static const char NEXT_TURN[] = "<|im_start|>user\nAnd of Italy?<|im_end|>\n<|im_start|>assistant\n";
static const char OTHER_PROMPT[] = "<|im_start|>user\nSomething else entirely<|im_end|>\n";
static const char FIRST_TURN[] = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n";
static const char REPLY[] = "Rome.<|im_end|>\n";
static const char COLOURS[] =
    "<|im_start|>user\nName a primary colour.<|im_end|>\n"
    "<|im_start|>assistant\nRed.<|im_end|>\n";
static const char NUMBERS[] =
    "<|im_start|>user\nName an even number.<|im_end|>\n"
    "<|im_start|>assistant\nFour.<|im_end|>\n";
enum { RAM_COPIES = 3, RAM_COPIES_FULL = 2 };

static bool tokens_equal(const ds4_tokens *a, const ds4_tokens *b) {
    return a->len == b->len && ds4_tokens_starts_with(a, b);
}

static char log_text[1 << 16];

static void log_line(void *ud, ds4_kvstore_log_type type, const char *msg) {
    (void)ud;
    (void)type;
    fprintf(stderr, "%s\n", msg);
    const size_t used = strlen(log_text);
    snprintf(log_text + used, sizeof(log_text) - used, "%s\n", msg);
}

static void no_lock(void *ud) {
    (void)ud;
}

static int waits;

static void write_oldest(void *ud) {
    waits++;
    CHECK(ds4_kvstore_ram_write_next(ud));
}

static void open_ram_store(ds4_kvstore *kc, const char *dir, int copies) {
    ds4_kvstore_options kopt = ds4_kvstore_default_options();
    kopt.min_tokens = MIN_TOKENS;
    CHECK(ds4_kvstore_open(kc, dir, BUDGET_MB, false, kopt, "renza-kvstore-tests", log_line, NULL));
    ds4_kvstore_ram_open(kc, copies, (ds4_kvstore_ram_sync){kc, no_lock, no_lock, write_oldest});
    log_text[0] = '\0';
    waits = 0;
}

static char *concat(const char *a, const char *b) {
    const size_t n = strlen(a) + strlen(b) + 1;
    char *s = malloc(n);
    snprintf(s, n, "%s%s", a, b);
    return s;
}

static ds4_session *session_of(ds4_engine *e, const char *text, ds4_tokens *tokens) {
    ds4_tokenize_rendered_chat(e, text, tokens);
    return ds4_session_new_test_checkpoint(tokens->v, tokens->len);
}

static bool capture(ds4_kvstore *kc, ds4_engine *e, ds4_session *session, uint64_t *link) {
    return ds4_kvstore_ram_capture(kc, e, session, "evict", NULL, 0, NULL, NULL, link);
}

/* Loads into a fresh session; returns the tokens reused, *ram_id the copy. */
static int load(ds4_kvstore *kc, ds4_engine *e, const char *prompt, uint64_t *ram_id) {
    ds4_session *s = ds4_session_new_test_checkpoint(NULL, 0);
    ds4_tokens effective = {0}, full = {0};
    ds4_kvstore_load_result r = {0};
    const int loaded = ds4_kvstore_try_load_text(kc, e, s, prompt, &effective, &r, NULL, false);
    ds4_tokenize_rendered_chat(e, prompt, &full);
    CHECK(loaded == 0 || (ds4_session_tokens(s)->len == loaded && tokens_equal(&effective, &full)));
    *ram_id = r.ram_id;
    ds4_kvstore_load_result_free(&r);
    ds4_tokens_free(&full);
    ds4_tokens_free(&effective);
    ds4_session_free_test_checkpoint(s);
    return loaded;
}

/* The token count of the published file keyed by text, or 0. */
static uint32_t file_tokens(ds4_kvstore *kc, const char *text) {
    char sha[41];
    ds4_kvstore_sha1_bytes_hex(text, strlen(text), sha);
    char *path = ds4_kvstore_path_for_sha(kc, sha);
    ds4_kvstore_entry e = {0};
    const uint32_t tokens = ds4_kvstore_read_entry_file(path, sha, &e) ? e.tokens : 0;
    ds4_kvstore_entry_free(&e);
    free(path);
    return tokens;
}

/* The one entry file in dir, or NULL. */
static char *entry_path(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return NULL;
    char *path = NULL;
    for (struct dirent *de; (de = readdir(d)) != NULL;) {
        if (de->d_name[0] == '.') continue;
        free(path);
        const size_t n = strlen(dir) + strlen(de->d_name) + 2;
        path = malloc(n);
        snprintf(path, n, "%s/%s", dir, de->d_name);
    }
    closedir(d);
    return path;
}

static void remove_dir(const char *dir) {
    char *path;
    while ((path = entry_path(dir)) != NULL) {
        const int rc = unlink(path);
        free(path);
        if (rc != 0) break;
    }
    rmdir(dir);
}

static void test_store_round_trip(ds4_engine *e, ds4_kvstore *kc, const char *dir) {
    ds4_tokens live = {0};
    ds4_tokenize_rendered_chat(e, CONVERSATION, &live);
    ds4_session *evicted = ds4_session_new_test_checkpoint(live.v, live.len);
    char err[160] = {0};
    CHECK(ds4_kvstore_store_live_prefix(kc, e, evicted, ds4_session_tokens(evicted), live.len,
                                        "evict", NULL, err, sizeof(err)));

    char *path = entry_path(dir);
    CHECK(path != NULL);
    FILE *fp = path ? fopen(path, "rb") : NULL;
    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    CHECK(fp && ds4_kvstore_read_header(fp, &hdr, &text_bytes));
    CHECK(hdr.reason == DS4_KVSTORE_REASON_EVICT && hdr.tokens == (uint32_t)live.len &&
          hdr.quant_bits == KV_QUANT_TAG && text_bytes == strlen(CONVERSATION));
    if (fp) fclose(fp);
    free(path);

    const int other_ids[] = {1, 2, 3};
    ds4_session *next = ds4_session_new_test_checkpoint(other_ids, 3);
    const size_t prompt_len = strlen(CONVERSATION) + strlen(NEXT_TURN);
    char *prompt = calloc(1, prompt_len + 1);
    snprintf(prompt, prompt_len + 1, "%s%s", CONVERSATION, NEXT_TURN);
    ds4_tokens effective = {0};
    ds4_kvstore_load_result result = {0};
    const int loaded = ds4_kvstore_try_load_text(kc, e, next, prompt, &effective, &result, NULL, false);
    CHECK(loaded == live.len && result.tokens == live.len && result.text_bytes == strlen(CONVERSATION));
    CHECK(tokens_equal(ds4_session_tokens(next), &live) && ds4_session_checkpoint_valid(next));
    ds4_tokens full = {0};
    ds4_tokenize_rendered_chat(e, prompt, &full);
    CHECK(ds4_tokens_starts_with(&effective, &live) && tokens_equal(&effective, &full));

    ds4_tokens none = {0};
    ds4_kvstore_load_result missed = {0};
    CHECK(ds4_kvstore_try_load_text(kc, e, next, OTHER_PROMPT, &none, &missed, NULL, false) == 0);

    ds4_kvstore_load_result_free(&result);
    ds4_kvstore_load_result_free(&missed);
    ds4_tokens_free(&none);
    ds4_tokens_free(&full);
    ds4_tokens_free(&effective);
    free(prompt);
    ds4_session_free_test_checkpoint(next);
    ds4_session_free_test_checkpoint(evicted);
    ds4_tokens_free(&live);
}

static void test_visible_suffix_offset(ds4_engine *e) {
    const size_t matched = strlen(CONVERSATION);
    const size_t answer = matched - strlen("<|im_end|>\n");
    ds4_tokens kv = {0};
    ds4_tokenize_rendered_chat(e, "Paris.", &kv);
    CHECK(ds4_kvstore_visible_suffix_offset(e, &kv, CONVERSATION, matched) == answer);
    CHECK(ds4_kvstore_visible_suffix_offset(e, &kv, CONVERSATION, matched - 1) == answer);
    CHECK(ds4_kvstore_visible_suffix_offset(e, &kv, CONVERSATION, answer) == answer);
    ds4_tokens_push(&kv, ds4_token_eos(e));
    CHECK(ds4_kvstore_visible_suffix_offset(e, &kv, CONVERSATION, matched) == matched);
    ds4_tokens_free(&kv);
}

static void test_visible_resume(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    char *text = strdup(CONVERSATION);
    text[strlen(text) - strlen("<|im_end|>\n")] = '\0';
    ds4_tokens live = {0};
    ds4_session *s = session_of(e, text, &live);
    char *prompt = concat(CONVERSATION, NEXT_TURN);
    char *edited = concat(text, " and Lyon.<|im_end|>\n");
    uint64_t id = 0, hit = 0;
    CHECK(ds4_kvstore_ram_capture(&kc, e, s, "evict", CONVERSATION,
                                  DS4_KVSTORE_EXT_THINKING_VISIBLE, "thinking-visible", NULL, &id));
    CHECK(id != 0 && load(&kc, e, prompt, &hit) == live.len && hit == id);
    CHECK(load(&kc, e, edited, &hit) == 0);
    CHECK(ds4_kvstore_ram_write_next(&kc));
    ds4_kvstore_close(&kc);

    open_ram_store(&kc, dir, RAM_COPIES);
    CHECK(load(&kc, e, prompt, &hit) == live.len && hit == 0);
    CHECK(load(&kc, e, edited, &hit) == 0);
    ds4_kvstore_close(&kc);
    ds4_session_free_test_checkpoint(s);
    ds4_tokens_free(&live);
    free(edited);
    free(prompt);
    free(text);
}

/* Longest text prefix across copies and files; a copy beats the file of its
 * key, a longer file beats a copy. */
static void test_ram_lookup_rule(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_tokens first = {0}, conv = {0}, longer = {0};
    ds4_session *s_first = session_of(e, FIRST_TURN, &first);
    ds4_session *s_conv = session_of(e, CONVERSATION, &conv);
    uint64_t first_id = 0, conv_id = 0, hit = 0;
    CHECK(capture(&kc, e, s_first, &first_id) && capture(&kc, e, s_conv, &conv_id));
    CHECK(first_id != 0 && conv_id != 0 && first_id != conv_id);

    char *prompt = concat(CONVERSATION, NEXT_TURN);
    CHECK(load(&kc, e, prompt, &hit) == conv.len && hit == conv_id);
    CHECK(load(&kc, e, FIRST_TURN, &hit) == first.len && hit == first_id);
    while (ds4_kvstore_ram_write_next(&kc)) {}
    CHECK(file_tokens(&kc, CONVERSATION) == (uint32_t)conv.len);
    CHECK(load(&kc, e, prompt, &hit) == conv.len && hit == conv_id);

    char *longer_text = concat(prompt, REPLY);
    ds4_session *s_longer = session_of(e, longer_text, &longer);
    char err[160] = {0};
    CHECK(ds4_kvstore_store_live_prefix(&kc, e, s_longer, ds4_session_tokens(s_longer), longer.len,
                                        "evict", NULL, err, sizeof(err)));
    char *next_prompt = concat(longer_text, NEXT_TURN);
    CHECK(load(&kc, e, next_prompt, &hit) == longer.len && hit == 0);
    CHECK(strstr(log_text, "kv cache ram hit text tokens=") != NULL);

    free(next_prompt);
    free(longer_text);
    free(prompt);
    ds4_session_free_test_checkpoint(s_longer);
    ds4_session_free_test_checkpoint(s_conv);
    ds4_session_free_test_checkpoint(s_first);
    ds4_tokens_free(&longer);
    ds4_tokens_free(&conv);
    ds4_tokens_free(&first);
    ds4_kvstore_close(&kc);
}

/* The capture leaves no file; the writer publishes it, and a store opened
 * afterwards over the directory loads it. */
static void test_ram_file_written_later(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_tokens colours = {0};
    ds4_session *s = session_of(e, COLOURS, &colours);
    uint64_t id = 0, hit = 0;
    CHECK(capture(&kc, e, s, &id));
    CHECK(file_tokens(&kc, COLOURS) == 0);
    CHECK(ds4_kvstore_ram_write_next(&kc) && !ds4_kvstore_ram_write_next(&kc));
    CHECK(strstr(log_text, "reason=evict key=token-text") != NULL && strstr(log_text, "source=ram") != NULL);
    ds4_kvstore_close(&kc);

    ds4_kvstore fresh = {0};
    ds4_kvstore_options kopt = ds4_kvstore_default_options();
    kopt.min_tokens = MIN_TOKENS;
    CHECK(ds4_kvstore_open(&fresh, dir, BUDGET_MB, false, kopt, "renza-kvstore-tests", log_line, NULL));
    char *prompt = concat(COLOURS, NEXT_TURN);
    CHECK(load(&fresh, e, prompt, &hit) == colours.len && hit == 0);
    free(prompt);
    ds4_kvstore_close(&fresh);
    ds4_session_free_test_checkpoint(s);
    ds4_tokens_free(&colours);
}

/* With every copy in use, a new conversation drops the copy unused for
 * longest (after its write); that conversation then comes from its file. */
static void test_ram_limit_drops_oldest(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES_FULL);
    ds4_tokens a = {0}, b = {0}, c = {0};
    ds4_session *s_a = session_of(e, CONVERSATION, &a);
    ds4_session *s_b = session_of(e, COLOURS, &b);
    ds4_session *s_c = session_of(e, NUMBERS, &c);
    uint64_t a_id = 0, b_id = 0, c_id = 0, hit = 0;
    CHECK(capture(&kc, e, s_a, &a_id) && capture(&kc, e, s_b, &b_id));
    char *a_prompt = concat(CONVERSATION, NEXT_TURN);
    char *b_prompt = concat(COLOURS, NEXT_TURN);
    CHECK(load(&kc, e, a_prompt, &hit) == a.len && hit == a_id);

    CHECK(capture(&kc, e, s_c, &c_id) && c_id != a_id && c_id != b_id);
    CHECK(waits > 0 && strstr(log_text, "kv cache ram dropped tokens=") != NULL &&
          strstr(log_text, "reason=limit") != NULL);
    CHECK(file_tokens(&kc, COLOURS) == (uint32_t)b.len);
    CHECK(load(&kc, e, b_prompt, &hit) == b.len && hit == 0);
    CHECK(load(&kc, e, a_prompt, &hit) == a.len && hit == a_id);

    free(b_prompt);
    free(a_prompt);
    ds4_session_free_test_checkpoint(s_c);
    ds4_session_free_test_checkpoint(s_b);
    ds4_session_free_test_checkpoint(s_a);
    ds4_tokens_free(&c);
    ds4_tokens_free(&b);
    ds4_tokens_free(&a);
    ds4_kvstore_close(&kc);
}

/* A conversation leaving again, into its own copy, first waits for the file
 * of its previous departure, which keeps the earlier state. */
static void test_ram_leaving_again_waits(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_tokens a = {0}, a2 = {0};
    ds4_session *s_a = session_of(e, CONVERSATION, &a);
    char *prompt = concat(CONVERSATION, NEXT_TURN);
    char *a2_text = concat(prompt, REPLY);
    ds4_session *s_a2 = session_of(e, a2_text, &a2);
    uint64_t link = 0, hit = 0;
    CHECK(capture(&kc, e, s_a, &link));
    const uint64_t own = link;
    CHECK(file_tokens(&kc, CONVERSATION) == 0);

    CHECK(capture(&kc, e, s_a2, &link) && link == own);
    CHECK(waits == 1 && file_tokens(&kc, CONVERSATION) == (uint32_t)a.len);
    CHECK(strstr(log_text, "kv cache ram waited for file write") != NULL);
    char *a2_prompt = concat(a2_text, NEXT_TURN);
    CHECK(load(&kc, e, a2_prompt, &hit) == a2.len && hit == own);
    CHECK(load(&kc, e, prompt, &hit) == a.len && hit == 0);
    CHECK(ds4_kvstore_ram_write_next(&kc) && file_tokens(&kc, a2_text) == (uint32_t)a2.len);

    free(a2_prompt);
    free(a2_text);
    free(prompt);
    ds4_session_free_test_checkpoint(s_a2);
    ds4_session_free_test_checkpoint(s_a);
    ds4_tokens_free(&a2);
    ds4_tokens_free(&a);
    ds4_kvstore_close(&kc);
}

/* An install the engine refuses falls back to the file; the session was not
 * invalidated, so the copy stays. */
static void test_ram_install_failure_falls_back(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_tokens a = {0};
    ds4_session *s_a = session_of(e, CONVERSATION, &a);
    uint64_t id = 0, hit = 0;
    CHECK(capture(&kc, e, s_a, &id));
    CHECK(ds4_kvstore_ram_write_next(&kc));
    char *prompt = concat(CONVERSATION, NEXT_TURN);
    setenv("RENZA_STUB_NO_SNAPSHOTS", "1", 1);
    CHECK(load(&kc, e, prompt, &hit) == a.len && hit == 0);
    unsetenv("RENZA_STUB_NO_SNAPSHOTS");
    CHECK(strstr(log_text, "kv cache ram install failed") != NULL &&
          strstr(log_text, "snapshots disabled") != NULL);
    CHECK(load(&kc, e, prompt, &hit) == a.len && hit == id);

    free(prompt);
    ds4_session_free_test_checkpoint(s_a);
    ds4_tokens_free(&a);
    ds4_kvstore_close(&kc);
}

static ds4_session *checkpoint(ds4_engine *e, const char *text) {
    ds4_tokens tokens = {0};
    ds4_session *s = session_of(e, text, &tokens);
    ds4_tokens_free(&tokens);
    return s;
}

/* A key-less entry that passes every filter of the lookup but the one on its
 * text. */
static void pass_lookup_filters(ds4_kvstore_ram *c, ds4_engine *e) {
    c->model_id = (uint8_t)ds4_engine_model_id(e);
    c->quant_bits = (uint8_t)ds4_engine_routed_quant_bits(e);
}

static bool write_trailer(void *ud, FILE *fp, const char *text, uint64_t *written) {
    (void)ud;
    *written = fwrite(text, 1, strlen(text), fp);
    return *written == strlen(text);
}

static const ds4_kvstore_trailer_hooks trailer_hooks = {
    .ext_flag = DS4_KVSTORE_EXT_TOOL_MAP,
    .write = write_trailer,
};

static void test_pause_linked(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *first = checkpoint(e, FIRST_TURN);
    ds4_session *s = checkpoint(e, CONVERSATION);
    uint64_t link = 0, hit = 0;
    CHECK(ds4_kvstore_ram_capture(&kc, e, first, "evict", NULL, 0, NULL, &trailer_hooks, &link));
    CHECK(ds4_kvstore_ram_write_next(&kc));
    const ds4_kvstore_ram *c = &kc.ram[0];
    const uint64_t own = link, used = c->used;
    const uint8_t *copy = c->snap.ptr;
    CHECK(c->trailer_bytes != 0 && c->text && c->key && c->reason);
    CHECK(ds4_kvstore_ram_pause(&kc, s, &link));
    CHECK(link == own && c->id == own && c->snap.ptr == copy && c->held && c->used > used);
    CHECK(c->tokens == (uint32_t)ds4_session_tokens(s)->len && c->write_seq == 0);
    CHECK(!c->text && !c->text_bytes && !c->sha[0] && !c->key && !c->reason &&
          !c->trailer && !c->trailer_bytes && !c->ext_flags);
    CHECK(!ds4_kvstore_ram_write_next(&kc) && file_tokens(&kc, CONVERSATION) == 0);
    pass_lookup_filters(&kc.ram[0], e);
    CHECK(load(&kc, e, CONVERSATION, &hit) == ds4_session_tokens(first)->len && hit == 0);
    CHECK(load(&kc, e, OTHER_PROMPT, &hit) == 0);
    CHECK(strstr(log_text, "kv cache ram paused tokens=") != NULL);

    ds4_session_free_test_checkpoint(s);
    ds4_session_free_test_checkpoint(first);
    ds4_kvstore_close(&kc);
}

static void test_pause_free(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES_FULL);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    uint64_t first = 0, link = 0, hit = 0;
    CHECK(capture(&kc, e, a, &first));
    CHECK(ds4_kvstore_ram_pause(&kc, b, &link));
    CHECK(link != 0 && link != first && kc.ram[1].id == link && kc.ram[1].held);
    CHECK(waits == 0 && load(&kc, e, COLOURS, &hit) == ds4_session_tokens(a)->len && hit == first);
    CHECK(ds4_kvstore_ram_write_next(&kc) && !ds4_kvstore_ram_write_next(&kc));

    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_pause_limit(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    ds4_session *c = checkpoint(e, CONVERSATION);
    ds4_session *d = checkpoint(e, OTHER_PROMPT);
    uint64_t held = 0, oldest = 0, newer = 0, link = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, a, &held));
    CHECK(capture(&kc, e, b, &oldest) && capture(&kc, e, c, &newer));
    CHECK(ds4_kvstore_ram_pause(&kc, d, &link));
    CHECK(link != oldest && kc.ram[1].id == link && kc.ram[1].held);
    CHECK(waits == 1 && file_tokens(&kc, NUMBERS) == (uint32_t)ds4_session_tokens(b)->len);
    CHECK(strstr(log_text, "key=token-text reason=limit") != NULL);
    CHECK(ds4_kvstore_ram_pause(&kc, c, &newer));
    const uint64_t clock = kc.ram_clock;
    uint64_t none = 0;
    CHECK(!ds4_kvstore_ram_pause(&kc, b, &none));
    CHECK(none == 0 && kc.ram_clock == clock && strstr(log_text, "ram pause failed tokens=") != NULL);
    CHECK(kc.ram[0].id == held && kc.ram[0].held && kc.ram[1].id == link && kc.ram[1].held &&
          kc.ram[2].id == newer && kc.ram[2].held);

    ds4_session_free_test_checkpoint(d);
    ds4_session_free_test_checkpoint(c);
    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_pause_waits(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *first = checkpoint(e, FIRST_TURN);
    ds4_session *s = checkpoint(e, CONVERSATION);
    uint64_t link = 0;
    CHECK(capture(&kc, e, first, &link) && file_tokens(&kc, FIRST_TURN) == 0);
    CHECK(ds4_kvstore_ram_pause(&kc, s, &link));
    CHECK(waits == 1 && file_tokens(&kc, FIRST_TURN) == (uint32_t)ds4_session_tokens(first)->len);
    CHECK(strstr(log_text, "ram waited for file write") != NULL && !ds4_kvstore_ram_write_next(&kc));

    ds4_session_free_test_checkpoint(s);
    ds4_session_free_test_checkpoint(first);
    ds4_kvstore_close(&kc);
}

static void test_pause_refused(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES_FULL);
    ds4_session *first = checkpoint(e, FIRST_TURN);
    ds4_session *s = checkpoint(e, CONVERSATION);
    uint64_t link = 0, none = 0, hit = 0;
    CHECK(capture(&kc, e, first, &link) && ds4_kvstore_ram_write_next(&kc));
    const uint64_t own = link, used = kc.ram[0].used;
    setenv("RENZA_STUB_NO_SNAPSHOTS", "1", 1);
    CHECK(!ds4_kvstore_ram_pause(&kc, s, &link));
    CHECK(!ds4_kvstore_ram_pause(&kc, s, &none));
    unsetenv("RENZA_STUB_NO_SNAPSHOTS");
    CHECK(none == 0 && kc.ram[1].id == 0 && !kc.ram[1].held);
    CHECK(link == own && kc.ram[0].used == used && !kc.ram[0].held);
    CHECK(load(&kc, e, FIRST_TURN, &hit) == ds4_session_tokens(first)->len && hit == own);
    CHECK(strstr(log_text, "ram pause failed tokens=") != NULL && strstr(log_text, "snapshots disabled") != NULL);

    ds4_session_free_test_checkpoint(s);
    ds4_session_free_test_checkpoint(first);
    ds4_kvstore_close(&kc);
}

static void test_resume(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    uint64_t link = 0, hit = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, a, &link));
    kc.continued_last_store_tokens = MIN_TOKENS;
    CHECK(ds4_kvstore_ram_resume(&kc, b, link));
    CHECK(tokens_equal(ds4_session_tokens(b), ds4_session_tokens(a)) && ds4_session_checkpoint_valid(b));
    CHECK(kc.continued_last_store_tokens == MIN_TOKENS);
    CHECK(kc.ram[0].id == link && !kc.ram[0].held && !kc.ram[0].text);
    pass_lookup_filters(&kc.ram[0], e);
    CHECK(load(&kc, e, COLOURS, &hit) == 0 && !ds4_kvstore_ram_write_next(&kc));
    CHECK(strstr(log_text, "kv cache ram resumed tokens=") != NULL);

    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_resume_refused(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    uint64_t link = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, a, &link));
    setenv("RENZA_STUB_NO_SNAPSHOTS", "1", 1);
    CHECK(!ds4_kvstore_ram_resume(&kc, b, link));
    unsetenv("RENZA_STUB_NO_SNAPSHOTS");
    CHECK(ds4_session_checkpoint_valid(b) && !tokens_equal(ds4_session_tokens(b), ds4_session_tokens(a)));
    CHECK(!kc.ram[0].id && !kc.ram[0].snap.ptr && !kc.ram[0].held);
    CHECK(strstr(log_text, "ram resume failed tokens=") != NULL && strstr(log_text, "snapshots disabled") != NULL);
    CHECK(strstr(log_text, "key=none reason=install-failed") != NULL);

    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_capture_skips_held(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES_FULL);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    ds4_session *c = checkpoint(e, CONVERSATION);
    uint64_t held = 0, released = 0, link = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, a, &held));
    CHECK(ds4_kvstore_ram_pause(&kc, b, &released) && ds4_kvstore_ram_resume(&kc, b, released));
    CHECK(capture(&kc, e, c, &link) && link != released && link != held);
    CHECK(strstr(log_text, "key=none reason=limit") != NULL);
    link = 0;
    CHECK(capture(&kc, e, b, &link));
    CHECK(ds4_kvstore_ram_resume(&kc, b, held));
    CHECK(tokens_equal(ds4_session_tokens(b), ds4_session_tokens(a)));
    ds4_kvstore_ram_wait_writes(&kc);

    ds4_session_free_test_checkpoint(c);
    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_capture_all_held(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES_FULL);
    ds4_session *a = checkpoint(e, COLOURS);
    ds4_session *b = checkpoint(e, NUMBERS);
    ds4_session *c = checkpoint(e, CONVERSATION);
    uint64_t first = 0, second = 0, link = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, a, &first) && ds4_kvstore_ram_pause(&kc, b, &second));
    CHECK(!capture(&kc, e, c, &link) && !ds4_kvstore_ram_write_next(&kc));
    CHECK(ds4_kvstore_ram_resume(&kc, c, first) && tokens_equal(ds4_session_tokens(c), ds4_session_tokens(a)));
    CHECK(ds4_kvstore_ram_resume(&kc, c, second) && tokens_equal(ds4_session_tokens(c), ds4_session_tokens(b)));

    ds4_session_free_test_checkpoint(c);
    ds4_session_free_test_checkpoint(b);
    ds4_session_free_test_checkpoint(a);
    ds4_kvstore_close(&kc);
}

static void test_drop_held(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *s = checkpoint(e, COLOURS);
    uint64_t link = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, s, &link));
    ds4_kvstore_ram_drop(&kc, link, "disconnect");
    CHECK(!kc.ram[0].id && !kc.ram[0].held && !kc.ram[0].snap.ptr);
    CHECK(strstr(log_text, "key=none reason=disconnect") != NULL);
    CHECK(!ds4_kvstore_ram_resume(&kc, s, link) && ds4_session_checkpoint_valid(s));
    CHECK(strstr(log_text, "ram resume failed tokens=0:") != NULL);

    ds4_session_free_test_checkpoint(s);
    ds4_kvstore_close(&kc);
}

static void test_capture_after_resume(ds4_engine *e, const char *dir) {
    ds4_kvstore kc = {0};
    open_ram_store(&kc, dir, RAM_COPIES);
    ds4_session *first = checkpoint(e, FIRST_TURN);
    ds4_session *s = checkpoint(e, CONVERSATION);
    uint64_t link = 0, hit = 0;
    CHECK(ds4_kvstore_ram_pause(&kc, first, &link) && ds4_kvstore_ram_resume(&kc, first, link));
    const uint64_t own = link;
    const ds4_kvstore_ram *c = &kc.ram[0];
    const uint8_t *copy = c->snap.ptr;
    CHECK(ds4_kvstore_ram_capture(&kc, e, s, "evict", NULL, 0, NULL, &trailer_hooks, &link));
    CHECK(link == own && c->snap.ptr == copy && !c->held && c->write_seq != 0);
    CHECK(c->key && !strcmp(c->key, "token-text") && c->reason && !strcmp(c->reason, "evict"));
    CHECK(c->text && !strcmp(c->text, CONVERSATION) && c->trailer_bytes == strlen(CONVERSATION));
    CHECK(load(&kc, e, CONVERSATION, &hit) == ds4_session_tokens(s)->len && hit == own);
    CHECK(file_tokens(&kc, CONVERSATION) == 0 && ds4_kvstore_ram_write_next(&kc));
    ds4_kvstore_close(&kc);

    ds4_kvstore fresh = {0};
    open_ram_store(&fresh, dir, RAM_COPIES);
    CHECK(load(&fresh, e, CONVERSATION, &hit) == ds4_session_tokens(s)->len && hit == 0);
    ds4_kvstore_close(&fresh);
    ds4_session_free_test_checkpoint(s);
    ds4_session_free_test_checkpoint(first);
}

static void run(const char *what, void (*test)(ds4_engine *, const char *), ds4_engine *e) {
    char dir[] = "/tmp/renza-kvstore-ram-tests.XXXXXX";
    if (!mkdtemp(dir)) {
        perror("renza-kvstore-tests: mkdtemp");
        failures++;
        return;
    }
    const int before = failures;
    test(e, dir);
    printf("renza-kvstore-tests: %s: %s\n", what, failures == before ? "ok" : "FAILED");
    remove_dir(dir);
}

int main(int argc, char **argv) {
    const char *gguf = argc > 1 ? argv[1] : "";
    if (access(gguf, R_OK) != 0) {
        printf("SKIP: no native GGUF at '%s'\n", gguf);
        return SKIPPED;
    }
    ds4_engine_options opt = {0};
    opt.model_path = gguf;
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) return 1;
    char dir[] = "/tmp/renza-kvstore-tests.XXXXXX";
    if (!mkdtemp(dir)) {
        perror("renza-kvstore-tests: mkdtemp");
        return 1;
    }
    ds4_kvstore kc = {0};
    ds4_kvstore_options kopt = ds4_kvstore_default_options();
    kopt.min_tokens = MIN_TOKENS;
    CHECK(ds4_kvstore_open(&kc, dir, BUDGET_MB, false, kopt, "renza-kvstore-tests", log_line, NULL));

    const int before = failures;
    test_store_round_trip(e, &kc, dir);
    printf("renza-kvstore-tests: evict save, prefix match, load, reused tokens: %s\n",
           failures == before ? "ok" : "FAILED");

    ds4_kvstore_close(&kc);
    remove_dir(dir);

    test_visible_suffix_offset(e);
    run("visible key resumes before EOS from RAM and file", test_visible_resume, e);
    run("RAM copy found by the file lookup's rule", test_ram_lookup_rule, e);
    run("RAM copy's file written later, loaded by a fresh store", test_ram_file_written_later, e);
    run("limit drops the copy unused for longest", test_ram_limit_drops_oldest, e);
    run("leaving again waits for the previous write", test_ram_leaving_again_waits, e);
    run("refused install falls back to the file", test_ram_install_failure_falls_back, e);
    run("pause keeps the linked copy but not its key", test_pause_linked, e);
    run("pause without a link takes a free entry", test_pause_free, e);
    run("pause skips held entries and fails when all are held", test_pause_limit, e);
    run("pause waits for the previous write", test_pause_waits, e);
    run("refused pause preserves the previous copy and key", test_pause_refused, e);
    run("resume installs the paused tokens without a lookup key", test_resume, e);
    run("refused resume drops the paused copy", test_resume_refused, e);
    run("capture can replace a resumed copy but not a held one", test_capture_skips_held, e);
    run("capture fails when all entries are held", test_capture_all_held, e);
    run("disconnect drops a held copy", test_drop_held, e);
    run("departure after resume restores the key and queues the file", test_capture_after_resume, e);
    ds4_engine_close(e);
    if (failures) {
        fprintf(stderr, "renza-kvstore-tests: %d failed\n", failures);
        return 1;
    }
    printf("renza-kvstore-tests: ok\n");
    return 0;
}
