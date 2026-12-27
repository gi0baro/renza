# /// script
# requires-python = ">=3.14"
# ///
"""Tune renza's engine settings on this machine by measuring decode and prompt speed.

    uv run tools/calibrate.py [--phase decode|prefill|both|combined] [--step NAME | --chunks A B]
                             [--center CHUNK] [--floor CHUNK] [--log-dir DIR] [--dry-run]
                             -- RENZA-COMMAND ... -- ENGINE-FLAGS ...
    uv run tools/calibrate.py --phase A|B|B-confirm|C [--step NAME | --candidates NAME ...]
                             [--noise A-LOG] [--log-dir DIR] [--dry-run] -- RENZA-COMMAND ...

The command is the full renza command line, its engine part after its own `--`. A setting is a flag or an
environment variable of the engine. The tool starts the command once per measurement (the candidate's flags replaced,
or added if absent, the rest as given; the candidate's variables set in the server's environment, the rest of the
environment inherited; every Qwen start also gets STRATA_NO_ARENA_THP=1, QWEN_TEST_ENV), waits for /v1/models, sends
greedy streamed chat completions with thinking off, and stops the server before the next start. URL, port and API key come from the command's --host, --port and --api-key.

The command's model GGUF selects the procedure by its general.architecture: mistral5 runs NemoChonk's procedure,
deepseek41 DeepSeek's, otherwise Qwen's. --phase decode tunes decode speed, prefill the time to read prompts.
For Qwen the settings a chosen phase tunes are reset before its base measurement, so the old calibration is not
the baseline. --phase both (the default) runs decode and then prefill for Qwen, decode and then combined for
DeepSeek, each second phase at the decode result.

Qwen decode phase. Steps 1-4 each change one setting in isolation: every candidate is the command with no tuned setting
plus that setting, against that command as measured in the first start (reused). A climb measures both neighbours of
its starting value, then one step at a time in the faster direction while it improves: a step faster than the best so
far continues; one not faster but within 2% of the best (FLAT_BAND) gets one more step, so a flat first step does not
end the climb; a step more than 2% below the best, or the second step in a row that is not faster, ends it.
  1. --pool-workers, the PCIe share on automatic: from the engine's own count (in the first start's log) in steps
     of 1.
  2. --pcie-frac: the engine's PcieAuto sets the share from the CPU pool's speed and the link; from the share it
     settled on in the first start, fixed shares in steps of 0.05.
  3. --spec-min-p: 0.5 first, the middle of its useful range (up to 0.2 it cuts next to nothing, at 1.0 drafting
     is off), then in 0.1 steps between 0.1 and 0.9, all against the engine's 0.0.
  4. The adaptive expert tier, as three quantities per decode window, as one mechanism (each climb at the tier
     values chosen so far): how often it adapts (--adapt-every, steps of 1), how many experts it swaps per window
     (--adapt-swaps = that rate times --adapt-every, steps of 8 per window) and how much of the usage counts it
     keeps per window (--adapt-decay = that memory to the power --adapt-every, steps of 0.02). Each climb holds the
     other two per-window quantities; they start at the engine's (24 swaps and 0.7 ** (1/4) per window). Then, at
     the tier's result, STRATA_ADAPT_FETCH unset (off), 1 (the PCIe share also admits experts into the tier) and 2
     (instead of the tier's own copies), a start each; only if a mode is faster than unset, two climbs at that mode
     on the admission's thresholds: STRATA_ADAPT_FETCH_MIN from the engine's 1.0 in steps of 0.5 (at least 0.5),
     then STRATA_ADAPT_FETCH_MARGIN from 0.5 in steps of 0.25 (at least 0) at the MIN chosen. The step's last
     result (the tier's, or the tier's with the fetch settings) enters the combination together.
  5. Combination: the fastest value of steps 1-3 and the result of step 4, each when it beat the default, sorted by
     that gain, added one at a time to the defaults; each addition is kept if the set is faster with it than
     without, else dropped. The first addition is its own start (the defaults plus that value), reused.
  6. Leave-one-out confirmation: for each pick in the final combination, one start of that final set minus the
     pick, compared with the combination's measurement (reused). The tier's three flags are one pick and the
     fetch mode with its thresholds another; each other setting is one pick. A pick stays only if the set with it
     beats the set without it by more than 3% (MIN_GAIN). All comparisons use the same final combination, not the
     set after earlier drops; failed picks are removed together, with no further rounds. A pick whose comparison
     start fails is dropped (no evidence for it); a single pick has no start of its own (its set minus it is the
     base, which the last comparison measures). If every pick is dropped the result is the base, with no further
     start. Otherwise the confirmed set against
     the command with no tuned setting, a fresh start each, back to back: the set stays only if more than 3%
     faster, else the result is the engine's defaults. Start-ups, the adaptive tier and the OS move single
     measurements by a few percent. Steps 1-5 only choose what to measure next.
Decode tok/s of one request: its completion tokens minus one over the time from the first streamed text to the last.
The measured rounds are the turns of three conversations, as an agent's session grows: round N sends turn N of each
conversation with the earlier turns and the model's own answers as history, so no start answers the same text twice
(answering it again lets the expert tier learn those very texts) and the server reuses each conversation's prefix.
Every start goes through the same turns, so starts compare. The warm-ups use prompts of their own. A round is the
median over the conversations; a candidate's value is the median over its rounds.

Qwen prefill phase. Its base is the command as given with the decode result (both), or the command and the environment
as given (prefill: their decode settings stay), always without --kv-disk-dir and --kv-disk-space-mb, so no start reads
a prompt's KV that an earlier start stored. Every start runs one warm-up prompt, then the same workload: cold prompts
of about 8K, 32K and 128K tokens, each a fresh conversation, then one conversation that opens at about 32K tokens and
grows to about 120K in turns of 2K, 3K and 4K new tokens (in turn), with the model's answers as history, so the server
reuses its prefix as an agent's session does. The text is renza's own sources (engine/strata/src and server/, files
in sorted path order, concatenated), each prompt its own slice of it, followed by a short question; answers are 16
tokens at most. Sizes are estimated at CHARS_PER_TOKEN (no tokenizer); the engine's lines give the real counts. A
start's value is its total prompt time: the sum of T over the workload's lines `strata serve: prompt N tokens = R
reused + X read in T ms`; lower is better (every comparison below is on that total; the report gives the cold prompts,
the growing conversation's first turn included, and the later turns apart, read tokens over ms). Each candidate
alone against the phase's base (the first start, reused):
  1. STRATA_SELECT_TWO_PASS unset (off) / 1.
  2. STRATA_PREFILL_CPU_SHARE unset (the engine's default: on where it arms it) / 0 (off); if 0 is not faster and the
     base's log shows the share on, a climb of STRATA_PREFILL_CPU_SHARE_MAX from the limit that log gives (3072 on
     this machine) in steps of 1024 (at least 1024), with the decode phase's climb rules.
  3. STRATA_NV_CHUNK unset (chunks up to 32768) / 16 (16384) / 0 (8192).
The two-pass scores give the same output bits: they are kept when not slower than what they are compared with (the
total prompt time at most the other's). The CPU share and the chunk ceiling change the rounding:
each is kept when faster, and the final confirmation asks them for more than MIN_GAIN. Combination as decode step 5
with these rules: each step's winner that beat the base (two-pass: was not slower), highest gain first, added one
at a time; an addition stays when the set is faster with it (two-pass: not slower). Each knob is one pick
(the CPU share and its _MAX together). Leave-one-out confirmation as in decode: one start of the final combination
minus each pick, against the combination's reused measurement. Two-pass stays when the set with the pick is
not slower; every other pick needs more than MIN_GAIN. Failed picks are removed together, with no further rounds.
Then a fresh start of the base and one of the confirmed set, back to back: any non-identical pick in the set asks
for more than MIN_GAIN over the base; only identical picks ask for not slower. Otherwise the result is the base.

DeepSeek uses the same workloads (always three decode warm-up rounds and three measured rounds) and climb rules.
The command has DSpark on, --cpu-threads 6 or 8 and the PCIe share on automatic. DS4_STREAM, DS4_COPY_PIN and
DS4_DSPARK_VRAM are inherited unchanged, DS4_STREAM_FORCE is removed, and every start gets --verbose with the
reserve unchanged. The chunk is a server flag, not an engine flag.
  Decode: measure the command and environment as given, then each step at the result so far. The winning start of
  one step is the next step's base; there is no combination or confirmation. --step NAME with --phase decode runs
  just that step against the given command (the flag without its leading --, or the variable name).
  1. DS4_DSPARK_HOT_EXP from the given value (16 if unset) in steps of 8 within 0..128. Measure both neighbours,
     then climb in the faster direction as for Qwen; keep the fastest.
  2. --cpu-threads: one start at the other count. From 6, take 8 only if more than 3% (MIN_GAIN) faster; from 8,
     take 6 if no more than 3% slower.
  3. DS4_ENGRAM_CACHE_MB: 512 against unset, one start at the other setting. Keep 512 only if more than 3% faster.
  Prefill: remove the KV disk flags, climb --prefill-chunk from 8192 by 4096 on total prompt time, then combine
  and confirm as for Qwen. --step prefill-chunk runs just the climb. The server's `chat ctx=... prompt done` lines
  supply prompt times and new token counts.
  --phase combined measures the chunk's effect on decode speed and on prompt time together: each start runs the
  decode workload, then the prefill one, on the given command with KV disk flags removed. Without --chunks it walks
  around 8192 in steps of 4096: 8192 first, then outwards on each side while the last step on that side was more
  than FLAT_BAND better than the best so far on that side on either number (decode tok/s, inverse total prompt
  time); a step that improved neither ends that side. --center CHUNK starts it elsewhere and --floor CHUNK keeps
  it from going below that chunk (defaults 8192 and 4096). With --chunks A B it walks from the smaller chunk to
  the larger in steps of 4096, inclusive. The table marks all chunks within FLAT_BAND of both bests.
  --phase both runs decode, then the combined walk around 8192 at the decode result. The final settings include
  the chunk only if every start gave both samples and exactly one chunk is marked; otherwise choose it from the
  table.

NemoChonk (mistral5): run one part at a time on the current nemochonk preset, drafting on. Every start removes
both KV disk flags, samples free VRAM on GPU 0 and sums RENZA_NCX_STATS=1. Writing is the decode workload with
three warm-up rounds. Reading is the prefill workload. Writing at depth continues the 128K cold conversation with
the three turns of the first decode conversation; its median excludes turns that did not reuse the long prefix.
  A: all three measurements. --step noise repeats the preset. cpu-experts: an explicit --cpu-experts also
  replaces the engine's start-up timing of the CPU / upload split by fixed caps (and lets the CPU serve drafted
  windows), so a count cannot be compared with the automatic policy alone: two starts, --cpu-experts 8 and 6,
  give 8 against automatic (the policy), 6 against 8 (the threads) and 6 against automatic (6 is kept for the
  chunk step when within 3% of automatic on all three). chunk compares NCX_PP_CHUNK unset with 0 (no borrowing)
  at that result, on reading and writing at depth (change for >3% on both). Alone, each step starts at the
  given preset.
  B: one base, then each named candidate alone against it, in this order (default all; --step NAME for one):
  kv (--kv q8), exp_i8 (NCX_EXP_I8=1), iq_fp32 (NCX_IQ_FP32=0), grouped_i8 (NCX_GROUPED_I8=1). Every start runs
  the same three measurements in the same order as the base (the expert pool's state depends on what ran
  before); the table says what each candidate is judged on: kv on reading and depth, exp_i8 and iq_fp32 on
  writing and depth, grouped_i8 on reading. --noise A-LOG shows A's noise alongside. No automatic choices. --step chunk repeats A's chunk comparison with NCX_GROUPED_I8=1.
  B-confirm --candidates NAME ...: one start with the named changes together, all three measurements.
  C: one start on the preset with default sampling and thinking, seed 5505 instead of the greedy request options.
  --step nodraft: the same start with --spec 0 (drafting off, its head not loaded), a reference only.
  Dry runs assume six threads win. A and B run separately: apply the reviewed settings to the preset between parts.

For Qwen and DeepSeek it prints each step's candidates (decode: every round's tok/s and the median; prefill: the
total prompt ms, cold and later turns), what each step kept, for Qwen the share PcieAuto settled on and any move of the share during a start's
measured rounds, any confirmations, where each default comes from, the starts and the wall time, and as the last line the
tuned settings in one line: the variables as NAME=value, any tuned server flags (DeepSeek's --prefill-chunk), `--`,
then the engine flags. Replace the settings that were tuned; leave other settings as given. In run-renza.sh export
variables before `exec` and put flags into `args` before or after its `--` as shown. A single step's line is its
unconfirmed result; a standalone combined walk prints only comparisons, not a settings line. --log-dir DIR saves
each start's whole server output in a separate file; without it, no files are written.
--dry-run prints every command a run would start (with its variables), with its step, the prefill workload's sizes
and an estimate of the wall time, and starts nothing. It assumes the most starts. For Qwen every candidate improves,
except STRATA_PREFILL_CPU_SHARE=0, so that the climb of its limit is listed; leave-one-out starts are slower, so all
picks stay for the final comparison. It assumes a share settled at a native pack's start-up default, and START_SECONDS,
the request times and the prompt speeds below.
The DeepSeek dry run climbs towards the farther bound, takes the other thread count and cache setting, and
walks the full chunk range in combined and both. Dry runs never write server logs.
"""
import argparse
import json
import math
import os
import re
import shlex
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

MIN_GAIN = 0.03
MIN_WORKERS = 2
FLAT_BAND = 0.02                   # a step this close below the best so far is flat, not worse (see Climb)
# fixed shares around PcieAuto's, in its own resolution (it rounds to 0.05); 1.0: every missed expert over PCIe
PCIE_STEP = 0.05
# --spec-min-p from the engine's 0.0 (the window always takes every draft guess) up in 0.1 steps; at 1.0 the window
# practically never extends, which is drafting off (engine.cpp, the window's T)
SPEC_START, SPEC_STEP, SPEC_MAX = 0.5, 0.1, 0.9
ROUNDS = 3                         # the turns of each conversation
FIRST_WARM_UPS = 2                 # rounds before measuring, after the first start and after each later one
LATER_WARM_UPS = 1
# warm-up rounds of every start with the share on automatic (no --pcie-frac), so both sides of a comparison are
# measured after PcieAuto settled: it settles after 240 decode windows (48 + 96 + 96, engine.cpp PcieAuto::window); a
# window gives at most --spec tokens, so at the reference --spec 4 a 128-token answer can take as few as 32 windows:
# 8 requests, three rounds of the three prompts
SETTLE_WARM_UPS = 3
# the adaptive tier: every --adapt-every decode windows it swaps up to --adapt-swaps of the most-routed missing
# experts into VRAM, then multiplies the usage counts by --adapt-decay (engine.cpp)
ADAPT_FLAGS = ("--adapt-every", "--adapt-swaps", "--adapt-decay")
TIER_RATE_STEP = 8                 # swaps per window (32 swaps at every 4 windows)
TIER_MEMORY_STEP = 0.02            # usage kept per window
TIER_MEMORY_MIN, TIER_MEMORY_MAX = 0.5, 0.99   # 1.0 would never forget
# the PCIe share's admission into the tier (engine.cpp adapt_fetch): 1 beside the tier's copies from RAM, 2 instead
ADAPT_FETCH = "STRATA_ADAPT_FETCH"
FETCH_MODES = ("1", "2")
FETCH_MIN, FETCH_MARGIN = "STRATA_ADAPT_FETCH_MIN", "STRATA_ADAPT_FETCH_MARGIN"
FETCH_MIN_DEFAULT, FETCH_MIN_STEP, FETCH_MIN_LOW = 1.0, 0.5, 0.5
FETCH_MARGIN_DEFAULT, FETCH_MARGIN_STEP, FETCH_MARGIN_LOW = 0.5, 0.25, 0.0
# answers measured: at 128 tokens the rounds of one start spread by 4-10%, at 512 by under 1% (first GPU run)
MAX_NEW = 512
WARM_UP_MAX_NEW = 128              # warm-ups only need decode windows and warm caches
MIN_TOKENS = 8                     # a request with no more completion tokens than this gives no sample
# the measured conversations: one user turn per round
CONVERSATIONS = (
    ("Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
     "Now make it merge any number of sorted lists with a heap, and update the tests.",
     "Add type hints and explain the time complexity of both versions."),
    ("Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
     "How does a heat pump that heats a house differ, and why can it deliver more heat than the electricity it uses?",
     "Write a short comparison of the two as a table, one row per main component."),
    ("List twelve European capitals with one sentence about each.",
     "Now group those capitals by the river or coast they lie on, where one applies.",
     "Pick three of them and plan a five-day train trip between them, with travel times."),
)
WARM_UP_PROMPTS = (
    "Describe how a hash table handles collisions.",
    "Summarise the causes of the French Revolution in one paragraph.",
    "Write a shell one-liner that counts the lines of every .py file in a tree, and explain it.",
)
# the prefill knobs; two-pass keeps the output bits (qsa_two_pass.hpp's bound), the others not
TWO_PASS = "STRATA_SELECT_TWO_PASS"
CPU_SHARE, CPU_SHARE_MAX, NV_CHUNK = "STRATA_PREFILL_CPU_SHARE", "STRATA_PREFILL_CPU_SHARE_MAX", "STRATA_NV_CHUNK"
IDENTICAL = (TWO_PASS,)
SHARE_MAX_STEP, SHARE_MAX_LOW = 1024, 1024     # the engine takes no limit below 1024 (prefill.cpp cpu_share_max)
NV_CHUNKS = {"16": 16384, "0": 8192}           # STRATA_NV_CHUNK -> the chunk ceiling (nv_chunk.hpp); unset: 32768
# the prefill workload: the text, renza's own sources (relative to the repository), and its sizes in tokens
SOURCE_DIRS = ("engine/strata/src", "server")
CHARS_PER_TOKEN = 3.3              # the model's tokenizer on these sources: 3.28 over the whole workload
PREFILL_WARM_UP_TOKENS = 8000
COLD_TOKENS = (8000, 32000, 128000)
GROW_FROM, GROW_TO = 32000, 120000
TURN_TOKENS = (2000, 3000, 4000)   # new tokens per turn, in turn: on both sides of the CPU share's 3072 limit
PREFILL_MAX_NEW = 16
QUESTION = "Above are source files of a project, concatenated. In one short sentence: what does this code do?"
FOLLOW_UP = "Above are more files of the same project. In one short sentence: what do these add?"
DEFAULT = "default"
CHOSEN = "chosen"
READY_TIMEOUT = 900
REQUEST_TIMEOUT = 600
POLL_SECONDS = 1.0
LOG_TAIL = 5
# engine.cpp's defaults for the flags that print no resolved value at start-up
ENGINE_DEFAULTS = {"--spec-min-p": "0.0", "--adapt-every": "4", "--adapt-swaps": "96", "--adapt-decay": "0.7"}
# engine.cpp's log: PcieAuto's update, then the start-up share (probe, failed probe, canonical pack) and pool size
PCIE_SETTLED = re.compile(r"PCIe share: .*-> pcie_frac ([\d.]+)")
PCIE_START = re.compile(r"pcie_frac (?:default )?([\d.]+)")
POOL_WORKERS = re.compile(r"(\d+) expert-pool workers")
# the engine's line per request (generate.cpp), the default CPU share's limit (prefill.cpp) and the chunk ceiling
PROMPT_TIMING = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
SHARE_ON = re.compile(r"the CPU share is ON by default for prompt chunks up to (\d+) tokens")
CHUNK_CEILING = re.compile(r"--prefill auto may take chunks up to (\d+)")
TUNED = ("--pcie-frac", "--spec-min-p", "--pool-workers", *ADAPT_FLAGS)
DECODE_VARIABLES = (ADAPT_FETCH, FETCH_MIN, FETCH_MARGIN)
PREFILL_VARIABLES = (TWO_PASS, CPU_SHARE, CPU_SHARE_MAX, NV_CHUNK)
KV_DISK_FLAGS = ("--kv-disk-dir", "--kv-disk-space-mb")
# Test runs restart the engine many times, and a Qwen start that asks for transparent huge pages for its pinned arena on
# fragmented memory can take minutes: every Qwen start of this tool and of the tools built on it skips the request (the
# presets do not). A setting of the run wins.
QWEN_TEST_ENV = {"STRATA_NO_ARENA_THP": "1"}
HOT_EXP, ENGRAM_CACHE = "DS4_DSPARK_HOT_EXP", "DS4_ENGRAM_CACHE_MB"
CPU_THREADS, PREFILL_CHUNK = "--cpu-threads", "--prefill-chunk"
DS_DECODE_STEPS = (HOT_EXP, CPU_THREADS, ENGRAM_CACHE)
DS_VARIABLES = ("DS4_STREAM", "DS4_COPY_PIN", "DS4_DSPARK_VRAM", HOT_EXP, ENGRAM_CACHE)
STREAM_FORCE = "DS4_STREAM_FORCE"   # the engine's test switch for the PCIe split: never inherited by a calibration
DS_HOT_DEFAULT = 16
DS_HOT_STEP, DS_HOT_LOW, DS_HOT_HIGH = 8, 0, 128
DS_THREADS = ("6", "8")
DS_CACHE_MB = "512"
DS_CHUNK_CLIMB = (8192, 4096, 256, 32768)
DS_WARM_UPS = 3
DS_PROMPT_TIMING = re.compile(r"ds4-server: chat ctx=\d+\.\.\d+:(\d+).* prompt done (\d+)\.(\d{3})s$")
DS_CPU_LANE = re.compile(r"ds4: CPU lane: (?:[^,]+, )?(\d+) threads")
DS_CHUNK_LEND = re.compile(r"ds4: CUDA\d+ lends the prompt path .*chunks of (?:up to )?\d+ tokens")
DS_CHUNK_FALLBACK = re.compile(r"ds4: the prompt path's buffers .*do not fit.*: chunks of \d+")
DS_START_SECONDS = 190.0
DS_DECODE_TPS = 20.0
NC_PARTS = ("A", "B", "B-confirm", "C")
NC_THREADS, NC_CHUNK = "--cpu-experts", "NCX_PP_CHUNK"
NC_CANDIDATES = {"kv": ("--kv", "q8"), "exp_i8": ("NCX_EXP_I8", "1"),
                 "iq_fp32": ("NCX_IQ_FP32", "0"), "grouped_i8": ("NCX_GROUPED_I8", "1")}
NC_START_SECONDS, NC_DECODE_TPS = 30.0, 60.0
NC_SEED = 5505
NC_PROGRESS = re.compile(r"ds4-server: chat ctx=\d+\.\.(\d+):\d+.* prefill chunk (\d+)/(\d+)")
NC_STATS = re.compile(r"\[ncx\] request: \d+ tokens, (\d+) windows \((\d+) plain\), "
                      r"MTP kept (\d+) of (\d+), lookup kept (\d+) of (\d+)")
NC_SAMPLER = ("nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-lms", "500")
# --dry-run's assumptions: any count from 6 up has three smaller candidates; 0.55 is a native pack's start-up share
DRY_RUN_WORKERS = 8
DRY_RUN_LOG = ["strata generate: PCIe probe: (dry run) -> pcie_frac 0.55 (default 0.55)",
               f"strata generate: {DRY_RUN_WORKERS} expert-pool workers + the host thread",
               "strata generate: NVIDIA: --prefill auto may take chunks up to 32768",
               "prefill: the CPU share is ON by default for prompt chunks up to 3072 tokens"]
DRY_RUN_GAIN = 1.1
DRY_RUN_SLOWER = {CPU_SHARE: "0"}
# the estimate: a start until /v1/models answers (0.2.13 here: 111-113 s from one start's end to the next's readiness,
# GPU session of 2026-11-10), a 128-token warm-up and a 512-token answer (fourth calibration run: 30 starts, ~70 s
# each), the prompt speeds of 8-128K cold prompts (3000-3900 tok/s) and of 1.5-1.8K turns at 20K (700-1300 tok/s)
START_SECONDS = 110.0
WARM_UP_SECONDS, ANSWER_SECONDS, SHORT_ANSWER_SECONDS = 1.7, 5.2, 0.5
COLD_TOKENS_PER_SECOND, TURN_TOKENS_PER_SECOND = 3300.0, 1000.0
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def flag_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def gguf_architecture(path):
    """Find general.architecture in the GGUF v3 metadata without reading the tensor table or weights."""
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    string, array = 8, 9
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size

        def unpack(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        def read_string():
            length, = unpack("<Q")
            if length > size - f.tell():
                raise ValueError("truncated GGUF metadata string")
            return f.read(length)

        def skip(length):
            end = f.tell() + length
            if end > size:
                raise ValueError("truncated GGUF metadata")
            f.seek(end)

        def skip_value(kind, count=1, depth=0):
            if depth > 8:
                raise ValueError("GGUF metadata array nesting is too deep")
            if kind in scalar_sizes:
                skip(count * scalar_sizes[kind])
            elif kind == string:
                for _ in range(count):
                    skip(*unpack("<Q"))
            elif kind == array:
                for _ in range(count):
                    skip_value(*unpack("<IQ"), depth + 1)
            else:
                raise ValueError(f"unknown GGUF metadata type {kind}")

        magic, version, _, entries = unpack("<4sIQQ")
        if magic != b"GGUF" or version != 3:
            raise ValueError("expected a GGUF v3 header")
        for _ in range(entries):
            key = read_string()
            kind, = unpack("<I")
            if key == b"general.architecture":
                if kind != string:
                    raise ValueError("general.architecture is not a string")
                return read_string().decode("utf-8")
            skip_value(kind)
    raise ValueError("no general.architecture in the GGUF metadata")


def with_flags(args: list[str], settings: dict[str, str]) -> list[str]:
    """`args` with each `flag value` of `settings`: the value replaced where the flag is, else appended."""
    out = list(args)
    for flag, value in settings.items():
        if flag in out[:-1]:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out


def without_flags(args: list[str], flags) -> list[str]:
    """`args` without each of `flags` and its value."""
    out, i = [], 0
    while i < len(args):
        if args[i] in flags:
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


def flags_of(settings: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in settings.items() if k.startswith("-")}


def variables_of(settings: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in settings.items() if not k.startswith("-")}


def shown(settings: dict[str, str]) -> str:
    """`settings` as a shell takes them: the variables as NAME=value, then the flags."""
    return shlex.join([f"{k}={v}" for k, v in variables_of(settings).items()]
                      + list(sum(flags_of(settings).items(), ())))


def changes(settings: dict[str, str], base: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in settings.items() if base.get(k) != v}


def speed(trial: dict) -> float:
    return trial["speed"]


def fastest(trials: dict[str, dict], identical: bool = False) -> str:
    """The label of the fastest candidate if it is faster than the default (`identical`: not slower), else the
    default."""
    others = [label for label in trials if label != DEFAULT]
    if not others:
        return DEFAULT
    top = max(others, key=lambda label: speed(trials[label]))
    if speed(trials[top]) > speed(trials[DEFAULT]) or identical and speed(trials[top]) >= speed(trials[DEFAULT]) > 0:
        return top
    return DEFAULT


def beats(trial: dict, than: dict) -> bool:
    return speed(trial) > speed(than) * (1.0 + MIN_GAIN)


class Climb:
    """Whether a climb goes on after a step: faster than the best so far, or the first step in a row that is not
    faster but within FLAT_BAND of the best."""

    def __init__(self, best: float):
        self.best = best
        self.flat = False

    def goes_on(self, rate: float) -> bool:
        if rate > self.best:
            self.best, self.flat = rate, False
            return True
        if not self.flat and rate >= self.best * (1.0 - FLAT_BAND):
            self.flat = True
            return True
        return False


def climb_step(runner, phase, base: dict, name: str, center: float, step: float, low: float, high: float, label,
               coupled=None, measure_center: bool = False) -> dict:
    """`base`, a measurement at `center`, against setting `name` at `center - step` and at `center + step`, then one
    `step` at a time in the faster direction while it improves (`Climb`), within `low`..`high`; the winner is the
    fastest (`fastest`). `label` formats a value as the setting takes it; `coupled`, if given, maps a value to other
    settings set with it; with `measure_center`, `center` itself is measured first, as a candidate."""
    began = time.monotonic()
    trials = {DEFAULT: base}

    def measure(value: float) -> dict:
        settings = base["settings"] | {name: label(value)} | (coupled(value) if coupled else {})
        trials[label(value)] = runner.measure(name.lstrip("-"), label(value), phase, settings)
        return trials[label(value)]

    def inside(value: float) -> bool:
        return low <= round(value, 3) <= high

    best = speed(base)
    if measure_center:
        best = max(best, speed(measure(center)))
    sides = {d: measure(center + d) for d in (step, -step) if inside(center + d)}
    if sides:
        direction = max(sides, key=lambda d: (speed(sides[d]), d))
        climb = Climb(best)
        value, last = center + direction, sides[direction]
        while climb.goes_on(speed(last)) and inside(value + direction):
            value += direction
            last = measure(value)
    winner = fastest(trials)
    return {"name": name, "trials": trials, "winner": winner, "seconds": time.monotonic() - began}


def discrete_step(runner, phase, base: dict, name: str, values: dict[str, str], identical: bool = False) -> dict:
    """`base` against setting `name` at each of `values` (value -> its label), a start each."""
    began = time.monotonic()
    trials = {DEFAULT: base}
    for value, label in values.items():
        trials[label] = runner.measure(name, label, phase, base["settings"] | {name: value})
    return {"name": name, "trials": trials, "winner": fastest(trials, identical), "seconds": time.monotonic() - began}


def settled_share(log: list[str]) -> tuple[float | None, str | None]:
    """PcieAuto's last share in a start's log and its line, else the start-up share's."""
    for pattern, lines in ((PCIE_SETTLED, reversed(log)), (PCIE_START, log)):
        for line in lines:
            if m := pattern.search(line):
                return float(m[1]), line.strip()
    return None, None


def median(samples: list[float]) -> float:
    return statistics.median(samples) if samples else 0.0


def source_text(root: Path) -> tuple[str, int]:
    """The files of SOURCE_DIRS in sorted path order, each after a line with its path, and their count."""
    paths = sorted(p for d in SOURCE_DIRS for p in (root / d).rglob("*") if p.is_file())
    parts = [f"=== {p.relative_to(root)} ===\n{p.read_text(encoding='utf-8', errors='replace')}" for p in paths]
    return "\n".join(parts), len(paths)


def prefill_workload(root: Path) -> dict:
    """The prefill phase's prompts: each its own slice of the sources (about the size asked, ended at a line's end)
    and a question after it, so no prompt shares a prefix with another one; sizes in estimated tokens."""
    text, files = source_text(root)
    cursor = 0

    def prompt(tokens: int, question: str) -> str:
        nonlocal cursor
        end = text.find("\n", cursor + round(tokens * CHARS_PER_TOKEN))
        if end < 0:
            sys.exit(f"the sources ({len(text)} characters) are too short for the prefill workload")
        part, cursor = text[cursor:end], end + 1
        return f"{part}\n\n{question}"

    warm_up = prompt(PREFILL_WARM_UP_TOKENS, QUESTION)
    cold = [prompt(tokens, QUESTION) for tokens in COLD_TOKENS]
    growing = [prompt(GROW_FROM, QUESTION)]
    total = GROW_FROM
    while True:
        tokens = TURN_TOKENS[(len(growing) - 1) % len(TURN_TOKENS)]
        if total + tokens > GROW_TO:
            break
        growing.append(prompt(tokens, FOLLOW_UP))
        total += tokens
    return {"warm_up": warm_up, "cold": cold, "growing": growing, "files": files, "chars": len(text),
            "used": cursor}


def estimated_tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


class Phase:
    server_flags = ()
    test_env = QWEN_TEST_ENV

    def command(self, settings: dict[str, str]) -> list[str]:
        flags = flags_of(settings)
        server_flags = {k: flags.pop(k) for k in self.server_flags if k in flags}
        return with_flags(self.server_args, server_flags) + ["--"] + with_flags(self.engine, flags)


class Decode(Phase):
    """The decode phase's workload and its report."""
    name = "decode"
    base_label = DEFAULT
    start_seconds = START_SECONDS
    warm_up_seconds, answer_seconds = WARM_UP_SECONDS, ANSWER_SECONDS

    def __init__(self, server_args: list[str], engine: list[str]):
        self.server_args, self.engine, self.base_settings = server_args, engine, {}

    def warm_ups(self, settings: dict[str, str], first: bool) -> int:
        warm_ups = FIRST_WARM_UPS if first else LATER_WARM_UPS
        if "--pcie-frac" not in with_flags(self.engine, flags_of(settings)):
            warm_ups = max(warm_ups, SETTLE_WARM_UPS)
        return warm_ups

    def run(self, server, model: str, log: list[str], settings: dict[str, str], first: bool) -> dict:
        for _ in range(self.warm_ups(settings, first)):
            for prompt in WARM_UP_PROMPTS:
                server.chat(model, [{"role": "user", "content": prompt}], WARM_UP_MAX_NEW)
        measured_from = len(log)
        return {"rates": server.conversations(model, ROUNDS, MAX_NEW), "measured_from": measured_from}

    def finish(self, fields: dict, log: list[str]) -> dict | None:
        """The measurement from the workload's `fields` and the start's whole log; None if it gave no sample."""
        if not fields["rates"]:
            return None
        moved = [line.strip() for line in log[fields["measured_from"]:] if PCIE_SETTLED.search(line)]
        return {"rates": fields["rates"], "speed": median(fields["rates"]), "moved": moved}

    def failed(self) -> dict:
        return {"rates": [], "speed": 0.0, "moved": []}

    def dry(self, value: float) -> dict:
        return {"rates": [value] * ROUNDS, "speed": value, "moved": []}

    def estimate(self, settings: dict[str, str], first: bool) -> float:
        warm_ups = self.warm_ups(settings, first) * len(WARM_UP_PROMPTS)
        return self.start_seconds + warm_ups * self.warm_up_seconds + ROUNDS * len(CONVERSATIONS) * self.answer_seconds

    def summary(self, trial: dict) -> str:
        return f"{' '.join(f'{r:.1f}' for r in trial['rates'])} tok/s"

    def row(self, trial: dict) -> str:
        rounds = " ".join(f"{s:.1f}" for s in trial["rates"]) or "no sample"
        return f"{rounds:<24} median {speed(trial):6.1f}"

    def value(self, trial: dict) -> str:
        return f"{speed(trial):.1f} tok/s"


class DeepSeekDecode(Decode):
    base_label = "base"
    server_flags = (PREFILL_CHUNK,)
    test_env = {}
    start_seconds = DS_START_SECONDS
    warm_up_seconds, answer_seconds = WARM_UP_MAX_NEW / DS_DECODE_TPS, MAX_NEW / DS_DECODE_TPS

    def warm_ups(self, settings, first):
        return DS_WARM_UPS


class Prefill(Phase):
    """The prefill phase's workload and its report; a start's speed is 1000 / its total prompt ms."""
    name = "prefill"
    base_label = "base"
    start_seconds = START_SECONDS
    cold_tps, turn_tps, answer_seconds = COLD_TOKENS_PER_SECOND, TURN_TOKENS_PER_SECOND, SHORT_ANSWER_SECONDS

    def __init__(self, server_args: list[str], engine: list[str], base_settings: dict[str, str], workload: dict):
        self.server_args, self.engine, self.base_settings = server_args, engine, base_settings
        self.workload = workload
        self.cold = len(workload["cold"]) + 1          # the growing conversation's first turn is cold too
        self.requests = len(workload["cold"]) + len(workload["growing"])

    def run(self, server, model: str, log: list[str], settings: dict[str, str], first: bool) -> dict:
        server.chat(model, [{"role": "user", "content": self.workload["warm_up"]}], PREFILL_MAX_NEW)
        for prompt in self.workload["cold"]:
            server.chat(model, [{"role": "user", "content": prompt}], PREFILL_MAX_NEW)
        self.grow(server, model)
        return {}

    def grow(self, server, model):
        history = []
        for prompt in self.workload["growing"]:
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": server.chat(model, history, PREFILL_MAX_NEW)[1]})

    def prompt_samples(self, log):
        # the engine logs a request's prompt line when the next request starts or the server stops, so the
        # warm-up's line is the log's first and the last request's comes with the stop
        return [(int(m[3]), int(m[4])) for line in log if (m := PROMPT_TIMING.search(line))]

    def finish(self, fields: dict, log: list[str]) -> dict | None:
        return self.prompt_trial(self.prompt_samples(log))

    def prompt_trial(self, samples, preceding=0):
        if len(samples) != preceding + 1 + self.requests:
            before = f" after {preceding} decode requests" if preceding else ""
            print(f"      {len(samples)} prompt lines in the log for the warm-up and {self.requests} requests{before}",
                  flush=True)
            return None
        read = samples[preceding + 1:]
        cold, turns = read[:self.cold], read[self.cold:]
        ms = sum(t for _, t in read)
        return {"ms": ms, "speed": 1000.0 / ms, "cold": totals(cold), "turns": totals(turns), "moved": []}

    def failed(self) -> dict:
        return {"ms": None, "speed": 0.0, "cold": (0, 0), "turns": (0, 0), "moved": []}

    def tokens(self) -> tuple[int, int]:
        """The workload's estimated cold and later-turn tokens."""
        prompts = self.workload["cold"] + self.workload["growing"]
        cold = sum(estimated_tokens(p) for p in prompts[:self.cold])
        return cold, sum(estimated_tokens(p) for p in prompts[self.cold:])

    def dry(self, value: float) -> dict:
        return {"ms": 1000.0 / value, "speed": value, "cold": (0, 0), "turns": (0, 0), "moved": []}

    def estimate(self, settings: dict[str, str], first: bool) -> float:
        cold, turns = self.tokens()
        cold += estimated_tokens(self.workload["warm_up"])
        return self.start_seconds + cold / self.cold_tps + turns / self.turn_tps + (self.requests + 1) * self.answer_seconds

    def summary(self, trial: dict) -> str:
        return f"{trial['ms']:.0f} prompt ms (cold {rate(trial['cold'])}, later turns {rate(trial['turns'])})"

    def row(self, trial: dict) -> str:
        if trial["ms"] is None:
            return f"{'no sample':<24}"
        return f"{trial['ms']:8.0f} ms  cold {rate(trial['cold'])}, later turns {rate(trial['turns'])}"

    def value(self, trial: dict) -> str:
        return f"{trial['ms']:.0f} prompt ms" if trial["ms"] is not None else "no sample"


class DeepSeekPrefill(Prefill):
    server_flags = (PREFILL_CHUNK,)
    test_env = {}
    start_seconds = DS_START_SECONDS
    cold_tps, turn_tps, answer_seconds = 1500.0, 500.0, PREFILL_MAX_NEW / DS_DECODE_TPS

    def prompt_samples(self, log):
        return [(int(m[1]), int(m[2]) * 1000 + int(m[3])) for line in log if (m := DS_PROMPT_TIMING.search(line))]


class DeepSeekCombined(DeepSeekPrefill):
    name = "combined"

    def __init__(self, server_args, engine, base_settings, workload):
        super().__init__(server_args, engine, base_settings, workload)
        self.decode = DeepSeekDecode(server_args, engine)

    def run(self, server, model, log, settings, first):
        fields = self.decode.run(server, model, log, settings, first)
        super().run(server, model, log, settings, first)
        return fields

    def finish(self, fields, log):
        decode = self.decode.finish(fields, log)
        # The reader thread may not have drained the last decode line when prefill starts.
        preceding = DS_WARM_UPS * len(WARM_UP_PROMPTS) + ROUNDS * len(CONVERSATIONS)
        prefill = self.prompt_trial(self.prompt_samples(log), preceding)
        return {"decode": decode, "prefill": prefill} if decode is not None and prefill is not None else None

    def failed(self):
        return {"decode": self.decode.failed(), "prefill": super().failed()}

    def dry(self, value):
        return {"decode": self.decode.dry(value), "prefill": super().dry(value)}

    def estimate(self, settings, first):
        return self.decode.estimate(settings, first) + super().estimate(settings, first) - self.start_seconds

    def summary(self, trial):
        return f"decode {self.decode.summary(trial['decode'])}, {super().summary(trial['prefill'])}"


class NanoDecode(Decode):
    start_seconds = NC_START_SECONDS
    test_env = {}
    warm_up_seconds, answer_seconds = WARM_UP_MAX_NEW / NC_DECODE_TPS, MAX_NEW / NC_DECODE_TPS

    def warm_ups(self, settings, first):
        return SETTLE_WARM_UPS


class NanoWorkload(Prefill):
    start_seconds = NC_START_SECONDS
    test_env = {}
    cold_tps, turn_tps, answer_seconds = 1900.0, 1000.0, PREFILL_MAX_NEW / NC_DECODE_TPS

    def __init__(self, server, engine, workload, writing=True, reading=True):
        super().__init__(server, engine, {}, workload)
        self.decode = NanoDecode(server, engine) if writing else None
        self.reading = reading
        self.metrics = ("writing", "reading", "depth") if reading and writing else (
            ("writing", "depth") if writing else ("reading",))
        self.name = "+".join(self.metrics) + ("" if reading else " (128K setup)")

    def run(self, server, model, log, settings, first):
        if not self.decode:
            return super().run(server, model, log, settings, first)
        fields = self.decode.run(server, model, log, settings, first)
        if self.reading:
            for prompt in [self.workload["warm_up"], *self.workload["cold"][:-1]]:
                server.chat(model, [{"role": "user", "content": prompt}], PREFILL_MAX_NEW)
        history = [{"role": "user", "content": self.workload["cold"][-1]}]
        history.append({"role": "assistant", "content": server.chat(model, history, PREFILL_MAX_NEW)[1]})
        fields["depth"] = []
        for prompt in CONVERSATIONS[0]:
            history.append({"role": "user", "content": prompt})
            sample, answer = server.chat(model, history, MAX_NEW)
            history.append({"role": "assistant", "content": answer})
            fields["depth"].append(sample)
        if self.reading:
            self.grow(server, model)
        return fields

    def finish(self, fields, log):
        # ctx alone can miss a checkpoint restored by begin(). The adapter's first progress callback
        # precedes feed; the displayed denominator minus the current count is the work left.
        prompts = []
        progress = None
        for line in log:
            if progress is None:
                progress = NC_PROGRESS.search(line)
            if done := DS_PROMPT_TIMING.search(line):
                if progress is None:
                    print(f"      missing first prefill position for {line.strip()}")
                    return None
                total, current, limit = map(int, progress.groups())
                prompts.append((total - (limit - current), total, int(done[2]) * 1000 + int(done[3])))
                progress = None
        preceding = SETTLE_WARM_UPS * len(WARM_UP_PROMPTS) + ROUNDS * len(CONVERSATIONS) if self.decode else 0
        expected = preceding + (1 + self.requests if self.reading else 1) + (ROUNDS if self.decode else 0)
        if len(prompts) != expected:
            print(f"      {len(prompts)} prompt lines for {expected} requests")
            return None
        trial = {}
        if self.decode:
            trial["writing"] = self.decode.finish(fields, log)
            first = preceding + (1 + len(COLD_TOKENS) if self.reading else 1)
            rates = []
            for i, sample in enumerate(fields["depth"], first):
                reused, total, _ = prompts[i]
                # The checkpoint just before a trailing [THINK][/THINK] is valid too.
                if reused < prompts[i - 1][1] - 2:
                    sample = None
                print(f"      depth turn {i - first + 1}: {reused}/{total} reused, "
                      + (f"{sample:.1f} tok/s" if sample is not None else "no sample"))
                if sample is not None:
                    rates.append(sample)
            trial["depth"] = {"rates": rates, "speed": median(rates)}
            del prompts[first:first + ROUNDS]
        if self.reading:
            samples = [(total - reused, ms) for reused, total, ms in prompts]
            trial["reading"] = self.prompt_trial(samples, preceding)
            for size, sample in zip(COLD_TOKENS, samples[preceding + 1:]):
                print(f"      cold ~{size}: {rate(sample)}")
        return trial

    def summary(self, trial):
        parts = []
        if self.decode:
            parts.append(f"writing {self.decode.row(trial['writing'])} tok/s")
        if self.reading:
            parts.append(f"reading {self.row(trial['reading'])}")
        if self.decode:
            parts.append("depth " + (self.decode.value(trial["depth"]) if trial["depth"]["rates"] else "no sample"))
        return "; ".join(parts)

    def failed(self):
        return {}

    def dry(self, value):
        return {key: {"speed": value} for key in self.metrics}

    def estimate(self, settings, first):
        seconds = super().estimate(settings, first) if self.reading else (
            self.start_seconds + estimated_tokens(self.workload["cold"][-1]) / self.cold_tps + self.answer_seconds)
        if self.decode:
            seconds += self.decode.estimate(settings, first) - self.start_seconds + ROUNDS * self.decode.answer_seconds
        return seconds


def totals(read: list[tuple[int, int]]) -> tuple[int, int]:
    return sum(x for x, _ in read), sum(t for _, t in read)


def rate(pair: tuple[int, int]) -> str:
    tokens, ms = pair
    return f"{tokens} tokens / {ms} ms = {tokens / ms * 1000:.0f} tok/s" if ms else "none"


class Server:
    """Starts renza per measurement and measures it over HTTP."""

    def __init__(self, url: str, api_key: str | None, env: dict[str, str], log_dir=None):
        self.url = url
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.env = env
        self.log_dir = log_dir
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
        self.starts = 0
        self.ready_starts = 0

    def measure(self, step: str, label: str, phase, settings: dict[str, str]) -> dict:
        """A fresh start with `settings` through `phase`'s workload (`phase.failed()` if it did not start or failed
        during the workload), with its start number, its log and `settings`."""
        began = time.monotonic()
        self.starts += 1
        log: list[str] = []
        proc = subprocess.Popen(phase.command(settings), env=self.env | phase.test_env | variables_of(settings),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

        def read():
            for line in proc.stdout:
                log.append(line)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        fields, problem = None, "the server did not start"
        try:
            model = self.wait_ready(proc)
            if model is not None:
                try:
                    fields = phase.run(self, model, log, settings, self.ready_starts == 0)
                except (OSError, ValueError) as e:
                    problem = f"the server failed during the workload ({e})"
                self.ready_starts += 1
        finally:
            proc.terminate()
            proc.wait()
            reader.join()
            if self.log_dir is not None:
                name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{step}-{label}")[:200]
                path = self.log_dir / f"{self.starts:03d}-{name}.log"
                path.write_text("".join(log), encoding="utf-8")
        trial = phase.finish(fields, log) if fields is not None else None
        if trial is not None:
            print(f"  [{self.starts}] {step} {label}: {phase.summary(trial)} "
                  f"({time.monotonic() - began:.0f} s with the start)", flush=True)
        else:
            tail = "\n      ".join(line.rstrip() for line in log[-LOG_TAIL:])
            print(f"  [{self.starts}] {step} {label}: {problem if fields is None else 'no sample'}, candidate "
                  f"dropped\n      {tail}", flush=True)
            trial = phase.failed()
        return trial | {"starts": [self.starts], "log": log, "settings": settings}

    def wait_ready(self, proc: subprocess.Popen) -> str | None:
        """The served model's id once /v1/models lists it; None if the server exits or times out first."""
        deadline = time.monotonic() + READY_TIMEOUT
        request = urllib.request.Request(self.url + "/v1/models", headers=self.headers)
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with OPENER.open(request, timeout=POLL_SECONDS * 5) as response:
                    models = json.load(response).get("data")
                if models:
                    return models[0]["id"]
            except (OSError, ValueError):
                pass
            time.sleep(POLL_SECONDS)
        return None

    def conversations(self, model: str, rounds: int, max_new: int) -> list[float]:
        """One rate per round: the median over the conversations of that round's turn."""
        histories: list[list[dict]] = [[] for _ in CONVERSATIONS]
        rates = []
        for turn in range(rounds):
            round_rates = []
            for history, turns in zip(histories, CONVERSATIONS):
                history.append({"role": "user", "content": turns[turn]})
                rate_, answer = self.chat(model, history, max_new)
                history.append({"role": "assistant", "content": answer})
                if rate_ is not None:
                    round_rates.append(rate_)
            rates.append(median(round_rates))
        return rates

    daily_seed = None

    def chat(self, model: str, messages: list[dict], max_new: int) -> tuple[float | None, str]:
        """Decode tok/s of one streamed request (None if too short) and the answer's text."""
        body = {"model": model, "messages": messages, "stream": True,
                "temperature": 0, "max_tokens": max_new, "chat_template_kwargs": {"enable_thinking": False},
                "stream_options": {"include_usage": True}}
        if self.daily_seed is not None:
            del body["temperature"], body["chat_template_kwargs"]
            body["seed"] = self.daily_seed
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         self.headers | {"Content-Type": "application/json"})
        first = last = None
        tokens = 0
        answer = []
        with OPENER.open(request, timeout=REQUEST_TIMEOUT) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line.removeprefix("data: "))
                if chunk.get("usage"):
                    tokens = chunk["usage"]["completion_tokens"]
                deltas = [c.get("delta", {}) for c in chunk.get("choices", [])]
                answer += [d["content"] for d in deltas if d.get("content")]
                if any(d.get("content") or d.get("reasoning_content") for d in deltas):
                    last = time.monotonic()
                    first = first if first is not None else last
        if tokens <= MIN_TOKENS or first is None or last <= first:
            return None, "".join(answer)
        return (tokens - 1) / (last - first), "".join(answer)


class NanoServer(Server):
    def measure(self, step, label, phase, settings):
        path = self.log_dir / f"{self.starts + 1:03d}.free-mib" if self.log_dir else None
        with (path.open("w+") if path else tempfile.TemporaryFile(mode="w+")) as samples:
            sampler = subprocess.Popen(NC_SAMPLER, stdout=samples)
            try:
                trial = super().measure(step, label, phase, settings)
                if sampler.poll() is not None:
                    sys.exit("nvidia-smi exited during sampling")
            finally:
                sampler.terminate()
                sampler.wait(timeout=10)
            samples.seek(0)
            free = min(map(int, samples), default=None)
        if free is None:
            sys.exit("nvidia-smi gave no free VRAM samples")
        log = trial["log"]
        for tag in ("[ncx] host link", "[ncx] CPU experts:", "[ncx] elastic KV", "[ncx] ARCH",
                    "[ncx] grouped prefill experts", "[pp-pool] prefill chunk"):
            line = next((line.strip() for line in log if tag in line), None)
            print("      " + (line or f"{tag} not logged"))
        stats = [tuple(map(int, m.groups())) for line in log if (m := NC_STATS.search(line))]
        if stats:
            windows, plain, mtp, proposed, lookup, guesses = map(sum, zip(*stats))
            draft = f"{windows} windows ({plain} plain), MTP {mtp}/{proposed}, lookup {lookup}/{guesses}"
        else:
            draft = "no draft counters logged"
        trial["observations"] = f"lowest free {free} MiB; {draft} ({len(stats)} counter lines)"
        print("      " + trial["observations"], flush=True)
        return trial


class DryRun:
    """Prints commands instead of starting them. Candidates improve except DRY_RUN_SLOWER; leave-one-out starts
    are slower so every pick stays (the most starts). Adds up the estimated wall time."""

    def __init__(self, deepseek_env=None):
        self.deepseek_env = deepseek_env
        self.starts = 0
        self.seconds: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def measure(self, step: str, label: str, phase, settings: dict[str, str]) -> dict:
        self.starts += 1
        self.seconds[phase.name] = self.seconds.get(phase.name, 0.0) + phase.estimate(settings, self.starts == 1)
        self.counts[phase.name] = self.counts.get(phase.name, 0) + 1
        env = (self.deepseek_env or {}) | phase.test_env | variables_of(settings)
        variables = [f"{k}={v}" for k, v in env.items()]
        print(f"{self.starts:3d} {phase.name} {step} {label}: {shlex.join(variables + phase.command(settings))}")
        value = DRY_RUN_GAIN ** self.starts
        slower = False
        if self.deepseek_env is None:
            slower = any(settings.get(k) == v for k, v in DRY_RUN_SLOWER.items())
        elif step == HOT_EXP:
            center = int(phase.base_settings[HOT_EXP])
            downward = center - DS_HOT_LOW > DS_HOT_HIGH - center
            slower = int(label) > center if downward else int(label) < center
        elif phase.name == "prefill" and step == PREFILL_CHUNK.lstrip("-"):
            slower = int(label) < DS_CHUNK_CLIMB[0]
        if step == "leave-one-out" or slower:
            value = 1.0 / value
        return phase.dry(value) | {"starts": [self.starts], "log": DRY_RUN_LOG if self.deepseek_env is None else [],
                                   "settings": settings}


def defaults(log: list[str]) -> dict[str, tuple[str | None, str]]:
    """Each decode setting's default and its source: the engine's own, or the log of a start with no tuned setting."""
    out = {flag: (value, "engine default") for flag, value in ENGINE_DEFAULTS.items()}
    for flag, pattern, source in (("--pool-workers", POOL_WORKERS, "start-up log"),
                                  ("--pcie-frac", PCIE_START, "start-up log, then PcieAuto (automatic)")):
        found = [m[1] for line in log if (m := pattern.search(line))]
        out[flag] = (found[0], source) if found else (None, "unknown: not in the start-up log")
    out[ADAPT_FETCH] = ("unset", "engine default: off")
    out[FETCH_MIN] = (f"{FETCH_MIN_DEFAULT:g}", "engine default")
    out[FETCH_MARGIN] = (f"{FETCH_MARGIN_DEFAULT:g}", "engine default")
    return out


def prefill_defaults(log: list[str]) -> dict[str, tuple[str | None, str]]:
    """Each prefill setting's default and its source, from the base start's log where it says."""
    share = [m[1] for line in log if (m := SHARE_ON.search(line))]
    chunk = [m[1] for line in log if (m := CHUNK_CEILING.search(line))]
    return {TWO_PASS: ("unset", "engine default: off"),
            CPU_SHARE: ("unset", "base log: on by default" if share else "base log: not armed (no line)"),
            CPU_SHARE_MAX: (share[0] if share else None, "base log" if share else "unknown: the share is off"),
            NV_CHUNK: ("unset", f"base log: chunks up to {chunk[0]}" if chunk else "base log: no NVIDIA line (8192)")}


def combine(runner, phase, base: dict, picks: list[dict]) -> dict | None:
    """`picks` (measurements faster than `base`, or not slower for an output-identical setting), highest gain
    first, added one at a time to `base`; an addition stays if the set is faster with it than without (an identical
    setting: not slower). None without picks."""
    began = time.monotonic()
    picks = sorted(picks, key=speed, reverse=True)
    if not picks:
        return None

    def label(trial: dict) -> str:
        return "+ " + shown(changes(trial["settings"], phase.base_settings))

    current = picks[0]
    trials = {DEFAULT: base, label(current): current}
    winner = label(current)
    for pick in picks[1:]:
        added = changes(pick["settings"], phase.base_settings)
        trial = runner.measure("combine", label(pick), phase, current["settings"] | added)
        trials[label(pick)] = trial
        identical = all(name in IDENTICAL for name in added)
        if speed(trial) > speed(current) or identical and speed(trial) >= speed(current) > 0:
            current, winner = trial, label(pick)
    return {"name": "combination, highest isolated gain first", "trials": trials, "winner": winner,
            "seconds": time.monotonic() - began}


def calibrate_decode(runner, phase: Decode) -> tuple[list[dict], dict, dict[str, str]]:
    """The steps' measurements, the defaults and the chosen settings (name -> value)."""
    steps = []
    began = time.monotonic()
    base = runner.measure("pool-workers", DEFAULT, phase, {})
    base_seconds = time.monotonic() - began
    found = defaults(base["log"])
    workers = found["--pool-workers"][0]
    if workers:
        step = climb_step(runner, phase, base, "--pool-workers", int(workers), 1, MIN_WORKERS, math.inf,
                          lambda value: str(round(value)))
    else:
        print("  --pool-workers skipped: the engine count is unknown")
        step = {"trials": {DEFAULT: base}, "winner": DEFAULT, "seconds": 0.0}
    step["name"] = f"--pool-workers, the share on automatic (engine count {workers})"
    step["seconds"] += base_seconds
    steps.append(step)

    share, line = settled_share(base["log"])
    if share is None:
        print("  --pcie-frac skipped: no share in the first start's log")
    else:
        step = climb_step(runner, phase, base, "--pcie-frac", share, PCIE_STEP, 0.0, 1.0,
                          lambda value: f"{value:.2f}")
        step["name"] = f"--pcie-frac in {PCIE_STEP} steps from {share:.2f}, fixed (default: automatic)"
        step["note"] = f"share in the first start: {line}"
        steps.append(step)

    step = climb_step(runner, phase, base, "--spec-min-p", SPEC_START, SPEC_STEP, SPEC_STEP, SPEC_MAX,
                      lambda v: f"{v:.1f}", measure_center=True)
    step["name"] = f"--spec-min-p from {SPEC_START} (default: {ENGINE_DEFAULTS['--spec-min-p']})"
    steps.append(step)
    picks = [step["trials"][step["winner"]] for step in steps if step["winner"] != DEFAULT]

    # the tier per decode window: how often it adapts, how many experts it swaps per window, how much of the usage
    # it keeps per window (the swaps and the decay apply per adaptation)
    every = float(ENGINE_DEFAULTS["--adapt-every"])
    rate = float(ENGINE_DEFAULTS["--adapt-swaps"]) / every
    memory = float(ENGINE_DEFAULTS["--adapt-decay"]) ** (1 / every)

    def tier(every: float, rate: float, memory: float) -> dict[str, str]:
        return {"--adapt-every": str(round(every)), "--adapt-swaps": str(round(rate * every)),
                "--adapt-decay": f"{memory ** every:.3f}"}

    step = climb_step(runner, phase, base, "--adapt-every", every, 1, 1, math.inf, lambda v: str(round(v)),
                      lambda v: tier(v, rate, memory))
    step["name"] = f"tier: --adapt-every from {round(every)}, {rate:g} swaps and {memory:.3f} memory per window"
    steps.append(step)
    current = step["trials"][step["winner"]]
    every = float(current["settings"].get("--adapt-every", every))
    step = climb_step(runner, phase, current, "--adapt-swaps", rate, TIER_RATE_STEP, TIER_RATE_STEP, math.inf,
                      lambda v: str(round(v * every)), lambda v: tier(every, v, memory))
    step["name"] = f"tier: swaps per window in {TIER_RATE_STEP} steps at --adapt-every {round(every)}"
    steps.append(step)
    current = step["trials"][step["winner"]]
    rate = float(current["settings"].get("--adapt-swaps", rate * every)) / every
    step = climb_step(runner, phase, current, "--adapt-decay", memory, TIER_MEMORY_STEP, TIER_MEMORY_MIN,
                      TIER_MEMORY_MAX, lambda v: f"{v ** every:.3f}", lambda v: tier(every, rate, v))
    step["name"] = f"tier: memory per window in {TIER_MEMORY_STEP} steps at --adapt-every {round(every)}"
    steps.append(step)
    current = step["trials"][step["winner"]]

    step = discrete_step(runner, phase, current, ADAPT_FETCH, {mode: mode for mode in FETCH_MODES})
    step["name"] = f"{ADAPT_FETCH} unset / {' / '.join(FETCH_MODES)} at the tier's result"
    steps.append(step)
    if step["winner"] != DEFAULT:
        current = step["trials"][step["winner"]]
        step = climb_step(runner, phase, current, FETCH_MIN, FETCH_MIN_DEFAULT, FETCH_MIN_STEP, FETCH_MIN_LOW,
                          math.inf, lambda v: f"{v:g}")
        step["name"] = f"{FETCH_MIN} in {FETCH_MIN_STEP} steps from {FETCH_MIN_DEFAULT:g} at that mode"
        steps.append(step)
        current = step["trials"][step["winner"]]
        step = climb_step(runner, phase, current, FETCH_MARGIN, FETCH_MARGIN_DEFAULT, FETCH_MARGIN_STEP,
                          FETCH_MARGIN_LOW, math.inf, lambda v: f"{v:g}")
        step["name"] = f"{FETCH_MARGIN} in {FETCH_MARGIN_STEP} steps from {FETCH_MARGIN_DEFAULT:g} at that MIN"
        steps.append(step)
        current = step["trials"][step["winner"]]
    if current is not base:
        picks.append(current)

    return steps, found, finish_phase(runner, phase, steps, base, picks)


def calibrate_prefill(runner, phase: Prefill) -> tuple[list[dict], dict, dict[str, str]]:
    """The steps' measurements, the defaults and the chosen settings, the phase's base included."""
    steps = []
    began = time.monotonic()
    base = runner.measure("base", phase.base_label, phase, phase.base_settings)
    base_seconds = time.monotonic() - began
    found = prefill_defaults(base["log"])
    step = discrete_step(runner, phase, base, TWO_PASS, {"1": "1"}, identical=True)
    step["seconds"] += base_seconds
    step["name"] = f"{TWO_PASS} unset / 1 (same output: kept when not slower)"
    steps.append(step)
    step = discrete_step(runner, phase, base, CPU_SHARE, {"0": "0"})
    step["name"] = f"{CPU_SHARE} unset (on) / 0"
    steps.append(step)
    limit = found[CPU_SHARE_MAX][0]
    if step["winner"] != DEFAULT:
        print(f"  {CPU_SHARE_MAX} skipped: the share is faster off")
    elif limit is None:
        print(f"  {CPU_SHARE_MAX} skipped: the base's log does not show the share on")
    else:
        step = climb_step(runner, phase, base, CPU_SHARE_MAX, int(limit), SHARE_MAX_STEP, SHARE_MAX_LOW, math.inf,
                          lambda v: str(round(v)))
        step["name"] = f"{CPU_SHARE_MAX} in {SHARE_MAX_STEP} steps from {limit}, the share on"
        steps.append(step)
    step = discrete_step(runner, phase, base, NV_CHUNK, {k: f"{k} ({v})" for k, v in NV_CHUNKS.items()})
    step["name"] = f"{NV_CHUNK} unset (32768) / " + " / ".join(f"{k} ({v})" for k, v in NV_CHUNKS.items())
    steps.append(step)
    picks = [step["trials"][step["winner"]] for step in steps if step["winner"] != DEFAULT]

    return steps, found, finish_phase(runner, phase, steps, base, picks)


def calibrate_deepseek(runner, phase, names, single):
    began = time.monotonic()
    base = runner.measure("base", phase.base_label, phase, phase.base_settings)
    if speed(base) <= 0:
        sys.exit(f"cannot calibrate DeepSeek {phase.name}: the base start gave no sample")
    base_seconds = time.monotonic() - began
    steps, found = [], {}
    current = base
    for name in names:
        settings = current["settings"]
        start = settings.get(name, "unset")
        if name == HOT_EXP:
            center = int(start)
            found[name] = (start, "environment" if name in os.environ else "calibration base")
            step = climb_step(runner, phase, current, name, center, DS_HOT_STEP, DS_HOT_LOW, DS_HOT_HIGH, str)
            step["name"] = f"{name} from {center} by {DS_HOT_STEP} ({DS_HOT_LOW}..{DS_HOT_HIGH})"
        elif name == PREFILL_CHUNK:
            center, stride, low, high = DS_CHUNK_CLIMB
            found[name] = (start, "calibration base; server flag")
            step = climb_step(runner, phase, current, name, *DS_CHUNK_CLIMB, str)
            step["name"] = f"{name} from {center} by {stride} ({low}..{high})"
            chunk_line = next((line.strip() for line in reversed(base["log"])
                               if DS_CHUNK_FALLBACK.search(line) or DS_CHUNK_LEND.search(line)), None)
            if chunk_line:
                step["note"] = f"base: {chunk_line}"
        else:
            began = time.monotonic()
            if name == CPU_THREADS:
                threads = next((m[1] for line in reversed(current["log"]) if (m := DS_CPU_LANE.search(line))), None)
                found[name] = (start, f"command; {threads} threads in the log" if threads else "command")
                fewer, more = DS_THREADS
                other = more if start == fewer else fewer
                trial = runner.measure(name.lstrip("-"), other, phase, settings | {name: other})
                take = beats(trial, current) if start == fewer else speed(trial) >= speed(current) * (1 - MIN_GAIN)
            else:
                found[name] = (start, "environment")
                if name in settings:
                    other = "unset"
                    trial = runner.measure(name, other, phase, {k: v for k, v in settings.items() if k != name})
                    take = not beats(current, trial)
                else:
                    other = DS_CACHE_MB
                    trial = runner.measure(name, other, phase, settings | {name: other})
                    take = beats(trial, current)
            step = {"name": f"{name} {start} / {other}", "trials": {DEFAULT: current, other: trial},
                    "winner": other if take else DEFAULT, "seconds": time.monotonic() - began}
        step.update(base_label=start, verdict="kept")
        steps.append(step)
        current = step["trials"][step["winner"]]
    steps[0]["seconds"] += base_seconds
    if phase.name == "prefill" and not single:
        picks = [current] if current is not base else []
        return steps, found, finish_phase(runner, phase, steps, base, picks)
    return steps, found, current["settings"]


def finish_phase(runner, phase, steps, base, picks):
    combination = combine(runner, phase, base, picks)
    if combination is None:
        print(f"  combination and confirmation skipped: no step found a value faster than the {phase.base_label}")
        return phase.base_settings
    steps.append(combination)
    confirmation = confirm(runner, phase, combination)
    steps.extend(confirmation)
    final = confirmation[-1]
    return final["trials"][final["winner"]]["settings"]


def walk_chunks(runner, phase, endpoints):
    low, high = sorted(endpoints)
    return {chunk: runner.measure("prefill-chunk", str(chunk), phase, phase.base_settings | {PREFILL_CHUNK: str(chunk)})
            for chunk in range(low, high + 1, DS_CHUNK_CLIMB[1])}


def walk_around(runner, phase, center, floor):
    """Chunks from `center` outwards, by chunk, not below `floor`: a side goes on while its last step was more than
    FLAT_BAND better than the best so far on decode speed or on prompt time."""
    stride, high = DS_CHUNK_CLIMB[1], DS_CHUNK_CLIMB[3]
    trials = {}

    def rates(chunk):
        trials[chunk] = runner.measure(PREFILL_CHUNK.lstrip("-"), str(chunk), phase,
                                       phase.base_settings | {PREFILL_CHUNK: str(chunk)})
        return [speed(trials[chunk]["decode"]), speed(trials[chunk]["prefill"])]

    start = rates(center)
    for direction in (-stride, stride):
        best, chunk, better = start, center + direction, True
        while better and floor <= chunk <= high:
            now = rates(chunk)
            better = any(n > b * (1.0 + FLAT_BAND) for n, b in zip(now, best))
            best = [max(n, b) for n, b in zip(now, best)]
            chunk += direction
    return dict(sorted(trials.items()))


def report_combined(phase, trials):
    paired = {chunk: trial for chunk, trial in trials.items()
              if speed(trial["decode"]) > 0 and trial["prefill"]["ms"] is not None}
    best_decode = max((speed(trial["decode"]) for trial in paired.values()), default=0.0)
    best_ms = min((trial["prefill"]["ms"] for trial in paired.values()), default=0.0)
    marked = []
    print(f"\ncombined phase (* within {FLAT_BAND:.0%} of both bests)")
    print("   chunk  decode tok/s (rounds and median)     total prompt ms (cold and later turns)")
    for chunk, trial in trials.items():
        mark = " "
        if (chunk in paired and speed(trial["decode"]) >= best_decode * (1.0 - FLAT_BAND)
                and trial["prefill"]["ms"] <= best_ms * (1.0 + FLAT_BAND)):
            mark = "*"
            marked.append(chunk)
        print(f" {mark}{chunk:6d}  {phase.decode.row(trial['decode'])}    {phase.row(trial['prefill'])}")
    return marked, len(paired) == len(trials)


def confirm(runner, phase, combination: dict) -> list[dict]:
    """Compare the fixed combination with each pick omitted, reusing its measurement. Drop failures together,
    with no further rounds; then measure the base and the confirmed set afresh, back to back."""
    full = combination["trials"][combination["winner"]]
    confirmed = dict(full["settings"])
    chosen = changes(confirmed, phase.base_settings)
    groups = (ADAPT_FLAGS, DECODE_VARIABLES, (CPU_SHARE, CPU_SHARE_MAX))
    picks = [{k: v for k, v in chosen.items() if k in group} for group in groups]
    grouped = {name for group in groups for name in group}
    picks += [{k: v} for k, v in chosen.items() if k not in grouped]
    steps = []

    def passes(trial: dict, without: dict, pick: dict[str, str]) -> bool:
        if speed(without) <= 0:   # the comparison start failed: no evidence for the pick
            return False
        if all(name in IDENTICAL for name in pick):
            return speed(trial) >= speed(without)
        return beats(trial, without)

    for pick in filter(None, picks):
        began = time.monotonic()
        settings = phase.base_settings | {k: v for k, v in full["settings"].items() if k not in pick}
        if settings == phase.base_settings:   # a single pick: the final comparison below asks the same question
            continue
        without = runner.measure("leave-one-out", "without " + shown(pick), phase, settings)
        kept = passes(full, without, pick)
        if not kept:
            confirmed = phase.base_settings | {k: v for k, v in confirmed.items() if k not in pick}
        rule = "not slower" if all(name in IDENTICAL for name in pick) else f"> {MIN_GAIN:.0%} faster"
        steps.append({"name": f"leave-one-out: {shown(pick)} ({rule})", "base_label": "without pick",
                      "trials": {DEFAULT: without, CHOSEN: full}, "winner": CHOSEN if kept else DEFAULT,
                      "verdict": "pick kept" if kept else "pick dropped", "seconds": time.monotonic() - began})

    began = time.monotonic()
    if confirmed == phase.base_settings:   # every pick dropped: the base is the result, nothing left to compare
        steps.append({"name": f"confirmation: every pick dropped, the result is {phase.base_label}",
                      "trials": {DEFAULT: combination["trials"][DEFAULT]}, "winner": DEFAULT, "verdict": "kept",
                      "seconds": 0.0})
        return steps
    trials = {DEFAULT: runner.measure("confirm", phase.base_label, phase, phase.base_settings),
              CHOSEN: runner.measure("confirm", CHOSEN, phase, confirmed)}
    chosen = changes(confirmed, phase.base_settings)
    kept = passes(trials[CHOSEN], trials[DEFAULT], chosen)
    steps.append({"name": f"confirmation of {shown(chosen) or phase.base_label} against {phase.base_label}",
                  "trials": trials, "winner": CHOSEN if kept else DEFAULT, "verdict": "kept",
                  "seconds": time.monotonic() - began})
    return steps


def report(phase, steps: list[dict], found: dict):
    print(f"\n{phase.name} phase")
    first = min(n for trial in steps[0]["trials"].values() for n in trial["starts"])
    for step in steps:
        trials = step["trials"]
        base_label = step.get("base_label", phase.base_label)
        print(f"\n{step['name']} ({step['seconds']:.0f} s)")
        if "note" in step:
            print(f"  {step['note']}")
        for label, trial in trials.items():
            where = ", ".join(str(n) for n in trial["starts"])
            reused = " reused" if trial["starts"][0] < first else ""
            shown_label = base_label if label == DEFAULT else label
            print(f"  {shown_label:>10}: {phase.row(trial)}  (start {where}{reused})")
            for line in trial["moved"]:
                print(f"{'':14}PcieAuto moved the share during the measured rounds: {line}")
        base = speed(trials[DEFAULT])
        winner = trials[step["winner"]]
        gain = (f", {speed(winner) / base - 1.0:+.1%} speed over the {base_label}"
                if base > 0 and step["winner"] != DEFAULT else "")
        shown_winner = base_label if step["winner"] == DEFAULT else step["winner"]
        print(f"  {step.get('verdict', 'best')}: {shown_winner} ({phase.value(winner)}{gain})")
        first = max(n for trial in trials.values() for n in trial["starts"]) + 1
    print("\ndefaults:")
    for name, (value, source) in found.items():
        print(f"  {name} {value if value is not None else '?'} ({source})")


def result_line(settings: dict[str, str], server_flags=()) -> str:
    flags = flags_of(settings)
    before = [(k, flags.pop(k)) for k in server_flags if k in flags]
    return shlex.join([f"{k}={v}" for k, v in variables_of(settings).items()] + list(sum(before, ()))
                      + ["--"] + list(sum(flags.items(), ())))


def print_workload(workload: dict):
    cold = ", ".join(f"~{estimated_tokens(p)}" for p in workload["cold"])
    growing = [estimated_tokens(p) for p in workload["growing"]]
    print(f"prefill workload ({CHARS_PER_TOKEN} characters per token estimated): warm-up "
          f"~{estimated_tokens(workload['warm_up'])} tokens; cold {cold}; growing ~{growing[0]} -> ~{sum(growing)} in "
          f"{len(growing) - 1} turns of ~{min(growing[1:])}-{max(growing[1:])}; text: {workload['files']} files of "
          f"{', '.join(SOURCE_DIRS)}, {workload['used']} of {workload['chars']} characters used")


def calibrate_nemochonk(ap, options, server, engine, host, port):
    part, step = options.phase, options.step
    names = options.candidates
    if part not in NC_PARTS or any(x is not None for x in (options.chunks, options.center, options.floor)):
        ap.error("NemoChonk requires --phase A, B, B-confirm or C and no chunk walk options")
    if names and (part not in ("B", "B-confirm") or step or len(set(names)) != len(names)):
        ap.error("give --candidates once for B or B-confirm, without --step or duplicate names")
    if part == "B-confirm" and not names:
        ap.error("B-confirm requires --candidates NAME ...")
    steps = {"A": ("noise", "cpu-experts", "chunk"), "B": (*NC_CANDIDATES, "chunk"), "C": ("nodraft",)}.get(part, ())
    if step and step not in steps:
        ap.error(f"invalid --step for {part}; allowed: {', '.join(steps) or 'none'}")
    if options.noise and part not in ("B", "B-confirm"):
        ap.error("--noise takes part A's calibrate.log for B or B-confirm")
    noise = None
    if options.noise:
        noise = next((line for line in options.noise.read_text().splitlines() if line.startswith("A noise:")), None)
        if noise is None:
            ap.error(f"no A noise line in {options.noise}")
    if "NCX_CPU_EXPERTS" in os.environ or flag_value(engine, "--spec") == "0":
        ap.error("NemoChonk needs drafting on and NCX_CPU_EXPERTS unset (it overrides --cpu-experts)")
    env = dict(os.environ)
    settings = {"RENZA_NCX_STATS": "1"}
    for key in ("NCX_EXP_I8", "NCX_IQ_FP32", "NCX_GROUPED_I8", NC_CHUNK):
        if key in env:
            settings[key] = env.pop(key)
    for key in (NC_THREADS, "--kv"):
        if (value := flag_value(engine, key)) is not None:
            settings[key] = value
    if settings.get(NC_CHUNK) not in (None, "0") or settings.get(NC_THREADS) not in (None, "6"):
        ap.error("expected NCX_PP_CHUNK unset or 0 and --cpu-experts absent or 6")
    if part == "B" and step == "chunk":
        settings["NCX_GROUPED_I8"] = "1"
    elif part != "C":
        for key, value in (("--kv", "bf16"), ("NCX_EXP_I8", "0"), ("NCX_IQ_FP32", "1"), ("NCX_GROUPED_I8", "0")):
            if settings.get(key) != value:
                ap.error(f"expected the floating-point preset ({key} {value})")
    engine = without_flags(engine, (NC_THREADS,))
    server = without_flags(server, KV_DISK_FLAGS)
    sampling = f"default sampling and thinking, seed {NC_SEED}" if part == "C" else "temperature 0, thinking off"
    print(f"NemoChonk {part}: disk KV flags removed; {sampling}")
    workload = prefill_workload(Path(__file__).resolve().parent.parent)
    print_workload(workload)
    full = NanoWorkload(server, engine, workload)
    if options.dry_run:
        assumption = "assume 6 threads within 3%; " if part == "A" and not step else ""
        print(f"dry run: {assumption}estimates include startup, warm-ups and 128K setup")
        runner = DryRun()
    else:
        with socket.socket() as probe:
            if probe.connect_ex((host, int(port))) == 0:
                sys.exit(f"port {port} is in use: stop the server on it first")
        runner = NanoServer(f"http://{host}:{port}", flag_value(server, "--api-key"), env, options.log_dir)
        if part == "C":
            runner.daily_seed = NC_SEED
    began = time.monotonic()

    def measure(label, config, phase=full):
        detail = f"{label}, ~{phase.estimate(config, False):.0f} s"
        if NC_CHUNK not in config:
            detail += f", {NC_CHUNK} unset"
        if options.dry_run:
            return runner.measure(part, detail, phase, config)
        print(f"  [{runner.starts + 1}] {phase.name} {detail}: {shown(variables_of(config))} "
              f"{shlex.join(phase.command(config))}", flush=True)
        trial = runner.measure(part, label, phase, config)
        if not any(k in trial for k in phase.metrics) and label == "base":
            sys.exit("cannot compare: base start failed")
        if part in ("C", "B-confirm") and not all(trial.get(k) and speed(trial[k]) for k in phase.metrics):
            sys.exit("incomplete measurement; see the start log")
        return trial

    metrics = full.metrics

    def comparison(base, trial, keys):
        values = []
        for key in keys:
            show = full.value if key == "reading" else full.decode.value
            pair = [t.get(key) for t in (base, trial)]
            valid = [sample and speed(sample) > 0 for sample in pair]
            numbers = " -> ".join(show(sample) if ok else "no sample" for sample, ok in zip(pair, valid))
            gain = f" ({speed(trial[key]) / speed(base[key]) - 1:+.1%})" if all(valid) else ""
            values.append(f"{key} {numbers}{gain}")
        return "; ".join(values)

    if part == "C":
        measure(*(("nodraft", settings | {"--spec": "0"}) if step else ("daily", settings)))
    elif part == "A" or step == "chunk":
        base = measure("base", settings)
        if not all(base.get(k) and speed(base[k]) for k in metrics):
            sys.exit("cannot compare: base missing a measurement")
        if step in (None, "noise"):
            repeat = measure("repeat", settings)
            if not options.dry_run:
                print("A noise: " + comparison(base, repeat, metrics))
        if step in (None, "cpu-experts"):
            other = settings.copy()
            if NC_THREADS in other:
                del other[NC_THREADS]
            else:
                other[NC_THREADS] = "6"
            eight = None if NC_THREADS in settings else measure("cpu-experts-8", settings | {NC_THREADS: "8"})
            trial = measure("cpu-experts", other)
            if NC_THREADS in settings:
                take = not options.dry_run and all(trial.get(k) and beats(trial[k], base[k]) for k in metrics)
            else:
                take = all(trial.get(k) and speed(trial[k]) >= speed(base[k]) * (1 - MIN_GAIN) for k in metrics)
            if not options.dry_run:
                if eight is not None:
                    print("cpu-experts 8 against automatic (the policy): " + comparison(base, eight, metrics))
                    print("cpu-experts 6 against 8 (the threads): " + comparison(eight, trial, metrics))
                print("cpu-experts: " + comparison(base, trial, metrics))
            if take:
                base, settings = trial, other
        if step in (None, "chunk"):
            other = settings.copy()
            if NC_CHUNK in other:
                del other[NC_CHUNK]
            else:
                other[NC_CHUNK] = "0"
            trial = measure("chunk", other)
            if not options.dry_run:
                print("chunk: " + comparison(base, trial, ("reading", "depth")))
                if part == "A" and all(trial.get(k) and beats(trial[k], base[k]) for k in ("reading", "depth")):
                    settings = other
        if part == "A" and not options.dry_run and step != "noise":
            print(f"speed rule (review against noise): cpu-experts {settings.get(NC_THREADS, 'auto')}, "
                  f"{NC_CHUNK} {settings.get(NC_CHUNK, 'unset')}")
    elif part == "B-confirm":
        measure("+".join(names), settings | dict(NC_CANDIDATES[n] for n in names))
    else:
        selected = [step] if step else names or NC_CANDIDATES
        base = measure("base", settings)
        rows = []
        for name, (key, value) in NC_CANDIDATES.items():
            if name not in selected:
                continue
            judged = {"kv": "reading, depth", "grouped_i8": "reading"}.get(name, "writing, depth")
            trial = measure(name, settings | {key: value})
            if not options.dry_run:
                rows.append(f"{name:12} | {judged:14} | {comparison(base, trial, metrics)} | {trial['observations']}")
        if not options.dry_run:
            print("\ncandidate    | judged on      | base -> candidate (speed change; inverse ms for reading) | observations")
            print(f"{'base':12} | {base['observations']}")
            print(*rows, sep="\n")
    if noise:
        print(noise)
    elapsed = (f"about {sum(runner.seconds.values()) / 60:.1f}" if options.dry_run else
               f"{(time.monotonic() - began) / 60:.1f}")
    print(f"{runner.starts} {'start' if runner.starts == 1 else 'starts'}, {elapsed} min total")


def main():
    ap = argparse.ArgumentParser(usage="uv run tools/calibrate.py [--phase decode|prefill|both|combined] "
                                       "[--step NAME | --chunks A B] [--center CHUNK] [--floor CHUNK] "
                                       "[--log-dir DIR] [--dry-run] -- RENZA-COMMAND ...",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("decode", "prefill", "both", "combined", *NC_PARTS), default="both",
                    help="what to tune (default: both for Qwen/DeepSeek; required for NemoChonk)")
    ap.add_argument("--step", metavar="NAME", help="run just this DeepSeek or NemoChonk step")
    ap.add_argument("--candidates", nargs="+", choices=NC_CANDIDATES, help="part B (default all) or B-confirm")
    ap.add_argument("--noise", type=Path, help="show the noise from part A's calibrate.log")
    ap.add_argument("--chunks", nargs=2, type=int, metavar=("A", "B"), help="endpoints for --phase combined")
    ap.add_argument("--center", type=int, metavar="CHUNK", help="where --phase combined's walk around starts")
    ap.add_argument("--floor", type=int, metavar="CHUNK", help="the smallest chunk of that walk")
    ap.add_argument("--log-dir", type=Path, metavar="DIR", help="save one server log per start")
    ap.add_argument("--dry-run", action="store_true", help="print the commands a run would start; start nothing")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    options = ap.parse_args(argv[:cut])
    command = argv[cut + 1:]
    if "--" not in command:
        ap.error("the renza command has no engine part (its own `-- ENGINE FLAGS`)")
    server, engine = command[:command.index("--")], command[command.index("--") + 1:]
    port = flag_value(server, "--port")
    if port is None:
        ap.error("the renza command has no --port")
    models = [v for f, v in zip(server[1:], server[2:]) if f in {"-m", "--model"}]
    model = models[-1] if models else "ds4flash.gguf"
    try:
        architecture = gguf_architecture(model)
    except (OSError, ValueError, struct.error) as e:
        ap.error(f"cannot read the architecture of {model}: {e}")
    host = flag_value(server, "--host") or "127.0.0.1"
    host = "127.0.0.1" if host == "0.0.0.0" else host
    if architecture == "mistral5":
        return calibrate_nemochonk(ap, options, server, engine, host, port)
    if options.phase in NC_PARTS or options.candidates or options.noise:
        ap.error("--phase A/B/B-confirm/C, --candidates and --noise are NemoChonk only")
    deepseek = architecture == "deepseek41"
    decode_type, prefill_type = (DeepSeekDecode, DeepSeekPrefill) if deepseek else (Decode, Prefill)
    decode = options.phase in ("decode", "both")
    combined = options.phase == "combined"
    walk = combined or (deepseek and options.phase == "both")
    prefill = options.phase in ("prefill", "both") and not walk
    single = options.step is not None
    if not deepseek and (combined or single):
        ap.error("--phase combined and --step are DeepSeek only")
    if single and options.phase not in ("decode", "prefill"):
        ap.error("--step requires --phase decode or --phase prefill")
    if options.chunks is not None and not combined:
        ap.error("--chunks A B requires --phase combined")
    chunk, stride, low, high = DS_CHUNK_CLIMB
    if options.chunks is not None:
        a, b = options.chunks
        if not (low <= a <= high and low <= b <= high) or (b - a) % stride:
            ap.error(f"--chunks endpoints must be in {low}..{high} and differ by a multiple of {stride}")
    around = combined and options.chunks is None
    if not around and (options.center is not None or options.floor is not None):
        ap.error("--center and --floor are for --phase combined without --chunks")
    center = chunk if options.center is None else options.center
    floor = stride if options.floor is None else options.floor
    if not low <= floor <= center <= high:
        ap.error(f"--floor and --center must be in {low}..{high}, the floor not above the center")

    settings: dict[str, str] = {}
    removed = []
    base_source = "measured from the engine's defaults"
    if deepseek:
        names = DS_DECODE_STEPS if decode else (PREFILL_CHUNK,)
        if single:
            steps = {name.lstrip("-"): name for name in names}
            if options.step not in steps:
                ap.error(f"--step for this phase must be one of: {', '.join(steps)}")
            names = (steps[options.step],)
        if decode:
            if HOT_EXP in names:
                settings[HOT_EXP] = os.environ.get(HOT_EXP, str(DS_HOT_DEFAULT))
            if CPU_THREADS in names:
                settings[CPU_THREADS] = flag_value(engine, CPU_THREADS)
            if ENGRAM_CACHE in names and ENGRAM_CACHE in os.environ:
                settings[ENGRAM_CACHE] = os.environ[ENGRAM_CACHE]
        tuned_variables = (STREAM_FORCE,)
        all_variables = DS_VARIABLES
        tuned_flags = (PREFILL_CHUNK, "--pcie-frac")
        base_source = "not used for calibration"
        if prefill or combined:
            if (v := flag_value(server, PREFILL_CHUNK)) is not None:
                removed.append((PREFILL_CHUNK, v))
            server = without_flags(server, (PREFILL_CHUNK,))
        elif PREFILL_CHUNK not in server and (v := flag_value(engine, PREFILL_CHUNK)) is not None:
            server = with_flags(server, {PREFILL_CHUNK: v})
        if "--verbose" not in engine:
            engine += ["--verbose"]
    else:
        tuned_flags = TUNED if decode else ()
        tuned_variables = (DECODE_VARIABLES if decode else ()) + (PREFILL_VARIABLES if prefill else ())
        all_variables = DECODE_VARIABLES + PREFILL_VARIABLES
    removed += [(f, v) for f in tuned_flags if (v := flag_value(engine, f)) is not None]
    if removed:
        print(f"removed from the command ({base_source}): " + shlex.join(sum(removed, ())))
    engine = without_flags(engine, tuned_flags)
    env = {k: v for k, v in os.environ.items() if k not in tuned_variables}
    unset = [f"{k}={v}" for k, v in os.environ.items() if k in tuned_variables]
    if unset:
        print(f"removed from the environment ({base_source}): " + shlex.join(unset))
    if deepseek:
        # Pass the measured variables through settings so the cache can also be measured unset.
        for name in variables_of(settings):
            env.pop(name, None)
    inherited = {k: v for k, v in env.items() if k in all_variables}
    if inherited:
        print("kept from the environment (not tuned in this run): " + shown(inherited))
    if not deepseek:
        print("every start (a test run): " + shown(QWEN_TEST_ENV))
    if prefill or walk:
        removed = [(f, v) for f in KV_DISK_FLAGS if (v := flag_value(server, f)) is not None]
        if removed:
            name = "combined" if walk else "prefill"
            print(f"removed from the command in the {name} phase (no KV from an earlier start): "
                  + shlex.join(sum(removed, ())))
        prefill_server = without_flags(server, KV_DISK_FLAGS)
        workload = prefill_workload(Path(__file__).resolve().parent.parent)
        print_workload(workload)

    if options.dry_run:
        if deepseek:
            print("dry run, assumed: climbs run to their farther bounds, the other thread count and cache setting "
                  "win, and the combined walk covers the full range.")
        else:
            print(f"dry run, assumed: every candidate is faster than the best so far (the most starts) except "
                  f"{shown(DRY_RUN_SLOWER)}; leave-one-out starts are slower (all picks kept), an engine count of "
                  f"{DRY_RUN_WORKERS} pool workers, the share settled at "
                  f"0.55 (a native pack's start-up default)")
        runner = DryRun(inherited if deepseek else None)
    else:
        with socket.socket() as probe:
            if probe.connect_ex((host, int(port))) == 0:
                sys.exit(f"port {port} is in use: stop the server on it first")
        runner = Server(f"http://{host}:{port}", flag_value(server, "--api-key"), env, options.log_dir)
    began = time.monotonic()
    results = []
    if decode:
        phase = decode_type(server, engine)
        if deepseek:
            phase.base_settings = settings
            steps, found, settings = calibrate_deepseek(runner, phase, names, single)
        else:
            steps, found, settings = calibrate_decode(runner, phase)
        results.append((phase, steps, found))
    if prefill:
        if deepseek:
            settings = settings | {PREFILL_CHUNK: str(chunk)}
        phase = prefill_type(prefill_server, engine, settings, workload)
        if deepseek:
            steps, found, settings = calibrate_deepseek(runner, phase, names, single)
        else:
            steps, found, settings = calibrate_prefill(runner, phase)
        results.append((phase, steps, found))
    if walk:
        walk_phase = DeepSeekCombined(prefill_server, engine, settings, workload)
        if options.chunks is None:
            walk_trials = walk_around(runner, walk_phase, center, floor)
        else:
            walk_trials = walk_chunks(runner, walk_phase, options.chunks)
    if options.dry_run:
        for name, count in runner.counts.items():
            print(f"{name}: {count} starts, about {runner.seconds[name] / 60:.0f} min")
        print(f"{runner.starts} starts under these assumptions, about {sum(runner.seconds.values()) / 60:.0f} min "
              f"(a start {decode_type.start_seconds:.0f} s; decode: {decode_type.warm_up_seconds} s per warm-up, "
              f"{decode_type.answer_seconds} s per answer; prefill: {prefill_type.cold_tps:.0f} tok/s cold, "
              f"{prefill_type.turn_tps:.0f} tok/s in later turns, {prefill_type.answer_seconds} s per answer)")
        return
    for phase, steps, found in results:
        report(phase, steps, found)
    if walk:
        marked, complete = report_combined(walk_phase, walk_trials)
        if decode:
            if len(marked) == 1 and complete:   # a chunk with no sample could have been the one to take
                settings[PREFILL_CHUNK] = str(marked[0])
            else:
                print(f"Choose {PREFILL_CHUNK} from the combined table ({len(marked)} marked).")
    print(f"\n{runner.starts} starts, {(time.monotonic() - began) / 60:.1f} min in total")
    if not combined:
        print(result_line(settings, decode_type.server_flags))


if __name__ == "__main__":
    main()
