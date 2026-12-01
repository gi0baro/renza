# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy==2.5.3"]
# ///
"""DeepSeek-V4.1's DSpark drafter (the speculative decoder the GGUFs leave out) for a GGUF
install: its three blocks from DeepSeek's own checkpoint (the shards that hold only them, model-00044..46-of-00048),
in the formats the GGUF path runs, as one file that pack_gguf.py adds to the pack.

    uv run tools/deepseek41/drafter_pack.py --dir DIR [--out DIR]     -> dspark.bin + dspark.json

Every value is kept exactly: the FP8 (E4M3) matrices with their E8M0 scale a 32 x 32 block become BF16 (an E4M3 value
times a power of two has at most four significant bits); the routed experts (FP4 E2M1 codes two to a byte, the first in
the low nibble, an E8M0 scale a 32) become ggml's MXFP4 blocks (the scale byte, then value j's code in byte j's low
nibble and value j + 16's in its high one); BF16 and F32 tensors are copied.  dspark.json lists every tensor (name,
dtype, offset, bytes, shape) under the checkpoint's names, as tensors.txt does.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

import numpy as np

SHARDS = ("model-00044-of-00048.safetensors", "model-00045-of-00048.safetensors", "model-00046-of-00048.safetensors")
ALIGN = 256


def e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float32)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        v = np.nan if (e == 15 and m == 7) else (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        t[c] = -v if s else v
    return t


E4M3 = e4m3_table()


def shard(path: pathlib.Path):
    raw = np.memmap(path, np.uint8, mode="r")
    n = struct.unpack("<Q", bytes(raw[:8]))[0]
    head = json.loads(bytes(raw[8:8 + n]))
    head.pop("__metadata__", None)
    return raw, head, 8 + n


def data(raw, base: int, e: dict) -> np.ndarray:
    a, b = e["data_offsets"]
    return raw[base + a:base + b]


def bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, rounded to nearest even (exact here)."""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp8_to_bf16(w: np.ndarray, s: np.ndarray, rows: int, cols: int) -> np.ndarray:
    w = w.reshape(rows, cols)
    scale = np.exp2(s.reshape((rows + 31) // 32, (cols + 31) // 32).astype(np.float32) - 127.0)
    v = E4M3[w] * np.repeat(np.repeat(scale, 32, 0), 32, 1)[:rows, :cols]
    return bf16(v)


def fp4_to_mxfp4(w: np.ndarray, s: np.ndarray, rows: int, k: int) -> np.ndarray:
    nb = k // 32
    p = w.reshape(rows, nb, 16)
    codes = np.empty((rows, nb, 32), np.uint8)
    codes[..., 0::2] = p & 15
    codes[..., 1::2] = p >> 4
    out = np.empty((rows, nb, 17), np.uint8)
    out[..., 0] = s.reshape(rows, nb)
    out[..., 1:] = codes[..., :16] | (codes[..., 16:] << 4)
    return out


def dspark_config(d: pathlib.Path) -> dict:
    """The drafter's geometry (config.json's dspark_* keys: block size, noise token, Markov rank, experts) from the
    checkpoint's config.json beside the shards - into dspark.json's "config", which pack_gguf.py takes for a GGUF that
    leaves them out (#500)."""
    c = json.loads((d / "config.json").read_text())
    t = c.get("text_config", c)
    cfg = {k: v for k, v in t.items() if k.startswith("dspark_")}
    if not cfg:
        raise SystemExit("%s: no dspark_* keys" % (d / "config.json"))
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="the folder with the drafter's three shards and config.json")
    ap.add_argument("--out", help="the folder to write to (default: --dir)")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    o = pathlib.Path(a.out) if a.out else d
    cfg = dspark_config(d)
    entries, off = [], 0
    exp = re.compile(r"(mtp\.\d+\.ffn\.experts\.)(\d+)\.(w[123])\.weight$")

    def order(head):
        """The block's tensors, then each role's experts (w1, w3, w2) back to back in expert order - the engine reads
        expert e of a role at the first one's offset + e x its size, as the GGUF stacks them."""
        plain = sorted(t for t in head if t.startswith("mtp.") and not t.endswith(".scale") and not exp.match(t))
        ex = [exp.match(t) for t in head if exp.match(t)]
        roles = sorted({(m.group(1), m.group(3)) for m in ex}, key=lambda pr: (pr[0], "w1w3w2".index(pr[1])))
        n = {pr: 1 + max(int(m.group(2)) for m in ex if (m.group(1), m.group(3)) == pr) for pr in roles}
        return [(t, False) for t in plain] + [("%s%d.%s.weight" % (p, i, r), i < n[(p, r)] - 1)
                                              for p, r in roles for i in range(n[(p, r)])]

    o.mkdir(parents=True, exist_ok=True)
    with (o / "dspark.bin.part").open("wb") as f:
        for name in SHARDS:
            raw, head, base = shard(d / name)
            for t, packed in order(head):
                e, shape = head[t], list(head[t]["shape"])
                if e["dtype"] == "F8_E4M3":
                    s = head[t[:-len("weight")] + "scale"]
                    out, dt = fp8_to_bf16(data(raw, base, e), data(raw, base, s), shape[0], shape[1]), "BF16"
                elif e["dtype"] == "I8":
                    s = head[t[:-len("weight")] + "scale"]
                    shape = [shape[0], shape[1] * 2]
                    out, dt = fp4_to_mxfp4(data(raw, base, e), data(raw, base, s), shape[0], shape[1]), "MXFP4"
                elif e["dtype"] in ("BF16", "F32"):
                    out, dt = data(raw, base, e), e["dtype"]
                else:
                    raise SystemExit(f"{name}: {t} is {e['dtype']}, not a type the drafter's pack covers")
                b = out.tobytes()
                f.write(b)
                entries.append([t, dt, off, len(b), shape])
                off += len(b)
                if packed:   # (the next expert of the role follows at once)
                    continue
                pad = (-off) % ALIGN
                f.write(b"\0" * pad)
                off += pad
            del raw
    (o / "dspark.bin.part").replace(o / "dspark.bin")
    (o / "dspark.json").write_text(json.dumps({"from": list(SHARDS), "tensors": entries, "config": cfg}))
    print(f"dspark.bin: {len(entries)} tensors, {off / 1e9:.2f} GB, its geometry from config.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
