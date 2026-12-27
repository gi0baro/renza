"""CPU-only Mistral 5 GGUF, pixel-to-span and SVE1 checks."""

import math
from pathlib import Path
from struct import iter_unpack, pack, unpack_from
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib


F32, Q8_0, BF16 = 0, 8, 30
PATCH = 14
WIDTH = 32


def string(s):
    return pack('<Q', len(s)) + s.encode('ascii')


def gguf(meta, tensors):
    header = bytearray(pack('<4sIQQ', b'GGUF', 3, len(tensors), len(meta)))
    for key, value in meta.items():
        header += string(key)
        if isinstance(value, str):
            header += pack('<I', 8) + string(value)
        elif isinstance(value, list):
            header += pack('<IIQ', 9, 8, len(value)) + b''.join(map(string, value))
        else:
            header += pack('<II', 4, value)
    data = bytearray()
    directory = []
    for name, dims, kind, payload in tensors:
        data += bytes(-len(data) % 32)
        directory.append(string(name) + pack(f'<I{len(dims)}QIQ', len(dims), *dims, kind, len(data)))
        data += payload
    header += b''.join(reversed(directory))
    return header + bytes(-len(header) % 32) + data


def language():
    tokens = ['[IMG_END]', '[IMG]', '[IMG_BREAK]']
    rows = b''.join(pack('<e32b', scale, *range(-16, 16)) for scale in (0.5, 0, -0.25))
    lm = gguf({'general.architecture': 'mistral5', 'mistral5.embedding_length': WIDTH,
               'tokenizer.ggml.tokens': tokens}, [
        ('token_embd.weight', (WIDTH, len(tokens)), Q8_0, rows),
        ('other.weight', (16384,), F32, bytes(65536)),
    ])
    # The first 64 KiB boundary is in a tensor, not at the encoder.
    lm[65536:65540] = b'GGUF'
    return lm + bytes(-len(lm) % 65536)


def vision():
    meta = {'general.architecture': 'mistral5-vision'}
    meta.update({'mistral5.vision.' + k: v for k, v in {
        'embedding_length': 4, 'feed_forward_length': 4, 'block_count': 1,
        'attention.head_count': 1, 'patch_size': PATCH, 'spatial_merge_size': 2,
        'image_size': 1540, 'projection_dim': WIDTH, 'gelu_tanh': 1,
    }.items()})
    tensors = []

    def select(name, n, columns, kind=BF16):
        one = pack('<f', 1) if kind == F32 else pack('<H', 0x3f80)
        data = bytearray(n * len(columns) * len(one))
        for row, col in enumerate(columns):
            offset = (row * n + col) * len(one)
            data[offset:offset + len(one)] = one
        tensors.append(('v.' + name + '.weight', (n, len(columns)), kind, data))

    area = PATCH ** 2
    select('patch_conv', 3 * area, [0, area, 2 * area, area - 1], F32)
    for name in ('ln_pre', 'blk.0.attn_norm', 'blk.0.ffn_norm', 'pre_proj_norm'):
        tensors.append(('v.' + name + '.weight', (4,), F32, pack('<4f', 1, 1, 1, 1)))
    for name in ('attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn_gate', 'ffn_up', 'ffn_down'):
        select('blk.0.' + name, 4, range(4))
    select('patch_merger', 16, [0, 5, 10, 15])
    select('proj.0', 4, list(range(4)) * 8)
    select('proj.2', WIDTH, range(WIDTH))
    return gguf(meta, tensors)


def png(w, h, gradient=False):
    def chunk(tag, data):
        return pack('>I', len(data)) + tag + data + pack('>I', zlib.crc32(tag + data))

    if gradient:
        data = b''.join(b'\0' + b''.join(bytes([3*x, 4*y, x+y]) for x in range(w)) for y in range(h))
    else:
        data = bytes((1 + 3*w) * h)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(data)) + chunk(b'IEND', b''))


def reference():
    # One identity-weight head, with each rotary pair treated as a complex number.
    def rms(v):
        scale = math.sqrt(sum(x*x for x in v) / 4 + 1e-5)
        return [x / scale for x in v]

    def coord(p, size):
        return min(size - 1, max(0, (p + 0.5) * size / (size + 1) - 0.5))

    patches = []
    for i in range(24):
        x = coord(i % 6 * PATCH, 83)
        y = coord(i // 6 * PATCH, 55)
        right = coord((i % 6 + 1) * PATCH - 1, 83)
        patches.append(rms([(3*x/255 - 0.48145466) / 0.26862954,
                            (4*y/255 - 0.45782750) / 0.26130258,
                            ((x+y)/255 - 0.40821073) / 0.27577711,
                            (3*right/255 - 0.48145466) / 0.26862954]))
    values = list(map(rms, patches))
    rotated = [(complex(a, b) * complex(math.cos(i//6), math.sin(i//6)),
                complex(c, d) * complex(math.cos(i%6/100), math.sin(i%6/100)))
               for i, (a, b, c, d) in enumerate(values)]
    result = []
    for i, (q0, q1) in enumerate(rotated):
        scores = [math.exp((q0*k0.conjugate() + q1*k1.conjugate()).real / 2) for k0, k1 in rotated]
        state = [x + sum(s*y for s, y in zip(scores, col))/sum(scores)
                 for x, col in zip(patches[i], zip(*values))]
        result.append(rms([x + g*g/(1 + math.exp(-g)) for x, g in zip(state, rms(state))]))
    for pos in (0, 2, 4, 12, 14, 16):
        merged = [result[pos + off][d] for d, off in enumerate((0, 1, 6, 7))]
        yield [0.5*x*(1 + math.tanh(math.sqrt(2/math.pi)*(x + 0.044715*x**3))) for x in merged] * 8


def check(directory):
    model, image, out = (directory / name for name in ('model.gguf', 'in.png', 'out.sve'))
    cmd = [sys.argv[1], '--model', model, '--cpu', image, out]
    lm, tail = language(), vision()
    model.write_bytes(lm + tail)
    # The grid (mistral5_image_grid): above the 1540 side, under one 28-pixel unit, off the unit, half-unit ties.
    for w, h, gw, gh in ((83, 55, 3, 2), (1, 2, 1, 1), (4000, 3000, 55, 41), (1540, 1540, 55, 55),
                         (2000, 30, 55, 1), (42, 1600, 1, 55), (1541, 777, 55, 28), (41, 13, 1, 1),
                         (99, 70, 4, 3), (14, 42, 1, 2)):
        image.write_bytes(png(w, h, gradient=w == 83))
        subprocess.run(cmd, check=True)
        data = out.read_bytes()
        count = gh * (gw + 1)
        assert unpack_from('<4s4I', data) == (b'SVE1', count, gw, gh, WIDTH)
        rows = list(iter_unpack('<32f', data[20:]))
        assert len(rows) == count
        for r in range(gh):
            scale = 0.5 if r == gh - 1 else -0.25
            assert rows[r*(gw+1) + gw] == tuple(i*scale for i in range(-16, 16))
        if w == 83:
            for i, expected in enumerate(reference()):
                actual = rows[i + i//gw]
                assert all(abs(a - b) < 1e-5 for a, b in zip(actual, expected)), (i, actual, expected)

    image.write_bytes(png(84, 56))
    model.write_bytes(lm.replace(b'[IMG_END]', b'[UNKNOWN]') + tail)
    subprocess.run(cmd, check=True)
    assert unpack_from('<4s4I', out.read_bytes()) == (b'SVE1', 6, 3, 2, WIDTH)

    matrix = string('v.blk.0.attn_q.weight') + pack('<IQQ', 2, 4, 4)
    wrong_shape = string('v.blk.0.attn_q.weight') + pack('<IQQ', 2, 8, 2)
    for payload, reason in ((bytes(32) + tail, 'no embedded GGUF at byte 131072'),
                            (tail.replace(matrix, wrong_shape), 'invalid Mistral 5 matrix: v.blk.0.attn_q'),
                            (tail[:-4] + pack('<f', math.nan), 'non-finite')):
        model.write_bytes(lm + payload)
        result = subprocess.run(cmd, text=True, capture_output=True)
        assert result.returncode == 1 and reason in result.stderr, result


with TemporaryDirectory() as tmp:
    check(Path(tmp))
