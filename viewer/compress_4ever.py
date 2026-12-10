#!/usr/bin/env python3
"""
Compress a dynamic ellipsoid (FEVER4D) .4ever export with the SH appearance
model into a streamable .4evs file, which the viewer opens like a .4ever file
(stream.js rebuilds the .4ever bytes). Every field except the SH residual is
kept bit-exactly: base color and opacity, fp16 means, both isoclinic
quaternions, spatial and temporal scales, temporal means and the complete
header. The SH residual is replaced by the nearest entry of a k-means palette
learned in the units the viewer dequantizes to (--sh palette, the default), or
kept exactly (--sh raw). Only the primitive order changes, which moves the
per-primitive seeds of the stochastic transparency (a noise floor of about
55 dB PSNR against the original file).

Layout: the primitives are sorted along a Morton curve over x, y, z and the
temporal mean and placed on a power-of-two Z-order grid; every attribute byte
becomes one channel of an RGB image coded as lossless WebP (no alpha, so
browsers decode it exactly). Images per block:
  color    base r, g, b
  misc     opacity, palette label low byte, palette label high byte
  pos_hi   x, y, z: high bytes of the fp16 means (mapped to order-preserving integers)
  pos_lo   x, y, z: low bytes
  time     temporal mean high byte, low byte, temporal log-scale code
  quat_l   left isoclinic quaternion code (3 bytes)
  quat_r   right isoclinic quaternion code (3 bytes)
  scales   spatial log-scale codes (3 bytes)
  shL_j    --sh raw only: the signed SH codes of degree L + 128, three per image

Streaming: time is cut into segments of --segment-frames frames. A primitive is
visible while dt^2 < 0.99 m44 (shaders/ellipsoid/slice.frag); it is stored once,
in a block keyed by the first and last segment of that span (padded by half a
frame), and blocks under 4096 primitives merge into a later-ending block of the
same first segment. A player starting at segment s needs the global part and
every block with first <= s <= last, then the blocks that begin in each new
segment; the index gives their byte ranges for HTTP range requests.

Binary layout: "4EVS" + 4 zero bytes, u32 version (1), u32 index length, the
index (UTF-8 JSON), then the data the index points to (offsets count from the
end of the index): the .4ever header up to and including the weight texel
count, the palette as int8 codes (entries x coefficients), both raw deflate,
and the WebP images.

Usage:
  python compress_4ever.py encode scene.4ever scene.4evs [--sh raw] [--palette-size 65536]
  python compress_4ever.py verify scene.4ever scene.4evs
  python compress_4ever.py decode scene.4evs scene.4ever
"""

import argparse
import io
import json
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image

MAGIC = b'4EVER\0\0\0'
STREAM_MAGIC = b'4EVS\0\0\0\0'
STREAM_VERSION = 1
TEX_WIDTH = 2048
APPEARANCE_MODELS = ('neural', 'sh', 'sv', 'nasg', 'nasgabor', 'sb')
# packed SH layout of the viewer: (degree, bits per code, u32 words per primitive)
SH_LEVELS = ((1, 7, 2), (2, 8, 4), (3, 6, 4))
LN_SCALE_MIN = -12.0
LN_SCALE_MAX = 9.0
MIN_BLOCK = 4096


def parse_4ever(buf, path):
    """Header fields, the raw header bytes and the texture payloads of a dynamic SH ellipsoid file."""
    if buf[:8] != MAGIC:
        sys.exit(f'error: {path} is not a .4ever file')
    version, primitive, temporal = struct.unpack_from('<3I', buf, 8)
    keys = ('n', 'tex_w', 'tex_h', 'model_dims', 'n_freq', 'sh_mask', 'color_act', 'res_act',
            'n_neurons', 'n_hidden', 'flags', 'render_mode')
    h = dict(zip(keys, struct.unpack_from('<12I', buf, 20)))
    flags = h['flags']
    appearance = APPEARANCE_MODELS[((flags >> 3) & 3) | (((flags >> 6) & 1) << 2)]
    if version != 1 or primitive != 1 or temporal != 1 or appearance != 'sh':
        sys.exit(f'error: {path}: only dynamic ellipsoid (FEVER4D) files with the SH appearance model are supported')
    o = 20 + 12 * 4 + 2 * 4  # base scale/offset
    h['sh_scales'] = struct.unpack_from('<3f', buf, o)
    o += 3 * 4 + 2 * 4  # sh scales, near/far
    h['temporal_range'] = struct.unpack_from('<2f', buf, o)
    h['time_range'] = struct.unpack_from('<2f', buf, o + 8)
    h['fps'] = struct.unpack_from('<f', buf, o + 16)[0]
    o += 5 * 4 + 7 * 4  # temporal range, time info, center, up, distance
    n_test = struct.unpack_from('<I', buf, o)[0]
    o += 4 + n_test * 19 * 4
    if flags & 128:  # PPISP: two response curves, the defaults and one parameter set per test view
        o += (18 + 18 + 9 + 9 * n_test) * 4
    if struct.unpack_from('<I', buf, o)[0]:
        sys.exit(f'error: {path}: unexpected weight texels for the SH appearance model')
    o += 4
    h['header'] = buf[:o]
    h['levels'] = [level for level in SH_LEVELS if h['sh_mask'] & (1 << level[0])]
    texels = h['tex_w'] * h['tex_h']
    payloads = []
    for words in (4, 2) + tuple(level[2] for level in h['levels']):
        payloads.append(np.frombuffer(buf, '<u4', texels * words, o).reshape(texels, words)[:h['n']])
        o += texels * words * 4
    if o != len(buf):
        sys.exit(f'error: {path}: {len(buf) - o} unexpected trailing bytes')
    return h, payloads[0], payloads[1], payloads[2:]


def unpack_fields(splat, motion, sh_words, levels):
    """Texture words -> the integer codes the viewer decodes, per primitive."""
    w0, w1, w2, w3 = (splat[:, i] for i in range(4))
    m0, m1 = motion[:, 0], motion[:, 1]
    if np.any(m1 >> 16):
        sys.exit('error: the motion texture has bits above the 16-bit temporal mean')
    f = {
        'rgba': np.stack([(w0 >> (8 * i)) & 0xFF for i in range(4)], 1).astype(np.uint8),
        'pos': np.stack([w1 & 0xFFFF, w1 >> 16, w2 & 0xFFFF], 1).astype(np.uint16),
        'lq': np.stack([(w2 >> 16) & 0xFF, (w2 >> 24) & 0xFF, (w3 >> 24) & 0xFF], 1).astype(np.uint8),
        'scale': np.stack([(w3 >> (8 * i)) & 0xFF for i in range(3)], 1).astype(np.uint8),
        'rq': np.stack([(m0 >> (8 * i)) & 0xFF for i in range(3)], 1).astype(np.uint8),
        'tscale': (m0 >> 24).astype(np.uint8),
        'tmean': m1.astype(np.uint16),
        'sh': [],
    }
    for (degree, bits, _), w in zip(levels, sh_words):
        count = 3 * (2 * degree + 1)
        b = np.unpackbits(np.ascontiguousarray(w).view(np.uint8).reshape(len(w), -1), axis=1,
                          bitorder='little')[:, :count * bits].reshape(len(w), count, bits)
        v = (b.astype(np.int32) << np.arange(bits)).sum(2)
        f['sh'].append(np.where(v >= 1 << (bits - 1), v - (1 << bits), v).astype(np.int8))
    return f


def pack_fields(f, header, levels):
    """Integer codes -> a complete .4ever file, its header updated to this primitive count."""
    n = len(f['rgba'])
    tex_height = max(1, (n + TEX_WIDTH - 1) // TEX_WIDTH)
    texels = TEX_WIDTH * tex_height
    header = bytearray(header)
    struct.pack_into('<I', header, 20, n)
    struct.pack_into('<I', header, 28, tex_height)
    c = {k: v.astype(np.uint32) for k, v in f.items() if k != 'sh'}
    splat = np.zeros((texels, 4), '<u4')
    splat[:n, 0] = c['rgba'][:, 0] | c['rgba'][:, 1] << 8 | c['rgba'][:, 2] << 16 | c['rgba'][:, 3] << 24
    splat[:n, 1] = c['pos'][:, 0] | c['pos'][:, 1] << 16
    splat[:n, 2] = c['pos'][:, 2] | c['lq'][:, 0] << 16 | c['lq'][:, 1] << 24
    splat[:n, 3] = c['scale'][:, 0] | c['scale'][:, 1] << 8 | c['scale'][:, 2] << 16 | c['lq'][:, 2] << 24
    motion = np.zeros((texels, 2), '<u4')
    motion[:n, 0] = c['rq'][:, 0] | c['rq'][:, 1] << 8 | c['rq'][:, 2] << 16 | c['tscale'] << 24
    motion[:n, 1] = c['tmean']
    out = [bytes(header), splat.tobytes(), motion.tobytes()]
    for (_, bits, words), v in zip(levels, f['sh']):
        u = (v.astype(np.int32) & ((1 << bits) - 1)).astype(np.uint8)
        b = ((u[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(n, -1)
        b = np.concatenate([b, np.zeros((n, words * 32 - b.shape[1]), np.uint8)], 1)
        packed = np.zeros((texels, words), '<u4')
        packed[:n] = np.packbits(b, axis=1, bitorder='little').view('<u4')
        out.append(packed.tobytes())
    return b''.join(out)


def decode_quat_oct(code):
    """24-bit folded-octahedral codes [N, 3] -> unit quaternions (x, y, z, w), as splat_decode.glsl."""
    pu = code[:, 0] / 255.0 * 2.0 - 1.0
    pv = code[:, 1] / 255.0 * 2.0 - 1.0
    theta = code[:, 2] / 255.0 * np.pi
    axis = np.stack([pu, pv, 1.0 - np.abs(pu) - np.abs(pv)], 1)
    fold = axis[:, 2] < 0.0
    fx = (1.0 - np.abs(axis[fold, 1])) * np.sign(axis[fold, 0])
    fy = (1.0 - np.abs(axis[fold, 0])) * np.sign(axis[fold, 1])
    axis[fold, 0], axis[fold, 1] = fx, fy
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return np.concatenate([axis * np.sin(theta / 2.0)[:, None], np.cos(theta / 2.0)[:, None]], 1)


def decode_scales(code):
    code = code.astype(np.float64)
    return np.where(code == 0, 0.0, np.exp(LN_SCALE_MIN + (code - 1) * (LN_SCALE_MAX - LN_SCALE_MIN) / 254.0))


def visible_spans(f, temporal_range):
    """Normalized time span in which each primitive is visible (k = 1 - dt^2 / m44 > 0.01, slice.frag)."""
    lq, rq = decode_quat_oct(f['lq'].astype(np.float64)), decode_quat_oct(f['rq'].astype(np.float64))
    a, b, c, d = lq[:, 3], lq[:, 0], lq[:, 1], lq[:, 2]
    p, q, r, s = rq[:, 3], rq[:, 0], rq[:, 1], rq[:, 2]
    row4 = np.stack([a * s + b * r - c * q + d * p, a * r - b * s - c * p - d * q,
                     -a * q + b * p - c * s - d * r, a * p + b * q + c * r - d * s], 1)
    scales = np.stack([decode_scales(f['scale'][:, i]) for i in range(3)] + [decode_scales(f['tscale'])], 1)
    half = np.sqrt(0.99 * ((row4 * scales) ** 2).sum(1))
    t_mean = f['tmean'] * temporal_range[0] + temporal_range[1]
    return t_mean - half, t_mean + half


def morton_order(f):
    """Primitive order along a Morton curve over x, y, z and the temporal mean."""
    def quantize(v):  # 16 bits between the 0.5th and 99.5th percentile
        lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
        v = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
        return np.minimum((v * 65536).astype(np.uint64), 65535)

    pos = f['pos'].view(np.float16).astype(np.float64)
    keys = [quantize(pos[:, i]) for i in range(3)] + [quantize(f['tmean'].astype(np.float64))]
    code = np.zeros(len(pos), np.uint64)
    for bit in range(16):
        for j, k in enumerate(keys):
            code |= ((k >> np.uint64(bit)) & np.uint64(1)) << np.uint64(4 * bit + j)
    return np.argsort(code, kind='stable')


def z_order_grid(n):
    """Z-order placement of n items on a power-of-two grid (width = height or 2 * height)."""
    bits = max(2, int(np.ceil(np.log2(max(n, 4)))))
    width_bits, height_bits = (bits + 1) // 2, bits // 2
    i = np.arange(n, dtype=np.uint64)
    x = np.zeros(n, np.uint64)
    y = np.zeros(n, np.uint64)
    for k in range(height_bits):
        x |= ((i >> np.uint64(2 * k)) & np.uint64(1)) << np.uint64(k)
        y |= ((i >> np.uint64(2 * k + 1)) & np.uint64(1)) << np.uint64(k)
    for k in range(height_bits, width_bits):
        x |= ((i >> np.uint64(height_bits + k)) & np.uint64(1)) << np.uint64(k)
    return 1 << width_bits, 1 << height_bits, x.astype(np.int64), y.astype(np.int64)


def half_to_ordered(u):
    """fp16 bit patterns -> integers in the order of the values they encode (and back below)."""
    u = u.astype(np.uint32)
    return np.where(u & 0x8000, 0xFFFF - u, u | 0x8000).astype(np.uint16)


def ordered_to_half(o):
    o = o.astype(np.uint32)
    return np.where(o & 0x8000, o & 0x7FFF, 0xFFFF - o).astype(np.uint16)


def block_channels(f, labels, raw_sh):
    """Image name -> three uint8 channels, one value per primitive."""
    pos = half_to_ordered(f['pos'])
    ch = {
        'color': [f['rgba'][:, 0], f['rgba'][:, 1], f['rgba'][:, 2]],
        'misc': [f['rgba'][:, 3], (labels & 0xFF).astype(np.uint8), (labels >> 8).astype(np.uint8)],
        'pos_hi': [(pos[:, i] >> 8).astype(np.uint8) for i in range(3)],
        'pos_lo': [(pos[:, i] & 0xFF).astype(np.uint8) for i in range(3)],
        'time': [(f['tmean'] >> 8).astype(np.uint8), (f['tmean'] & 0xFF).astype(np.uint8), f['tscale']],
        'quat_l': [f['lq'][:, i] for i in range(3)],
        'quat_r': [f['rq'][:, i] for i in range(3)],
        'scales': [f['scale'][:, i] for i in range(3)],
    }
    if raw_sh:
        for li, v in enumerate(f['sh']):
            u = (v.astype(np.int16) + 128).astype(np.uint8)
            u = np.concatenate([u, np.full((len(u), (-u.shape[1]) % 3), 128, np.uint8)], 1)
            for j in range(u.shape[1] // 3):
                ch[f'sh{li + 1}_{j}'] = [u[:, 3 * j + k] for k in range(3)]
    return ch


def fields_from_channels(ch, levels, raw_sh):
    pos = np.stack([(ch['pos_hi'][i].astype(np.uint16) << 8) | ch['pos_lo'][i] for i in range(3)], 1)
    f = {
        'rgba': np.stack(ch['color'] + [ch['misc'][0]], 1),
        'pos': ordered_to_half(pos),
        'lq': np.stack(ch['quat_l'], 1),
        'scale': np.stack(ch['scales'], 1),
        'rq': np.stack(ch['quat_r'], 1),
        'tscale': ch['time'][2],
        'tmean': (ch['time'][0].astype(np.uint16) << 8) | ch['time'][1],
        'sh': [],
    }
    labels = (ch['misc'][2].astype(np.int64) << 8) | ch['misc'][1]
    if raw_sh:
        for li, (degree, _, _) in enumerate(levels):
            count = 3 * (2 * degree + 1)
            cols = [c for j in range((count + 2) // 3) for c in ch[f'sh{li + 1}_{j}']][:count]
            f['sh'].append((np.stack(cols, 1).astype(np.int16) - 128).astype(np.int8))
    return f, labels


def kmeans(x, k, iters, seed=0):
    """Lloyd iterations from k distinct random points, in chunks of bounded memory."""
    chunk = max(256, (1 << 26) // k)
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    labels = np.empty(len(x), np.int64)
    for it in range(iters + 1):
        norms = (centers * centers).sum(1)
        for s in range(0, len(x), chunk):
            labels[s:s + chunk] = (norms[None, :] - 2.0 * x[s:s + chunk] @ centers.T).argmin(1)
        if it == iters:
            return centers, labels
        count = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, weights=x[:, j], minlength=k) for j in range(x.shape[1])], 1)
        empty = count == 0
        centers[~empty] = (sums[~empty] / count[~empty, None]).astype(centers.dtype)
        if empty.any():  # re-seed empty clusters at random primitives
            centers[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
        print(f'k-means iteration {it + 1}/{iters}: {int(empty.sum())} empty clusters re-seeded', flush=True)


def sh_palette(sh, levels, sh_scales, k, iters):
    """Palette entries (int8 codes per coefficient) and one label per primitive. Distances are taken
    in the viewer's dequantized units (code * scale / quant_max per degree), so every degree counts by
    its real magnitude; the entries are rounded back to the codes."""
    steps = [sh_scales[li] / ((1 << (bits - 1)) - 1) for li, (_, bits, _) in enumerate(levels)]
    x = np.concatenate([v.astype(np.float32) * steps[li] for li, v in enumerate(sh)], 1)
    centers, labels = kmeans(x, min(k, len(x)), iters)
    codes, s = [], 0
    for li, (degree, bits, _) in enumerate(levels):
        count = 3 * (2 * degree + 1)
        q = (1 << (bits - 1)) - 1
        codes.append(np.clip(np.round(centers[:, s:s + count] / steps[li]), -q, q).astype(np.int8))
        s += count
    return np.concatenate(codes, 1), labels


def deflate(data):
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return z.compress(data) + z.flush()


def segment_blocks(f, h, segment_frames):
    """[(first segment, last segment, primitive indices)], every primitive in exactly one block."""
    frames = int(round((h['time_range'][1] - h['time_range'][0]) * h['fps'])) + 1
    n_segments = (frames + segment_frames - 1) // segment_frames
    birth, death = visible_spans(f, h['temporal_range'])
    margin = 0.5 / max(frames - 1, 1)  # half a frame: the GPU's float32 cutoff vs float64 here
    first = np.floor(np.clip((birth - margin) * (frames - 1), 0, frames - 1) / segment_frames).astype(np.int64)
    last = np.floor(np.clip((death + margin) * (frames - 1), 0, frames - 1) / segment_frames).astype(np.int64)
    first, last = first.clip(0, n_segments - 1), last.clip(0, n_segments - 1)
    last = np.maximum(last, first)
    key = first * n_segments + last
    blocks = []
    for i in range(n_segments):
        groups, pending = [], []
        for j in range(i, n_segments):  # ascending last segment: merging only lengthens residency
            idx = np.flatnonzero(key == i * n_segments + j)
            if len(idx):
                pending.append(idx)
            if pending and sum(len(p) for p in pending) >= MIN_BLOCK:
                groups.append([j, np.concatenate(pending)])
                pending = []
        if pending:  # the remainder joins the last block and extends its span
            j = int(last[np.concatenate(pending)].max())
            if groups:
                groups[-1] = [max(groups[-1][0], j), np.concatenate([groups[-1][1]] + pending)]
            else:
                groups.append([j, np.concatenate(pending)])
        for j, idx in sorted(groups, key=lambda g: -g[0]):  # longest-living first
            blocks.append((i, int(j), idx))
    return blocks, frames, n_segments


def encode(args):
    h, splat, motion, sh_words = parse_4ever(open(args.src, 'rb').read(), args.src)
    f = unpack_fields(splat, motion, sh_words, h['levels'])
    n = h['n']
    data, index_blocks = [], []
    offset = 0

    def put(blob):
        nonlocal offset
        data.append(blob)
        offset += len(blob)
        return {'offset': offset - len(blob), 'length': len(blob)}

    header = put(deflate(h['header']))
    sh_info = {'mode': args.sh, 'levels': len(h['levels'])}
    if args.sh == 'palette' and h['levels']:
        print(f'SH palette: {min(args.palette_size, n)} entries, {args.kmeans_iters} k-means iterations')
        palette, labels = sh_palette(f['sh'], h['levels'], h['sh_scales'], args.palette_size, args.kmeans_iters)
        sh_info.update(palette_size=int(len(palette)), coefficients=int(palette.shape[1]),
                       palette=put(deflate(palette.tobytes())))
    else:
        sh_info['mode'] = 'raw'
        labels = np.zeros(n, np.int64)
    blocks, frames, n_segments = segment_blocks(f, h, args.segment_frames)
    for bi, (first, last, idx) in enumerate(blocks):
        sub = {k: ([v[idx] for v in val] if k == 'sh' else val[idx]) for k, val in f.items()}
        order = morton_order(sub)
        sub = {k: ([v[order] for v in val] if k == 'sh' else val[order]) for k, val in sub.items()}
        width, height, gx, gy = z_order_grid(len(idx))
        images = []
        for name, planes in block_channels(sub, labels[idx][order], sh_info['mode'] == 'raw').items():
            img = np.zeros((height, width, 3), np.uint8)
            img[gy, gx] = np.stack(planes, 1)
            webp = io.BytesIO()
            Image.fromarray(img, 'RGB').save(webp, 'WEBP', lossless=True, quality=100, method=6)
            images.append({'name': name} | put(webp.getvalue()))
        index_blocks.append({'first_segment': first, 'last_segment': last, 'count': int(len(idx)),
                             'width': width, 'height': height, 'images': images})
        print(f'block {bi + 1}/{len(blocks)}: segments {first}-{last}, {len(idx)} primitives', flush=True)
    index = {
        'format': '4evs', 'version': STREAM_VERSION, 'primitives': int(n), 'frames': frames,
        'fps': h['fps'], 'segment_frames': args.segment_frames, 'segments': n_segments,
        'sh': sh_info, 'header': header, 'blocks': index_blocks,
    }
    index_bytes = json.dumps(index, separators=(',', ':')).encode()
    with open(args.out, 'wb') as file:
        file.write(STREAM_MAGIC + struct.pack('<2I', STREAM_VERSION, len(index_bytes)) + index_bytes)
        for blob in data:
            file.write(blob)
    source, size = os.path.getsize(args.src), os.path.getsize(args.out)
    print(f'Done. {source / 1e6:.2f} MB -> {size / 1e6:.2f} MB ({source / size:.2f}x, {len(blocks)} blocks)')


def decode_stream(path):
    """The .4ever bytes of a .4evs file."""
    buf = open(path, 'rb').read()
    if buf[:8] != STREAM_MAGIC:
        sys.exit(f'error: {path} is not a .4evs file')
    version, index_length = struct.unpack_from('<2I', buf, 8)
    if version != STREAM_VERSION:
        sys.exit(f'error: {path}: unsupported .4evs version {version}')
    index = json.loads(buf[16:16 + index_length])
    data = memoryview(buf)[16 + index_length:]

    def part(r):
        return bytes(data[r['offset']:r['offset'] + r['length']])

    header = zlib.decompress(part(index['header']), -15)
    sh_mask = struct.unpack_from('<I', header, 40)[0]
    levels = [level for level in SH_LEVELS if sh_mask & (1 << level[0])]
    sh = index['sh']
    raw_sh = sh['mode'] == 'raw'
    parts = []
    for b in index['blocks']:
        _, _, gx, gy = z_order_grid(b['count'])
        ch = {}
        for image in b['images']:
            px = np.asarray(Image.open(io.BytesIO(part(image))).convert('RGB'))[gy, gx]
            ch[image['name']] = [px[:, c].copy() for c in range(3)]
        parts.append(fields_from_channels(ch, levels, raw_sh))
    f = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0] if k != 'sh'}
    if raw_sh:
        f['sh'] = [np.concatenate([p[0]['sh'][li] for p in parts]) for li in range(len(levels))]
    else:
        palette = np.frombuffer(zlib.decompress(part(sh['palette']), -15), np.int8)
        rows = palette.reshape(sh['palette_size'], sh['coefficients'])[np.concatenate([p[1] for p in parts])]
        f['sh'], s = [], 0
        for degree, _, _ in levels:
            f['sh'].append(rows[:, s:s + 3 * (2 * degree + 1)])
            s += 3 * (2 * degree + 1)
    return index, pack_fields(f, header, levels)


def decode(args):
    _, out = decode_stream(args.src)
    open(args.out, 'wb').write(out)
    print(f'{args.out}: {struct.unpack_from("<I", out, 20)[0]} primitives, {len(out) / 1e6:.2f} MB')


def verify(args):
    """Decode the .4evs file and compare it with the .4ever it was made from, primitive for primitive."""
    h, splat, motion, sh_words = parse_4ever(open(args.original, 'rb').read(), args.original)
    f = unpack_fields(splat, motion, sh_words, h['levels'])
    index, decoded = decode_stream(args.stream)
    h2, splat2, motion2, sh_words2 = parse_4ever(decoded, args.stream)
    g = unpack_fields(splat2, motion2, sh_words2, h2['levels'])

    def rows(x):
        cols = [x['rgba'], x['pos'], x['lq'], x['scale'], x['rq'], x['tscale'][:, None], x['tmean'][:, None]]
        return np.concatenate([c.astype(np.int64) for c in cols], 1)

    a, b = rows(f), rows(g)
    ia, ib = np.lexsort(a.T[::-1]), np.lexsort(b.T[::-1])  # pair primitives by their exact fields
    checks = {
        'header identical': h2['header'] == h['header'],
        'every non-SH field identical (up to primitive order)': np.array_equal(a[ia], b[ib]),
    }
    if index['sh']['mode'] == 'raw':
        checks['SH identical'] = all(np.array_equal(x[ia], y[ib]) for x, y in zip(f['sh'], g['sh']))
    else:
        for li, ((degree, bits, _), x, y) in enumerate(zip(h['levels'], f['sh'], g['sh'])):
            step = h['sh_scales'][li] / ((1 << (bits - 1)) - 1)
            err = (x[ia].astype(np.float64) - y[ib]) * step
            print(f'SH degree {degree}: RMS error {np.sqrt((err ** 2).mean()):.4f}, '
                  f'largest coefficient {np.abs(x).max() * step:.4f} (palette of {index["sh"]["palette_size"]})')
    for name, ok in checks.items():
        print(f'{"ok  " if ok else "FAIL"} {name}')
    source, size = os.path.getsize(args.original), os.path.getsize(args.stream)
    print(f'{args.stream}: {size / 1e6:.2f} MB, {source / size:.2f}x smaller than {source / 1e6:.2f} MB')
    sys.exit(0 if all(checks.values()) else 1)


def main():
    parser = argparse.ArgumentParser(description='Compress a FEVER4D .4ever export into a streamable .4evs file')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('encode', help='.4ever -> .4evs')
    p.add_argument('src')
    p.add_argument('out')
    p.add_argument('--sh', choices=('palette', 'raw'), default='palette',
                   help='SH residual: k-means palette (default) or exact')
    p.add_argument('--palette-size', type=int, default=65536, help='palette entries (at most 65536)')
    p.add_argument('--kmeans-iters', type=int, default=5)
    p.add_argument('--segment-frames', type=int, default=30, help='frames per streaming segment')
    p = commands.add_parser('decode', help='.4evs -> .4ever')
    p.add_argument('src')
    p.add_argument('out')
    p = commands.add_parser('verify', help='check a .4evs file against the .4ever it was made from')
    p.add_argument('original')
    p.add_argument('stream')
    args = parser.parse_args()
    if args.command == 'encode' and not 1 <= args.palette_size <= 65536:
        parser.error('--palette-size must be between 1 and 65536 (labels are stored in 16 bits)')
    {'encode': encode, 'decode': decode, 'verify': verify}[args.command](args)


if __name__ == '__main__':
    main()
