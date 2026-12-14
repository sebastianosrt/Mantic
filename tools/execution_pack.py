"""MEP1: aligned expert records and reversible 64-row IQ field planes.

No quantization or floating point conversion takes place. The original GGUFs
remain authoritative. Build/verify run offline, outside a serving window.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import numpy as np

from tools.shard_manifest import read_manifest
from tools.source_integrity import file_hash

MAGIC = b'MANTMEP1'
HEADER = struct.Struct('<8sIIQQ32s32s32s')
ENTRY = struct.Struct('<IIIIQQ32s')
SIZES = {29: 56, 16: 66, 17: 74}
E, F, EXPERTS = 5120, 2304, 384


def align(n):
    return (n + 4095) & ~4095


def matrix_pack(raw, ty, rows, cols, inverse=False):
    """Tile order [row/64, column/256], field/sub-block/row planes."""
    if ty not in SIZES or rows % 64 or cols % 256:
        raise ValueError('Unsupported tile geometry or type')
    size = SIZES[ty]
    data = np.frombuffer(raw, dtype=np.uint8)
    if data.size != rows * (cols // 256) * size:
        raise ValueError('Incorrect matrix size')
    nt = rows // 64 * (cols // 256)
    if not inverse:
        blocks = data.reshape(rows // 64, 64, cols // 256, size).transpose(0, 2, 1, 3).reshape(nt, 64, size)
        fields = []
        if ty == 29:
            fields += [blocks[:, :, :32].reshape(nt, 64, 8, 4).transpose(0, 2, 1, 3).reshape(nt, -1),
                       blocks[:, :, 32:48].reshape(nt, 64, 8, 2).transpose(0, 2, 1, 3).reshape(nt, -1)]
            s = blocks[:, :, 48:].copy().view('<u2').reshape(nt, 64, 4)
            d = sum(((s[:, :, i] >> 12).astype(np.uint16) << (4 * i)) for i in range(4))
            # The remaining 48 scale bits stay packed, ordered by original word.
            low = sum(((s[:, :, i] & 4095).astype(np.uint64) << (12 * i)) for i in range(4))
            scales = np.stack([(low >> (8 * i)).astype(np.uint8) for i in range(6)], axis=1).reshape(nt, -1)
            fields += [scales, d.astype('<u2').view(np.uint8).reshape(nt, -1)]
        else:
            codes = blocks[:, :, 2:66].reshape(nt, 64, 8, 2, 4)
            fields += [codes[:, :, :, i, :].transpose(0, 2, 1, 3).reshape(nt, -1) for i in range(2)]
            if ty == 17:
                fields.append(blocks[:, :, 66:74].transpose(0, 2, 1).reshape(nt, -1))
            fields.append(blocks[:, :, :2].reshape(nt, -1))
        return np.concatenate(fields, axis=1).tobytes()
    tiles = data.reshape(nt, 64 * size)
    blocks = np.empty((nt, 64, size), dtype=np.uint8)
    if ty == 29:
        blocks[:, :, :32] = tiles[:, :2048].reshape(nt, 8, 64, 4).transpose(0, 2, 1, 3).reshape(nt, 64, 32)
        blocks[:, :, 32:48] = tiles[:, 2048:3072].reshape(nt, 8, 64, 2).transpose(0, 2, 1, 3).reshape(nt, 64, 16)
        sc = tiles[:, 3072:3456].reshape(nt, 6, 64)
        low = sum(sc[:, i, :].astype(np.uint64) << (8 * i) for i in range(6))
        d = tiles[:, 3456:].copy().view('<u2').reshape(nt, 64)
        words = np.stack([((low >> (12 * i)) & 4095).astype(np.uint16) |
                          (((d >> (4 * i)) & 15) << 12) for i in range(4)], axis=2)
        blocks[:, :, 48:] = words.astype('<u2').view(np.uint8).reshape(nt, 64, 8)
    else:
        codes = np.empty((nt, 64, 8, 2, 4), dtype=np.uint8)
        for i in range(2):
            codes[:, :, :, i, :] = tiles[:, i*2048:(i+1)*2048].reshape(nt, 8, 64, 4).transpose(0, 2, 1, 3)
        blocks[:, :, 2:66] = codes.reshape(nt, 64, 64)
        if ty == 17:
            blocks[:, :, 66:] = tiles[:, 4096:4608].reshape(nt, 8, 64).transpose(0, 2, 1)
        blocks[:, :, :2] = tiles[:, -128:].reshape(nt, 64, 2)
    return blocks.reshape(rows // 64, cols // 256, 64, size).transpose(0, 2, 1, 3).tobytes()


def inventory(pack):
    rows = []
    for line in (pack / 'native_experts.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            f = line.split()
            if len(f) not in (9, 11):
                raise ValueError('Expected explicit native expert shard names')
            row = list(map(int, f[:8]))
            if row[1] not in SIZES or row[2] not in SIZES:
                raise ValueError('Unsupported expert type')
            rows.append((row, f[8:] if len(f) == 11 else f[8:] * 3))
    if [r[0][0] for r in rows] != list(range(40)):
        raise ValueError('Expected all 40 DS4.1 expert layers')
    return rows


def identity(pack, rows):
    provenance = (pack / 'sources.sha256').read_bytes()
    sources = dict(read_manifest(pack))
    hashes = {}
    for line in provenance.decode().splitlines():
        digest, size, alias = line.split()
        if len(bytes.fromhex(digest)) != 32 or alias not in sources or alias in hashes or int(size) != sources[alias].stat().st_size:
            raise ValueError('Invalid source content manifest')
        hashes[alias] = digest
    if set(hashes) != set(sources):
        raise ValueError('Incomplete source content manifest')
    canonical = ''.join(' '.join(map(str, r)) + '\n' for r, _ in rows).encode()
    return hashlib.sha256(canonical + provenance).digest()


def verify_sources(pack):
    sources = dict(read_manifest(pack))
    for line in (pack / 'sources.sha256').read_text().splitlines():
        digest, size, alias = line.split()
        path = sources[alias]
        file_hash(path, digest)


def source_blob(row, expert, files):
    (layer, gu, dn, _, length, go, uo, do), names = row
    gu_len, dn_len = E * F // 256 * SIZES[gu], E * F // 256 * SIZES[dn]
    if length != 2 * gu_len + dn_len:
        raise ValueError('Expert length does not match quantization geometry')
    parts = []
    for name, offset, size in zip(names, (go, uo, do), (gu_len, gu_len, dn_len)):
        data = os.pread(files[name], size, offset + expert * size)
        if len(data) != size:
            raise ValueError('Truncated source tensor')
        parts.append(data)
    return parts


def estimate(pack):
    rows = inventory(pack)
    count = len(rows) * EXPERTS
    payload = sum(row[4] for row, _ in rows) * EXPERTS
    aligned = sum(align(row[4]) for row, _ in rows) * EXPERTS
    index = align(HEADER.size + count * ENTRY.size)
    weights = count * 3 * E * F
    pairs = {}
    for row, _ in rows:
        key = f'{row[1]}/{row[2]}'
        pairs[key] = pairs.get(key, 0) + EXPERTS
    return {'experts': count, 'weights': weights, 'payload_bytes': payload,
            'record_padding_bytes': aligned-payload, 'header_index_bytes': index,
            'file_bytes': aligned+index, 'file_gib': (aligned+index)/2**30,
            'average_bits_per_weight': 8*payload/weights, 'type_pairs': pairs,
            'fp16_weight_write_read_bytes_per_expert': 3*E*F*2*2,
            'illustrative_speedups_not_measurements': {
                'io_5pct_at_1_25x': 1/(.95+.05/1.25),
                'io_5pct_1_25x_plus_kernel_35pct_1_30x': 1/(.60+.05/1.25+.35/1.30),
                'historical_512k_moe_1_5x': 1/(1-(66.006/248.431)*(1-1/1.5)),
                'historical_cached_moe_1_5x': 1/(1-(3.476/11.008)*(1-1/1.5))}}


def build(pack, output, layout='native', limit_gib=None):
    if layout not in ('native', 'tile64') or (limit_gib is not None and limit_gib <= 0):
        raise ValueError('Invalid layout or size limit')
    if output.exists() or output.is_symlink() or output.with_suffix(output.suffix + '.partial').exists():
        raise ValueError('Pack destination already exists')
    rows = inventory(pack)
    source_identity = identity(pack, rows)
    verify_sources(pack)
    sources = dict(read_manifest(pack))
    files = {name: os.open(path, os.O_RDONLY) for name, path in sources.items()}
    encoded = int(layout == 'tile64')
    selected = [(r, e) for r in rows for e in range(EXPERTS)]
    if limit_gib is not None:
        budget = int(limit_gib * 2**30); used = 0; subset = []
        for r, e in selected:
            cost = align(r[0][4])
            if used + cost + align(HEADER.size + (len(subset)+1)*ENTRY.size) > budget: break
            subset.append((r, e)); used += cost
        selected = subset
    tmp = output.with_suffix(output.suffix + '.partial')
    entries = []
    try:
        if not selected:
            raise ValueError('Size limit cannot hold one expert')
        with tmp.open('xb') as out:
            out.seek(align(HEADER.size + ENTRY.size * len(selected)))
            for row, e in selected:
                layer, gu, dn, _, length, *_ = row[0]
                parts = source_blob(row, e, files)
                if encoded:
                    parts = [matrix_pack(p, ty, n, k) for p, ty, n, k in
                             zip(parts, (gu, gu, dn), (F, F, E), (E, E, F))]
                data = b''.join(parts); offset = out.tell()
                entries.append(ENTRY.pack(layer, e, gu, dn, offset, length, hashlib.sha256(data).digest()))
                out.write(data); out.write(bytes(align(length)-length))
                if e == EXPERTS - 1: print(f'packed layer {layer}: {out.tell()/2**30:.3f} GiB', flush=True)
            index = b''.join(entries)
            codebook = Path(__file__).resolve().parents[1] / 'third_party/llama.cpp/ggml/src/ggml-common.h'
            out.seek(0)
            out.write(HEADER.pack(MAGIC, 1, encoded, len(entries), len(index), source_identity,
                                  hashlib.sha256(index).digest(), hashlib.sha256(codebook.read_bytes()).digest()))
            out.write(index); out.flush(); os.fsync(out.fileno())
        tmp.rename(output)
        directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        for fd in files.values(): os.close(fd)


def verify(pack, path, compare_source=True):
    rows = inventory(pack); files = {}
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('MEP must be an independent regular file')
    before = path.stat()
    if compare_source:
        files = {name: os.open(p, os.O_RDONLY) for name, p in read_manifest(pack)}
    try:
        with path.open('rb') as stream:
            header = stream.read(HEADER.size)
            magic, version, layout, count, size, source, idxhash, codebook = HEADER.unpack(header)
            if magic != MAGIC or version != 1 or layout not in (0, 1) or not 0 < count <= 40*EXPERTS or size != count*ENTRY.size or source != identity(pack, rows):
                raise ValueError('Invalid MEP header/source identity')
            expected_codebook = Path(__file__).resolve().parents[1] / 'third_party/llama.cpp/ggml/src/ggml-common.h'
            if codebook != hashlib.sha256(expected_codebook.read_bytes()).digest():
                raise ValueError('Codebook identity mismatch')
            index = stream.read(size)
            if hashlib.sha256(index).digest() != idxhash: raise ValueError('Index checksum mismatch')
            end = align(HEADER.size + size); seen = set()
            for layer, expert, gu, dn, offset, length, digest in ENTRY.iter_unpack(index):
                if layer >= 40 or expert >= EXPERTS or (layer, expert) in seen:
                    raise ValueError('Invalid or duplicate expert')
                r = rows[layer][0]
                if (gu, dn, length) != (r[1], r[2], r[4]) or offset != end:
                    raise ValueError('Invalid expert geometry or offset')
                seen.add((layer, expert)); stream.seek(offset); data = stream.read(length)
                if len(data) != length or hashlib.sha256(data).digest() != digest:
                    raise ValueError(f'Payload checksum mismatch: {layer}/{expert}')
                end = offset + align(length)
                if compare_source:
                    n = E * F // 256 * SIZES[gu]
                    parts = [data[:n], data[n:2*n], data[2*n:]]
                    if layout:
                        parts = [matrix_pack(p, ty, nr, nc, True) for p, ty, nr, nc in
                                 zip(parts, (gu, gu, dn), (F, F, E), (E, E, F))]
                    if parts != source_blob(rows[layer], expert, files): raise ValueError('Lossless round trip failed')
            if path.stat().st_size != end: raise ValueError('Pack length mismatch')
        after = path.stat()
        fields = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if fields(before) != fields(after): raise ValueError('Pack changed during verification')
        # Local verification cache, invalidated by replacement, any write or metadata change.
        # It is not a portable signature; sharing the pack requires verification on that host.
        stamp = path.with_suffix(path.suffix + '.verified')
        temporary = stamp.with_suffix(stamp.suffix + '.tmp')
        temporary.write_text('MANTIC_MEP_VERIFIED_V1 ' + ' '.join(map(str, fields(after))) + ' ' +
                             hashlib.sha256(header).hexdigest() + '\n')
        temporary.replace(stamp)
        return {'verified': True, 'layout': layout, 'experts': count, 'bytes': end, 'source_comparison': compare_source}
    finally:
        for fd in files.values(): os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['build', 'verify', 'estimate']); p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--output', type=Path); p.add_argument('--layout', choices=['native', 'tile64'], default='native')
    p.add_argument('--limit-gib', type=float); p.add_argument('--checksum-only', action='store_true')
    a = p.parse_args()
    if a.action == 'estimate': print(json.dumps(estimate(a.pack), indent=2)); return
    if a.output is None: p.error('--output is required for build and verify')
    if a.action == 'build': build(a.pack, a.output, a.layout, a.limit_gib)
    else: print(json.dumps(verify(a.pack, a.output, not a.checksum_only)))


if __name__ == '__main__': main()
