import json
import struct
from pathlib import Path

import numpy as np

QK = 256
IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
MODELS = {
    'q6_K': '/root/autodl-tmp/models/sakura-14b-qwen2.5-v1.0-q6k.gguf',
    'iq4_xs': '/root/autodl-tmp/models/sakura-14b-qwen2.5-v1.0-iq4xs.gguf',
}
TYPE_IDS = {'q6_K': 14, 'iq4_xs': 23}
BLOCK_BYTES = {'q6_K': 210, 'iq4_xs': 136}
TENSOR_NAME = 'blk.0.ffn_up.weight'


def read_string(fh):
    n = struct.unpack('<Q', fh.read(8))[0]
    return fh.read(n).decode('utf-8')


def read_value(fh, value_type):
    formats = {
        0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i',
        6: '<f', 7: '<B', 10: '<Q', 11: '<q', 12: '<d',
    }
    if value_type == 8:
        return read_string(fh)
    if value_type == 9:
        elem_type = struct.unpack('<I', fh.read(4))[0]
        count = struct.unpack('<Q', fh.read(8))[0]
        return [read_value(fh, elem_type) for _ in range(count)]
    fmt = formats[value_type]
    return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]


def read_gguf_tensor(path, wanted):
    with open(path, 'rb') as fh:
        if fh.read(4) != b'GGUF':
            raise ValueError('not GGUF')
        version = struct.unpack('<I', fh.read(4))[0]
        if version not in (2, 3):
            raise ValueError(f'unsupported GGUF version {version}')
        tensor_count = struct.unpack('<Q', fh.read(8))[0]
        metadata_count = struct.unpack('<Q', fh.read(8))[0]
        metadata = {}
        for _ in range(metadata_count):
            key = read_string(fh)
            value_type = struct.unpack('<I', fh.read(4))[0]
            metadata[key] = read_value(fh, value_type)
        infos = {}
        for _ in range(tensor_count):
            name = read_string(fh)
            n_dims = struct.unpack('<I', fh.read(4))[0]
            shape = list(struct.unpack('<' + 'Q' * n_dims, fh.read(8 * n_dims)))
            type_id = struct.unpack('<I', fh.read(4))[0]
            offset = struct.unpack('<Q', fh.read(8))[0]
            infos[name] = (shape, type_id, offset)
        alignment = metadata.get('general.alignment', 32)
        data_start = (fh.tell() + alignment - 1) // alignment * alignment
        shape, type_id, offset = infos[wanted]
        raw_nbytes = int(np.prod(shape)) // 256 * {14: 210, 23: 136}[type_id]
        raw = np.memmap(path, dtype=np.uint8, mode='r', offset=data_start + offset,
                        shape=(raw_nbytes,))
        return {'shape': shape, 'type_id': type_id, 'raw': raw}


def split_blocks(fmt, raw, n, k):
    blocks = (n * k) // QK
    expected = blocks * BLOCK_BYTES[fmt]
    if len(raw) != expected:
        raise ValueError(f'{fmt} raw size {len(raw)} != {expected}')
    if fmt == 'q6_K':
        packed = raw.reshape(blocks, 210)
        return {
            'ql': np.ascontiguousarray(packed[:, 0:128]),
            'qh': np.ascontiguousarray(packed[:, 128:192]),
            'scales': np.ascontiguousarray(packed[:, 192:208].view(np.int8)),
            'd': np.ascontiguousarray(packed[:, 208:210].view(np.float16).reshape(blocks)),
        }
    packed = raw.reshape(blocks, 136)
    return {
        'd': np.ascontiguousarray(packed[:, 0:2].view(np.float16).reshape(blocks)),
        'scales_h': np.ascontiguousarray(packed[:, 2:4].view(np.uint16).reshape(blocks)),
        'scales_l': np.ascontiguousarray(packed[:, 4:8]),
        'qs': np.ascontiguousarray(packed[:, 8:136]),
    }


def dequantize(fmt, arrays, n, k):
    out = np.empty((n, k), dtype=np.float32)
    for row in range(n):
        for col in range(k):
            block = row * (k // QK) + col // QK
            r = col % QK
            if fmt == 'q6_K':
                half = r // 128
                il = r % 128
                part = il // 32
                sub = il % 32
                ql = int(arrays['ql'][block, half * 64 + sub + (32 if part in (1, 3) else 0)])
                qh = int(arrays['qh'][block, half * 32 + sub])
                shift = 2 * part
                q = ((ql >> (4 * (part // 2))) & 15) | (((qh >> shift) & 3) << 4)
                q -= 32
                scale = int(arrays['scales'][block, half * 8 + sub // 16 + 2 * part])
                out[row, col] = np.float16(np.float16(arrays['d'][block] * scale) * np.float16(q))
            else:
                ib = r // 32
                j = r % 32
                qs = int(arrays['qs'][block, ib * 16 + j % 16])
                nibble = (qs >> (4 * (j // 16))) & 15
                sl = int(arrays['scales_l'][block, ib // 2])
                sh = int(arrays['scales_h'][block])
                ls = ((sl >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
                out[row, col] = np.float16(np.float16(arrays['d'][block] * (ls - 32)) * np.float16(IQ4_VALUES[nibble]))
    return out


def dequantize_fast(fmt, arrays, n, k):
    rows = np.arange(n)[:, None]
    cols = np.arange(k)[None, :]
    block = rows * (k // QK) + cols // QK
    r = cols % QK
    if fmt == 'q6_K':
        half = r // 128
        il = r % 128
        part = il // 32
        sub = il % 32
        ql = arrays['ql'][block, half * 64 + sub + np.where((part == 1) | (part == 3), 32, 0)]
        qh = arrays['qh'][block, half * 32 + sub]
        shift = 2 * part
        q = ((ql >> (4 * (part // 2))) & 15) | (((qh >> shift) & 3) << 4)
        scale = arrays['scales'][block, half * 8 + sub // 16 + 2 * part]
        return (arrays['d'][block].astype(np.float16) * scale.astype(np.float16) * (q - 32).astype(np.float16)).astype(np.float32)
    ib = r // 32
    j = r % 32
    qs = arrays['qs'][block, ib * 16 + j % 16]
    nibble = (qs >> (4 * (j // 16))) & 15
    sl = arrays['scales_l'][block, ib // 2]
    sh = arrays['scales_h'][block]
    ls = ((sl >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
    return (arrays['d'][block].astype(np.float16) * (ls - 32).astype(np.float16) * IQ4_VALUES[nibble].astype(np.float16)).astype(np.float32)


def synthetic(fmt, n, k, seed=0):
    rng = np.random.default_rng(seed)
    blocks = (n * k) // QK
    if fmt == 'q6_K':
        return {
            'ql': rng.integers(0, 256, (blocks, 128), dtype=np.uint8),
            'qh': rng.integers(0, 256, (blocks, 64), dtype=np.uint8),
            'scales': rng.integers(-8, 8, (blocks, 16), dtype=np.int8),
            'd': (rng.random(blocks, dtype=np.float32) * 0.02 + 0.005).astype(np.float16),
        }
    return {
        'd': (rng.random(blocks, dtype=np.float32) * 0.02 + 0.005).astype(np.float16),
        'scales_h': rng.integers(0, 65536, (blocks,), dtype=np.uint16),
        'scales_l': rng.integers(0, 256, (blocks, 4), dtype=np.uint8),
        'qs': rng.integers(0, 256, (blocks, 128), dtype=np.uint8),
    }


def load_real(fmt, n, k):
    tensor_name = {
        (13824, 5120): 'blk.0.ffn_up.weight',
        (5120, 13824): 'blk.0.ffn_down.weight',
        (5120, 5120): 'blk.0.attn_q.weight',
    }[(n, k)]
    info = read_gguf_tensor(MODELS[fmt], tensor_name)
    k_expected, n_expected = info['shape'][:2]
    if (n_expected, k_expected) != (n, k) or info['type_id'] != TYPE_IDS[fmt]:
        raise ValueError(f'unexpected tensor metadata {info}')
    return split_blocks(fmt, info['raw'], n, k)


def reference(fmt, arrays, n, k, activation):
    weights = dequantize_fast(fmt, arrays, n, k)
    return weights @ activation.T


def json_write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')
