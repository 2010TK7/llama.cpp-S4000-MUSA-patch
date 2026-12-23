#!/usr/bin/env python3
import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from p3_common import BLOCK_BYTES, IQ4_VALUES, json_write, load_real, reference, synthetic
from tilelang_gemv import iq4xs_gemv, q6k_gemv

OUT = Path('/root/p3-micro')
SHAPES = [(13824, 5120), (5120, 5120)]
NS = [1, 2, 4, 6, 8]
FACTORIES = {'q6_K': q6k_gemv, 'iq4_xs': iq4xs_gemv}
CONFIG = {'block_N': 128, 'block_K': 32, 'threads': 128, 'num_stages': 0}


def errors(ref, got):
    ref64 = ref.astype(np.float64)
    got64 = got.astype(np.float64)
    diff = np.abs(ref64 - got64)
    close = np.isclose(ref64, got64, rtol=1e-3, atol=1e-3)
    denom = np.maximum(np.abs(ref64), 1e-12)
    return {
        'pass': bool(np.all(close)),
        'mismatches': int(np.size(close) - np.count_nonzero(close)),
        'max_abs': float(np.max(diff)),
        'max_rel': float(np.max(diff / denom)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fmt', choices=['q6_K', 'iq4_xs'])
    args = parser.parse_args()
    fmt = args.fmt
    result_path = OUT / f'tilelang-{fmt}.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {'format': fmt, 'config': CONFIG, 'cells': []}
    cells = {(c['m'], c['n'], c['k']): c for c in result['cells']}

    for m, k in SHAPES:
        datasets = {
            'synthetic': synthetic(fmt, m, k, seed=0),
            'real_gguf': load_real(fmt, m, k),
        }
        for n in NS:
            key = (m, n, k)
            if key in cells and cells[key].get('complete'):
                continue
            cell = {'m': m, 'n': n, 'k': k, 'complete': False}
            cells[key] = cell
            result['cells'] = list(cells.values())
            json_write(result_path, result)
            try:
                kernel = FACTORIES[fmt](m, k, n)
                source_path = OUT / f'tilelang-{fmt}-m{m}-n{n}-k{k}-source.musa'
                source_path.write_text(kernel.get_kernel_source())
                rng = np.random.default_rng(1234 + n)
                activation = np.zeros((16, k), dtype=np.float16)
                activation[:n] = rng.standard_normal((n, k), dtype=np.float32).astype(np.float16)
                for data_name, arrays in datasets.items():
                    expected = reference(fmt, arrays, m, k, activation[:n])
                    values = list(arrays.values())
                    if fmt == 'iq4_xs':
                        values.append(IQ4_VALUES.astype(np.float16))
                    tensors = [torch.from_numpy(np.ascontiguousarray(v)).cuda() for v in values]
                    tensors.append(torch.from_numpy(activation).cuda())
                    got = kernel(*tensors).cpu().numpy()[:, :n]
                    cell[data_name] = errors(expected, got)
                    json_write(result_path, result)
                    if not cell[data_name]['pass']:
                        cell['death'] = 'numeric'
                        json_write(result_path, result)
                        raise RuntimeError(f'numeric death {fmt} {key} {data_name}')
                cell['performance'] = measure(kernel, fmt, m, n, k)
                cell['complete'] = True
                json_write(result_path, result)
                print(fmt, key, json.dumps(cell['performance']), flush=True)
            except Exception as exc:
                cell['error'] = str(exc)
                cell['traceback'] = traceback.format_exc()
                if 'death' not in cell:
                    cell['death'] = 'toolchain'
                json_write(result_path, result)
                raise
    result['complete'] = True
    json_write(result_path, result)


def measure(kernel, fmt, m, n, k):
    profiler = kernel.get_profiler()
    latency = profiler.do_bench(backend='cupti')
    weight_bytes = m * k * BLOCK_BYTES[fmt] // 256
    return {
        'latency_ms': latency,
        'tokens_per_sec': n / (latency * 1e-3),
        'effective_gbps': weight_bytes / (latency * 1e-3) / 1e9,
    }


if __name__ == '__main__':
    main()
