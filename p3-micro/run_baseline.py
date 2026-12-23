#!/usr/bin/env python3
import json
import re
import subprocess
from pathlib import Path

OUT = Path('/root/p3-micro')
BIN = '/root/llama-p3-micro/build/bin/test-backend-ops'
FORMATS = {
    'q6_K': {'bytes_per_element': 210 / 256, 'anchor_gbps': 143.0},
    'iq4_xs': {'bytes_per_element': 136 / 256, 'anchor_gbps': 77.0},
}
SHAPES = [(13824, 5120), (5120, 5120), (5120, 13824)]
NS = [1, 2, 4, 6, 8]
ANSI = re.compile(r'\x1b\[[0-9;]*m')
CASE = re.compile(r'MUL_MAT\(type_a=([^,]+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),')
PERF = re.compile(r'([0-9.]+) us/run.*?([0-9.]+) (GFLOPS|TFLOPS)')


def run(fmt, mode, round_id=None):
    filt = f'type_a={fmt},type_b=f32,(m=(13824|5120),n=(1|2|4|6|8),k=(5120|13824))'
    suffix = '' if round_id is None else f'-r{round_id}'
    log = OUT / f'baseline-{fmt}-{mode}{suffix}.log'
    with log.open('w') as fh:
        subprocess.run([BIN, mode, '-o', 'MUL_MAT', '-p', filt], stdout=fh, stderr=subprocess.STDOUT, check=True)
    return log


def update(fmt):
    path = OUT / f'baseline-{fmt}.json'
    old = json.loads(path.read_text()) if path.exists() else {'format': fmt, 'cells': []}
    cells = {(c['m'], c['n'], c['k']): c for c in old['cells']}
    for m, k in SHAPES:
        for n in NS:
            key = (m, n, k)
            cell = cells.get(key, {'m': m, 'n': n, 'k': k, 'rounds': []})
            for round_id in [1, 2]:
                if any(r['round'] == round_id for r in cell['rounds']):
                    continue
                log = run(fmt, 'perf', round_id)
                found = None
                for line in log.read_text(errors='replace').splitlines():
                    line = ANSI.sub('', line)
                    cm = CASE.search(line)
                    pm = PERF.search(line)
                    if cm and pm and (int(cm.group(2)), int(cm.group(3)), int(cm.group(4))) == key:
                        value = float(pm.group(2)) * (1000 if pm.group(3) == 'TFLOPS' else 1)
                        found = {'round': round_id, 'us': float(pm.group(1)), 'gflops': value}
                        break
                if found is None:
                    raise RuntimeError(f'missing {fmt} {key} round {round_id}')
                cell['rounds'].append(found)
                bpe = FORMATS[fmt]['bytes_per_element']
                cell['tokens_per_sec'] = cell['rounds'][-1]['gflops'] * 1e9 / (2 * m * k)
                cell['effective_gbps'] = cell['tokens_per_sec'] * (m * k * bpe) / 1e9
                cell['bytes_per_element'] = bpe
                cell['tokens_per_sec_mean'] = sum(r['gflops'] for r in cell['rounds']) / len(cell['rounds']) * 1e9 / (2 * m * k)
                cell['effective_gbps_mean'] = cell['tokens_per_sec_mean'] * (m * k * bpe) / 1e9
                cells[key] = cell
                old['cells'] = list(cells.values())
                path.write_text(json.dumps(old, indent=2) + '\n')
    correctness = OUT / f'baseline-{fmt}-test.log'
    with correctness.open('w') as fh:
        subprocess.run([BIN, 'test', '-o', 'MUL_MAT', '-p', f'type_a={fmt},type_b=f32,(m=(13824|5120),n=(1|2|4|6|8),k=(5120|13824))'], stdout=fh, stderr=subprocess.STDOUT, check=True)
    old['correctness_log'] = str(correctness)
    old['correctness'] = '15/15' if '15/15 tests passed' in correctness.read_text(errors='replace') else 'FAIL'
    path.write_text(json.dumps(old, indent=2) + '\n')


for fmt in FORMATS:
    update(fmt)
    data = json.loads((OUT / f'baseline-{fmt}.json').read_text())
    for cell in data['cells']:
        if cell['n'] == 1:
            ratio = cell['effective_gbps_mean'] / FORMATS[fmt]['anchor_gbps']
            print(fmt, cell['m'], cell['n'], cell['k'], f"{cell['tokens_per_sec_mean']:.3f} tok/s", f"{cell['effective_gbps_mean']:.3f} GB/s", f"anchor_ratio={ratio:.3f}", flush=True)
