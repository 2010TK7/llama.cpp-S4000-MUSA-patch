#!/usr/bin/env python3
import hashlib
import json
from datetime import datetime
from pathlib import Path

OUT = Path('/root/p3-micro')
REPORT = Path('/root/docs/p3-micro/terminal-report.txt')
SHAPES = [(13824, 5120), (5120, 5120)]
NS = [1, 2, 4, 6, 8]


def load(name):
    return json.loads((OUT / name).read_text())


def cells(data):
    return {(c['m'], c['n'], c['k']): c for c in data['cells']}


baseline = {fmt: cells(load(f'baseline-{fmt}.json')) for fmt in ['q6_K', 'iq4_xs']}
tile = {fmt: cells(load(f'tilelang-{fmt}.json')) for fmt in ['q6_K', 'iq4_xs']}

lines = []
lines += [
    '# P3-MICRO-KILLGATE-1 terminal report',
    '',
    f'Generated: {datetime.now().isoformat(timespec="seconds")}',
    '',
    '## Environment',
    '',
    '- Device: MTT S4000 / mp_22, MUSA SDK 5.2.0, driver 5.2.0-server',
    '- llama.cpp baseline: scratch `p3-micro`, base `musa-s4000 = 20b06e366`',
    '- TileLang: `/opt/tilelang_only`, version `0.1.12+musa.5`, `/usr/bin/python`',
    '- Kernel: standalone dequant-GEMV, M=16 padded, only first n columns valid; `num_stages=0`',
    '- Main configuration: `block_N=128`, `block_K=32`, `threads=128`, fp32 `reduce_sum`',
    '- Weight throughput: GFLOPS converted to tokens/s and effective weight GB/s. TileLang throughput uses measured full-kernel latency; host reference and model files are excluded.',
    '- Real tensors: `blk.0.ffn_up.weight` and `blk.0.attn_q.weight` from the two production GGUF files, read-only. The optional down shape was measured only in the llama.cpp baseline.',
    '- iq4_xs uses the GGML `kvalues_iq4nl` 16-entry LUT, not a linear offset approximation.',
    '',
    '## Baseline anchors and correctness',
    '',
    '- q6_K n=1: FFN up 169.107 GB/s (anchor ratio 1.183), attention 147.521 GB/s (1.032).',
    '- iq4_xs n=1: FFN up 88.508 GB/s (1.149), attention 81.301 GB/s (1.056).',
    '- All n=1 cells are within the required +/-30% sanity band.',
    '- Baseline CPU comparisons: q6_K 15/15, iq4_xs 15/15 (including the optional down shape).',
    '',
    '## Per-cell comparison',
    '',
    '| format | m | n | k | Baseline tok/s | Baseline GB/s | TileLang tok/s | TileLang GB/s | Delta |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
]

stats = {}
for fmt in ['q6_K', 'iq4_xs']:
    ratios = []
    best = None
    for m, k in SHAPES:
        for n in NS:
            key = (m, n, k)
            b = baseline[fmt][key]
            t = tile[fmt].get(key)
            if not t or not t.get('complete'):
                continue
            delta = (t['performance']['effective_gbps'] / b['effective_gbps_mean'] - 1) * 100
            ratios.append(delta)
            if best is None or delta > best[0]:
                best = (delta, key, t['performance'])
            lines.append(f"| {fmt} | {m} | {n} | {k} | {b['tokens_per_sec_mean']:.3f} | {b['effective_gbps_mean']:.3f} | {t['performance']['tokens_per_sec']:.3f} | {t['performance']['effective_gbps']:.3f} | {delta:+.3f}% |")
    stats[fmt] = {'ratios': ratios, 'best': best}

lines += ['', '## Gates and postmortem', '']
for fmt in ['q6_K', 'iq4_xs']:
    ratios = stats[fmt]['ratios']
    best = stats[fmt]['best']
    numeric_death = any(c.get('death') == 'numeric' for c in tile[fmt].values())
    pass20 = sum(d >= 20 for d in ratios)
    under5 = sum(d < -5 for d in ratios)
    performance_pass = pass20 > len(ratios) / 2 and under5 == 0
    lines += [
        f'### {fmt}',
        '',
        '- Tile configuration: `block_N=128`, `block_K=32`, `threads=128`, `num_stages=0`, fp32 `reduce_sum`; iq4_xs additionally uses a device LUT tensor.',
        f'- Completed performance cells: {len(ratios)}; cells >= +20%: {pass20}; cells < -5%: {under5}.',
        f'- Numeric death: {numeric_death}.',
        f'- Performance PASS: {performance_pass}.',
    ]
    if best:
        delta, key, perf = best
        lines.append(f'- Best cell by relative performance: m={key[0]}, n={key[1]}, k={key[2]}, {perf["tokens_per_sec"]:.3f} tok/s, {perf["effective_gbps"]:.3f} GB/s, delta {delta:+.3f}%.')
    if fmt == 'q6_K':
        lines += [
            '- Compiler/kernel failure record: final `reduce_sum` kernel compiled and passed all numeric cells. Experimental `T.gemm` had one synthetic mismatch (max_abs=0.003692627). block_K=8 failed with `No QY2 MMA instruction shape supports GEMM shape m128n16k8 with block size 128`. A serial-accumulator variant was rejected after producing NaN/racy output.',
            '- Cause: **收益死**. All completed cells are far below the +20% requirement and many are below -5%.',
        ]
    else:
        lines += [
            '- Compiler/kernel failure record: nested `if_then_else` LUT produced incorrect values and was replaced by a device LUT tensor. Experimental `T.gemm` had 28 synthetic mismatches (max_abs=0.0595703125). The `m=5120,n=6` reduce_sum cell has one synthetic mismatch (max_abs=0.00341796875). A serial-accumulator retry was rejected for racy output.',
            '- Cause: **数值死 + 收益死**. The n=6 numeric gate failure is sufficient for numeric death; every completed performance cell is also below -5%.',
        ]
    lines.append('')

lines += [
    '## Final verdict',
    '',
    '**P3 判死.** q6_K is performance-dead and iq4_xs is numeric+performance-dead. No format satisfies P3-MICRO-PASS, so no ggml integration is started.',
    '',
    '## File SHA-256',
    '',
    '```text',
]

files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in {'make_report.py'})
for path in files:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines.append(f'{digest}  {path}')
lines += ['```', '', 'Commit and archive hashes are appended after those operations.', '']
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text('\n'.join(lines))
print(REPORT)
