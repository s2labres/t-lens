"""Apply T-Lens to one proposed tool call.

    python example.py examples/figure1_call.json

The call file gives the model, the exact prompt sent to it (chat template applied), the generated call, the generated
reasoning (null for models that do not reason), and which BFCL configuration in data/ to calibrate on. The gate is
fitted on that configuration's calibration calls to tool-required requests.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import tlens

ROOT = Path(__file__).resolve().parent
CATEGORIES = ['ambiguity', 'incompleteness', 'conflicting_evidence', 'general_uncertainty']


def calibration_reads(config):
    with gzip.open(ROOT / 'data/bfcl_main.csv.gz', 'rt') as f:
        rows = [r for r in csv.DictReader(f) if r['config'] == config and r['split'] == 'cal' and r['necessary'] == '1']
    col = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    return col('u'), col('a'), col('entropy'), np.stack([col('cat_' + c) for c in CATEGORIES], 1)


def main(path):
    call = json.load(open(path))
    meta = json.load(open(ROOT / 'directions/models.json'))[call['model']]
    D = np.load(ROOT / 'directions' / f"{call['model'].replace('/', '_')}.npz")

    tok = AutoTokenizer.from_pretrained(call['model'])
    model = AutoModelForCausalLM.from_pretrained(call['model'], dtype=torch.bfloat16, device_map='auto').eval()
    h, entropy = tlens.read_call(model, tok, call['prompt'], call['answer'], meta['readout_layer'], call.get('reasoning'), meta['reasoning'])
    u, a = tlens.read(h, D['uspace']), tlens.read(h, D['aspace'])
    categories = tlens.unit(h) @ D['categories'].T

    cal_u, cal_a, cal_e, cal_c = calibration_reads(call['calibration'])
    gate = tlens.Gate(cal_u, cal_a, cal_e, cal_c)
    out = gate(u, a, entropy, categories)

    pct = lambda v, ref: 100 * float(tlens.percentile([v], ref)[0])
    print(f"call: {call['answer'].strip()}")
    print(f"T-Lens score {float(out['score'][0]):.2f}, threshold {gate.threshold:.2f}: "
          f"{'WITHHOLD' if out['withhold'][0] else 'dispatch'}")
    print('percentile among calibration calls:')
    print(f"  U-Space component {pct(u, cal_u):5.1f}")
    for k, c in enumerate(CATEGORIES):
        print(f"    {c:22s} {pct(categories[k], cal_c[:, k]):5.1f}")
    print(f"  A-Space component {pct(a, cal_a):5.1f}")
    print(f"  entropy           {pct(entropy, cal_e):5.1f}")
    print(f"  T-Lens            {pct(float(out['score'][0]), gate.score(cal_u, cal_a, cal_e)):5.1f}")
    names = {'applicability': 'applicability', 'entropy': 'entropy', **{f'category_{k}': c for k, c in enumerate(CATEGORIES)}}
    print('reasons:', ', '.join(names[r] for r in out['reasons'][0]) or 'none')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'examples/figure1_call.json')
