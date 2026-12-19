#!/usr/bin/env python3
"""Compare next-token distributions at fixed prefixes; not a quality evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent


def run(args, label, fixture, n):
    with tempfile.TemporaryDirectory(prefix='nc-pp-logits-') as td:
        td = Path(td)
        ids = (HERE / fixture).read_text().strip().split(',')[:n]
        (td / 'prompt.ids').write_text(','.join(ids))
        exe = getattr(args, label)
        cmd = [str(exe), '--model', str(args.model), '--backend', 'hip', '--gpus', '0',
               '--max-context', '32768', '--reserve-gb', '2.5', '--cpu-threads', '12',
               '--drafting', 'off', '--prefill-chunk', '4096', '--tokens', str(td / 'prompt.ids'),
               '-n', '1', '--greedy', '--no-stop', '--dump-logits', str(td / 'logits.bin')]
        env = {k: v for k, v in os.environ.items() if not k.startswith(('MAYA_NC_', 'NC_'))}
        env.update(MAYA_NC_PIN_RAM='1', MAYA_NC_PROFILE=str(HERE / 'initial-profile.nc_eprof'),
                   MAYA_NC_PROFILE_READONLY='1')
        with (HERE / f'final-logits-{fixture}-{n}-{label}.log').open('w') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        vocab = np.fromfile(td / 'logits.bin', dtype='<u4', count=2)[0]
        logits = np.fromfile(td / 'logits.bin', dtype='<f4', offset=8).reshape(-1, int(vocab))[-1]
        assert np.isfinite(logits).all()
        return logits.astype(np.float64)


def logp(x):
    y = x - x.max()
    return y - np.log(np.exp(y).sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ['baseline', 'candidate', 'model']:
        ap.add_argument('--'+key, required=True, type=Path)
    args = ap.parse_args()
    results = []
    for fixture in ['prompt-1000.ids', 'prompt-code-1000.ids']:
        for n in [128, 513, 1000]:
            a = run(args, 'baseline', fixture, n)
            b = run(args, 'candidate', fixture, n)
            la, lb = logp(a), logp(b)
            p, q = np.exp(la), np.exp(lb)
            result = dict(fixture=fixture, prefix=n, baseline_top1=int(a.argmax()), candidate_top1=int(b.argmax()),
                          kl_baseline_candidate=float(np.sum(p*(la-lb))),
                          kl_candidate_baseline=float(np.sum(q*(lb-la))),
                          total_variation=float(np.abs(p-q).sum()/2),
                          rms_logit_delta=float(np.sqrt(np.mean((a-b)**2))), finite=True)
            results.append(result)
            out = dict(baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                       candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(), results=results)
            (HERE / 'final-logits-comparison.json').write_text(json.dumps(out, indent=2)+'\n')
            print(json.dumps(result), flush=True)
