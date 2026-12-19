#!/usr/bin/env python3
"""Fresh-process, fixed-profile, counterbalanced 1000+256 NemoChonk benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args, label, exe, fixture, repeat):
    stem = HERE / f'final-{fixture}-{label}-r{repeat}'
    prompt = HERE / ('prompt-1000.ids' if fixture == 'prose' else 'prompt-code-1000.ids')
    ids = prompt.read_text().strip()
    assert len(ids.split(',')) == 1000
    profile = stem.with_suffix('.nc_eprof')
    shutil.copyfile(HERE / 'initial-profile.nc_eprof', profile)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MAYA_NC_', 'NC_'))}
    controls = dict(MAYA_NC_PIN_RAM='1', MAYA_NC_PROFILE=str(profile),
                    MAYA_NC_PROFILE_READONLY='1', MAYA_NC_FLOW_STATS='1')
    env.update(controls)
    cmd = [str(exe), '--serve', '--model', str(args.model), '--backend', 'hip', '--gpus', '0',
           '--max-context', '32768', '--reserve-gb', '2.5', '--cpu-threads', '12',
           '--drafting', 'off', '--prefill-chunk', '4096']
    result = dict(case=label, fixture=fixture, repeat=repeat, command=cmd, env=controls,
                  executable_sha256=sha(exe), prompt_sha256=sha(prompt),
                  initial_profile_sha256=sha(HERE / 'initial-profile.nc_eprof'),
                  model_bytes=args.model.stat().st_size)
    start = time.monotonic()
    with stem.with_suffix('.stderr').open('w') as err, stem.with_suffix('.stdout').open('w') as out:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             env=env, text=True, cwd=HERE)
        watchdog = threading.Timer(180, p.kill)
        watchdog.start()
        try:
            for line in p.stdout:
                out.write(line)
                if line.startswith('READY '):
                    result['ready_seconds'] = time.monotonic() - start
                    p.stdin.write('GEN 256 temperature=0 spec=1 ' + ids + '\n')
                    p.stdin.flush()
                elif line.startswith('DONE '):
                    f = line.split()
                    if len(f) == 11:
                        f.insert(1, '0')
                    result.update(generated=int(f[2]), prompt_tokens=int(f[3]), prompt_ms=float(f[4]),
                                  decode_ms=float(f[5]), finish=f[6], reused=int(f[9]),
                                  expert_hits=int(f[10]), expert_lookups=int(f[11]))
                    result['pp'] = 1000 * (result['prompt_tokens'] - result['reused']) / result['prompt_ms']
                    result['tg'] = 1000 * result['generated'] / result['decode_ms']
                    p.stdin.write('QUIT\n')
                    p.stdin.flush()
                    break
            p.wait(timeout=60)
        finally:
            watchdog.cancel()
            if p.poll() is None:
                p.kill()
                p.wait()
    result.update(exit_code=p.returncode, wall_seconds=time.monotonic()-start)
    result['valid'] = (p.returncode == 0 and result.get('prompt_tokens') == 1000
                       and result.get('generated') == 256 and result.get('reused') == 0)
    stem.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if not result['valid']:
        raise RuntimeError(f'incomplete benchmark: {stem}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', required=True, type=Path)
    ap.add_argument('--candidate', required=True, type=Path)
    ap.add_argument('--model', required=True, type=Path)
    args = ap.parse_args()
    # A/B, B/A, A/B; fresh sessions restore the same expert profile every time.
    for r, order in [(1, ['baseline', 'candidate']), (2, ['candidate', 'baseline']),
                     (3, ['baseline', 'candidate'])]:
        for label in order:
            run(args, label, getattr(args, label).resolve(), 'prose', r)
    for label in ['candidate', 'baseline']:
        run(args, label, getattr(args, label).resolve(), 'code', 1)
