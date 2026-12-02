#!/usr/bin/env python3
"""A/B the KV shard writer: segment size and per-block thread count.

Runs one engine per case, sends a 128K-token prompt, and parses the
`ling kv-store: save ... ms=` line emitted with MAYA_LING_KV_TIMING=1.
Stop the production server first: each case loads the full model.
"""
import argparse, os, queue, re, shutil, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import strata_tokenizer as ST

GGUF = '/root/LLM_model_weight_fast/Ling-3.2-air-Maya-GGUF/Ling-3.2-air-Maya-M-IQ2_S.gguf'
MMPROJ = '/root/LLM_model_weight_fast/Ling-3.2-air-Maya-GGUF/Ling-3.2-air-mmproj-BF16.gguf'
CAL = '/root/LLM_model_weight_fast/Ling-3.2-air-Maya-GGUF/maya-ling/ling-calibration.txt'
PROF = ROOT / 'data/expert-profile-ling32.bin'
TOK = ST.Tokenizer.from_dir('/root/LLM_model_weight_fast/Ling-3.2-air-Maya-GGUF/maya-ling/tokenizer')


def run_case(exe, label, seg, threads, ntokens):
    data = ROOT / 'data' / f'kv-seg-ab-{label}'
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True, exist_ok=True)
    text = 'The quick brown fox jumps over the lazy dog. '
    while len(TOK.encode(text)) < ntokens:
        text += text
    ids = TOK.encode(text)[:ntokens]
    env = os.environ.copy()
    env.update({
        'MAYA_LING_SEQS': '1', 'MAYA_LING_SEQ_CTX': str(max(ntokens + 1024, 1048576)),
        'MAYA_LING_KV_SEG_TOK': str(seg), 'MAYA_LING_KV_WRITE_THREADS': str(threads),
        'MAYA_LING_KV_TIMING': '1',
    })
    logp = Path('/tmp') / f'kv-seg-ab-{label}.log'
    log = open(logp, 'wb')
    p = subprocess.Popen([
        str(exe), '--serve', '--gguf', GGUF, '--max-context', env['MAYA_LING_SEQ_CTX'],
        '--kv', 'nvfp4', '--gpus', '0,1', '--drafting', 'off', '--mmproj', MMPROJ,
        '--cal-file', CAL, '--profile', str(PROF), '--restore-dir', str(data / 'restore'),
        '--restore-dir-max-mb', '4096',
    ], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(x) for x in p.stdout], daemon=True).start()

    def read(timeout):
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return None

    t0 = time.time()
    while time.time() - t0 < 240:
        line = read(1)
        if line and line.startswith('READY'):
            break
    else:
        p.kill(); p.wait(); log.close()
        raise RuntimeError(label + ': no READY')
    p.stdin.write(f"GEN 1 temperature=0 rid=1 {','.join(map(str, ids))}\n")
    p.stdin.flush()
    done = False
    t1 = time.time()
    while time.time() - t1 < 900:
        line = read(1)
        if not line:
            continue
        if line.startswith('DONE '):
            done = True
            break
    p.kill(); p.wait(); log.close()
    text = logp.read_text(errors='replace')
    saves = re.findall(r'ling kv-store: save tokens=(\d+) blocks=(\d+) shards=(\d+) threads=(\d+) ms=([0-9.]+)', text)
    if not saves:
        raise RuntimeError(label + ': no save timing in ' + str(logp))
    final = max(saves, key=lambda x: int(x[0]))
    return {
        'case': label, 'seg_tok': seg, 'threads': threads, 'done': done,
        'tokens': int(final[0]), 'blocks': int(final[1]), 'shards': int(final[2]),
        'actual_threads': int(final[3]), 'ms': float(final[4]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', default='16384,65536')
    ap.add_argument('--threads', default='1,4')
    ap.add_argument('--tokens', type=int, default=131072)
    ap.add_argument('--exe', default=str(ROOT / 'build/maya-ling'))
    args = ap.parse_args()
    cases = []
    for seg in [int(x) for x in args.segments.split(',') if x]:
        for th in [int(x) for x in args.threads.split(',') if x]:
            cases.append((seg, th))
    for seg, th in cases:
        label = f'{seg//1024}k-t{th}'
        try:
            print(run_case(Path(args.exe), label, seg, th, args.tokens), flush=True)
        except Exception as e:
            print({'case': label, 'error': str(e)}, flush=True)


if __name__ == '__main__':
    main()
