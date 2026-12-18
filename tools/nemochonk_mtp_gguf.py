#!/usr/bin/env python3
# Project Maya - nemochonk
#
# tools/nemochonk_mtp_gguf.py - the MTP head of mistralai/NemoChonk-Nano-95B-A7B-Preview (the mtp_* tensors of its
# safetensors, which the GGUF conversions leave out) as a small GGUF that maya-nemochonk loads beside the trunk's
# (--mtp FILE). The routed experts are written in the trunk GGUF's own expert types (up Q3_K, down Q4_K by default:
# the expert cache's slots and the decode kernels take them as they take the trunk's), the dense matrices in Q8_0,
# the router and the norms in F32.
#
#   convert  MTP.safetensors OUT.gguf [--trunk TRUNK.gguf]   (the experts' types read from the trunk's first MoE block)
#   check    TRUNK.gguf ORIGINAL_REPO_URL INDEX.json          (decodes one trunk expert of the original MXFP4 and
#                                                             compares it with the GGUF's: the MXFP4 reading's test)
#
# The layer's structure (Strata's nc_engine.cu, run_mtp_batch, MIT, github.com/RubenTorney/Strata e3ecf5e0):
#   x   = mtp_linear([mtp_norm_e(embed(token)) ; mtp_norm_h(h)])      h: the trunk's final-normed hidden state
#   sc  = shortcut_moe_pre_norm(x): the router, routed_expert_down_proj -> experts -> routed_expert_norm -> up_proj
#   res = x + attention(attention_norm(x))                            (DSA MQA with its own indexer and cache)
#   res = res + routed + shared_experts(ffn_norm(res))
#   out = mtp_norm(res) -> the trunk's output head; `out` is also the next draft step's h.
#
# Needs numpy, gguf-py (llama.cpp's, --gguf-py DIR) and ggml's quantizers (libggml-base.so, --ggml LIB).
import argparse
import ctypes
import json
import struct
import sys
import urllib.request

import numpy as np

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def mxfp4_decode(w, s):
    # w: uint8 [rows, n/2] (two values a byte, the low nibble first), s: uint8 [rows, n/32] (E8M0 exponents)
    rows = w.shape[0]
    v = np.empty((rows, w.shape[1] * 2), np.float32)
    v[:, 0::2] = FP4[w & 15]
    v[:, 1::2] = FP4[w >> 4]
    sc = np.ldexp(np.float32(1.0), s.astype(np.int32) - 127).astype(np.float32)
    return (v.reshape(rows, -1, 32) * sc[:, :, None]).reshape(rows, -1)


def bf16(raw, shape):
    a = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
    return a.view(np.float32).reshape(shape)


class safetensors_file:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n

    def raw(self, name):
        a, b = self.h[name]['data_offsets']
        self.f.seek(self.base + a)
        return self.f.read(b - a)

    def f32(self, name):
        t = self.h[name]
        r = self.raw(name)
        if t['dtype'] == 'BF16':
            return bf16(r, t['shape'])
        if t['dtype'] == 'F32':
            return np.frombuffer(r, np.float32).reshape(t['shape']).copy()
        raise SystemExit(f'{name}: dtype {t["dtype"]}')

    def u8(self, name):
        return np.frombuffer(self.raw(name), np.uint8).reshape(self.h[name]['shape'])


class ggml_quant:
    def __init__(self, lib):
        self.lib = ctypes.CDLL(lib)
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def rows(self, qtype, x, gguf):
        # x: float32 [rows, n] -> uint8 [rows, row_bytes] of ggml type qtype
        x = np.ascontiguousarray(x, np.float32)
        rows, n = x.shape
        bs, ts = gguf.GGML_QUANT_SIZES[qtype]
        out = np.empty((rows, n // bs * ts), np.uint8)
        self.lib.ggml_quantize_chunk(int(qtype), x.ctypes.data, out.ctypes.data, 0, rows, n, None)
        return out


def trunk_expert_types(path, gguf):
    r = gguf.GGUFReader(path)
    up = down = None
    for t in r.tensors:
        if up is None and t.name.endswith('ffn_up_exps.weight'):
            up = t.tensor_type
        if down is None and t.name.endswith('ffn_down_exps.weight'):
            down = t.tensor_type
    return up, down


def convert(a, gguf):
    Q = gguf.GGMLQuantizationType
    st = safetensors_file(a.mtp)
    q = ggml_quant(a.ggml)
    up_t, down_t = Q.Q3_K, Q.Q4_K
    if a.trunk:
        up_t, down_t = trunk_expert_types(a.trunk, gguf)
    w = gguf.GGUFWriter(a.out, 'nemochonk-mtp')
    w.add_string('nemochonk-mtp.source', 'mistralai/NemoChonk-Nano-95B-A7B-Preview mtp_layers.0')
    p = 'mtp_layers.0.'

    def f32(name, src):
        w.add_tensor(name, np.ascontiguousarray(st.f32(src), np.float32))

    def dense(name, src, qt=Q.Q8_0):
        x = st.f32(src)
        b = q.rows(qt, x, gguf)
        w.add_tensor(name, b, raw_dtype=qt)

    f32('mtp.norm_e.weight', 'mtp_norm_e.weight')
    f32('mtp.norm_h.weight', 'mtp_norm_h.weight')
    f32('mtp.output_norm.weight', 'mtp_norm.weight')
    dense('mtp.eh_proj.weight', 'mtp_linear.weight')
    f32('mtp.attn_norm.weight', p + 'attention_norm.weight')
    dense('mtp.attn_q.weight', p + 'attention.wq.weight')
    dense('mtp.attn_k.weight', p + 'attention.wk.weight')
    dense('mtp.attn_v.weight', p + 'attention.wv.weight')
    dense('mtp.attn_output.weight', p + 'attention.wo.weight')
    dense('mtp.indexer.attn_q_b.weight', p + 'attention.indexer.wq_b.weight')
    dense('mtp.indexer.attn_k.weight', p + 'attention.indexer.wk.weight')
    f32('mtp.indexer.proj.weight', p + 'attention.indexer.weights_proj.weight')
    f32('mtp.indexer.k_norm.weight', p + 'attention.indexer.k_norm.weight')
    f32('mtp.indexer.k_norm.bias', p + 'attention.indexer.k_norm.bias')
    f32('mtp.indexer.q_norm.weight', p + 'attention.indexer.q_input_norm.weight')
    f32('mtp.indexer.q_norm.bias', p + 'attention.indexer.q_input_norm.bias')
    f32('mtp.ffn_norm.weight', p + 'ffn_norm.weight')
    f32('mtp.ffn_pre_exp_norm.weight', p + 'shortcut_moe_pre_norm.weight')
    f32('mtp.ffn_gate_inp.weight', p + 'gate.weight')
    f32('mtp.exp_probs_b.bias', p + 'router_biases')
    dense('mtp.ffn_latent_down.weight', p + 'routed_expert_down_proj.weight')
    dense('mtp.ffn_latent_up.weight', p + 'routed_expert_up_proj.weight')
    f32('mtp.ffn_routed_norm.weight', p + 'routed_expert_norm.weight')
    dense('mtp.ffn_up_shexp.weight', p + 'shared_experts.w1.weight')
    dense('mtp.ffn_down_shexp.weight', p + 'shared_experts.w2.weight')
    ne = sum(1 for k in st.h if k.startswith(p + 'experts.') and k.endswith('.w1.weight'))
    ups, downs = [], []
    for e in range(ne):
        x = p + f'experts.{e}.'
        ups.append(q.rows(up_t, mxfp4_decode(st.u8(x + 'w1.weight'), st.u8(x + 'w1.weight_scale')), gguf))
        downs.append(q.rows(down_t, mxfp4_decode(st.u8(x + 'w2.weight'), st.u8(x + 'w2.weight_scale')), gguf))
        if e % 64 == 63:
            print(f'  experts {e + 1} / {ne}', flush=True)
    w.add_tensor('mtp.ffn_up_exps.weight', np.stack(ups), raw_dtype=up_t)
    w.add_tensor('mtp.ffn_down_exps.weight', np.stack(downs), raw_dtype=down_t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print('wrote', a.out, f'({ne} experts, up {up_t.name}, down {down_t.name})')


def check(a, gguf):
    # the original's first MoE sublayer (5) is the trunk GGUF's first MoE block
    import re
    idx = json.load(open(a.index))['weight_map']
    first = min(int(m.group(1)) for k in idx for m in [re.match(r'layers\.(\d+)\.experts\.0\.w1\.weight$', k)] if m)
    url = lambda fn: f'{a.repo}/resolve/main/{fn}'

    def get(fn, lo, hi):
        rq = urllib.request.Request(url(fn), headers={'Range': f'bytes={lo}-{hi}', 'User-Agent': 'fetch-script'})
        with urllib.request.urlopen(rq, timeout=120) as r:
            return r.read()
    hdrs = {}

    def tensor(name):
        fn = idx[name]
        if fn not in hdrs:
            n = struct.unpack('<Q', get(fn, 0, 7))[0]
            hdrs[fn] = (json.loads(get(fn, 8, 8 + n - 1)), 8 + n)
        h, base = hdrs[fn]
        t = h[name]
        lo, hi = t['data_offsets']
        return np.frombuffer(get(fn, base + lo, base + hi - 1), np.uint8).reshape(t['shape'])
    pre = f'layers.{first}.experts.0.'
    up = mxfp4_decode(tensor(pre + 'w1.weight'), tensor(pre + 'w1.weight_scale'))
    dn = mxfp4_decode(tensor(pre + 'w2.weight'), tensor(pre + 'w2.weight_scale'))
    r = gguf.GGUFReader(a.trunk)
    moe = sorted(int(m.group(1)) for t in r.tensors for m in [re.match(r'blk\.(\d+)\.ffn_up_exps', t.name)] if m)
    by = {t.name: t for t in r.tensors}
    for nm, ref in (('ffn_up_exps', up), ('ffn_down_exps', dn)):
        t = by[f'blk.{moe[0]}.{nm}.weight']
        d = np.asarray(t.data)
        d = d.reshape(-1, d.shape[-1])[:ref.shape[0]]  # expert 0's rows
        g = gguf.quants.dequantize(d, t.tensor_type)
        c = float(np.corrcoef(g.ravel(), ref.ravel())[0, 1])
        print(f'original layers.{first} expert 0 vs blk.{moe[0]}.{nm}[0]: shape {ref.shape} / {g.shape}, corr {c:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf-py', default=None)
    ap.add_argument('--ggml', default=None)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('convert')
    c.add_argument('mtp')
    c.add_argument('out')
    c.add_argument('--trunk', default=None)
    k = sp.add_parser('check')
    k.add_argument('trunk')
    k.add_argument('repo')
    k.add_argument('index')
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import gguf
    if a.cmd == 'convert':
        if not a.ggml:
            raise SystemExit('convert needs --ggml path/to/libggml-base.so')
        convert(a, gguf)
    else:
        check(a, gguf)


if __name__ == '__main__':
    main()
