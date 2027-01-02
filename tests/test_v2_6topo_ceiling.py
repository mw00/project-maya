#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/contract-gates.md
"""v2 6-Topology Hardware Ceiling Benchmark & #2334 468K Recall Harness (Track N6).

Covers:
  - Verified maya-core --serve CLI flags only (mirrors q4_main.cpp & q4_kv_config.h)
  - Exact stdio protocol (READY -> GEN 128 temperature=0 cold=1 <ids> -> DONE -> QUIT)
  - All 6 NVIDIA hardware topologies:
      1) 1x RTX 3090 (sm_86, 24 GB, 936 GB/s)
      2) 1x RTX 5060 Ti (sm_120, 16 GB, 448 GB/s)
      3) 2x RTX 5060 Ti (including #2334 468K end-of-list 10/10 recall mode)
      4) 4x / 8x RTX 5060 Ti
      5) Heterogeneous 1x RTX 3090 + 1x RTX 5060 Ti
      6) Full 9-GPU 1+4+4 (1x RTX 3090 + 8x RTX 5060 Ti)
  - All 6 in-scope models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4)
  - Delivered tok/s (p512, tg128), % of theoretical hardware ceiling (target >= 80% on both),
    draft acceptance rate, 128/128 exact --repeatable parity, and #2334 10/10 468K recall.

Modes:
  - Unit/mock mode (default): python3 -m unittest tests/test_v2_6topo_ceiling.py
    Zero GPU or checkpoint dependencies; portable across CI, Linux, macOS, and Windows.
  - Live GPU mode: python3 tests/test_v2_6topo_ceiling.py --live --binary <maya-core> --model <path>
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cutover_bench_gate as BG  # noqa: E402


# Portable Python mock --serve engine for deterministic end-to-end stdio tests.
# Supports configurable fault injection via environment variables for negative tests.
_MOCK_SERVE_ENGINE_CODE = textwrap.dedent(
    """
    import hashlib
    import os
    import sys

    args = sys.argv[1:]
    draft_on = ("--drafting" in args and args[args.index("--drafting") + 1] != "off")
    ctx = 4096
    if "--max-context" in args:
        ctx = int(args[args.index("--max-context") + 1])
    gpus = [0]
    if "--gpus" in args:
        gpus = [int(x) for x in args[args.index("--gpus") + 1].split(",") if x.strip()]

    kind = os.environ.get("MOCK_ENGINE_KIND", "qwen4moe")
    arch = os.environ.get("MOCK_ARCH", "qwen4exp")
    raw_kv = args[args.index("--kv") + 1] if "--kv" in args else "q8"
    kv_tail_arg = int(args[args.index("--kv-tail") + 1]) if "--kv-tail" in args else 0
    if "MOCK_INFO_KV" in os.environ:
        kv_fmt = os.environ["MOCK_INFO_KV"]
    elif kind in ("ik2", "nemochonk", "glm53", "ds4", "hy4") and raw_kv == "k8v4":
        # Mirror q4_main.cpp:1962 + module_backend.cpp: k8v4 -> key q8 -> INFO kv=q8 in BOTH modes.
        kv_fmt = "q8"
    elif kind == "qwen4moe" and kv_tail_arg > 0:
        # Mirror q4_main.cpp:1592: native tail formatted as <kv>:tail<N>:fit16.
        kv_fmt = f"{raw_kv}:tail{kv_tail_arg}:fit16"
    else:
        kv_fmt = raw_kv
    backend = os.environ.get("MOCK_INFO_BACKEND", args[args.index("--backend") + 1] if "--backend" in args else "cuda")
    omit_backend = os.environ.get("MOCK_OMIT_BACKEND", "0") == "1"
    omit_kv = os.environ.get("MOCK_OMIT_KV", "0") == "1"
    ready_ctx_fast = os.environ.get("MOCK_READY_CTX_FAST", "")
    ready_ctx_rep = os.environ.get("MOCK_READY_CTX_REP", "")
    is_repeatable = "--repeatable" in args
    if is_repeatable and ready_ctx_rep:
        ready_ctx = int(ready_ctx_rep)
    elif (not is_repeatable) and ready_ctx_fast:
        ready_ctx = int(ready_ctx_fast)
    else:
        ready_ctx = int(os.environ.get("MOCK_READY_CTX", str(ctx)))
    emit_vram_env = os.environ.get("MOCK_EMIT_VRAM_REP" if is_repeatable else "MOCK_EMIT_VRAM_FAST", "")
    if emit_vram_env:
        emit_vram = emit_vram_env == "1"
    else:
        emit_vram = os.environ.get("MOCK_EMIT_VRAM", "1") == "1"
    vram_devs_env = os.environ.get("MOCK_VRAM_DEVS", "")
    if vram_devs_env:
        vram_devs = [int(x) for x in vram_devs_env.split(",") if x.strip()]
    else:
        # Native backend (q4_dev_backend.cpp:749) emits local 0..N-1 device indices.
        vram_devs = list(range(len(gpus)))
    vram_totals_env = os.environ.get("MOCK_VRAM_TOTALS", "")
    vram_totals = [int(x) for x in vram_totals_env.split(",") if x.strip()] if vram_totals_env else []
    info_gpus = int(os.environ.get("MOCK_INFO_GPUS", str(len(gpus))))
    info_layers = os.environ.get("MOCK_INFO_LAYERS", "")
    info_rep_field = os.environ.get("MOCK_INFO_REPEATABLE", "")
    multi_slots = int(os.environ.get("MOCK_MULTI_SLOTS", "0"))
    fault = os.environ.get("MOCK_FAULT", "")
    log_gen_path = os.environ.get("MOCK_LOG_GEN", "")
    kv_retrieve = os.environ.get("MOCK_KV_RETRIEVE", "0") == "1"
    kv_retrieve_rep = os.environ.get("MOCK_KV_RETRIEVE_REP", "1" if kv_retrieve else "0") == "1"
    kv_fail_probe = int(os.environ.get("MOCK_KV_FAIL_PROBE", "-1"))
    zero_draft_offers = os.environ.get("MOCK_ZERO_DRAFT_OFFERS", "0") == "1"
    lookup_only_draft = os.environ.get("MOCK_LOOKUP_ONLY_DRAFT", "0") == "1"
    expert_hits = int(os.environ.get("MOCK_EXPERT_HITS", "0"))
    expert_lookups = int(os.environ.get("MOCK_EXPERT_LOOKUPS", "0"))

    if os.environ.get("MOCK_FLOOD_STDERR", "0") == "1":
        # Emit >256 KiB including a single >100 KiB newline-free multi-byte UTF-8 line.
        chunk = ("maya-mock-stderr-line " * 10) + "\\n"
        for _ in range(1500):
            sys.stderr.write(chunk)
        sys.stderr.write("X" * 131072)
        sys.stderr.flush()

    raw_draft_arg = args[args.index("--drafting") + 1] if "--drafting" in args else ""
    default_spec = raw_draft_arg if raw_draft_arg in ("mtp", "lookup", "mtp+lookup") else ("mtp" if draft_on else "off")
    spec_mode = os.environ.get("MOCK_INFO_SPEC", default_spec)
    mtp_default = "1" if (spec_mode in ("mtp", "mtp+lookup", "dspark", "dspark+lookup", "dfly2", "dfly2+lookup") or (draft_on and spec_mode not in ("off", "none", "lookup", "dflash2", "dflash2+lookup"))) else "0"
    lookup_default = "1" if "lookup" in spec_mode else "0"
    mtp_val = os.environ.get("MOCK_INFO_MTP", mtp_default)
    lookup_val = os.environ.get("MOCK_INFO_LOOKUP", lookup_default)
    if "MOCK_INFO_EOS" in os.environ:
        eos_str = os.environ["MOCK_INFO_EOS"]
    elif "--eos" in args:
        eos_str = args[args.index("--eos") + 1]
    else:
        eos_str = "556,558"
    info_extra = os.environ.get("MOCK_INFO_EXTRA", "").strip()
    info_parts = [f"engine=0.1.0-mock", f"engine_kind={kind}", f"arch={arch}", f"context={ready_ctx}"]
    if not omit_kv:
        info_parts.append(f"kv={kv_fmt}")
    if not omit_backend:
        info_parts.append(f"backend={backend}")
    if info_layers:
        info_parts.append(f"layers={info_layers}")
    if info_rep_field:
        info_parts.append(f"repeatable={info_rep_field}")
    if info_extra:
        info_parts.append(info_extra)
    print("INFO " + " ".join(info_parts), flush=True)
    info2 = (
        f"INFO experts=16 expert_slots=16 ram_slots=0 vision=none spec={spec_mode} "
        f"mtp={mtp_val} lookup={lookup_val} gpus={info_gpus}"
    )
    if eos_str:
        info2 += f" eos={eos_str}"
    print(info2, flush=True)
    vram_pci_ovr = os.environ.get("MOCK_VRAM_PCI", "")
    vram_uuid_ovr = os.environ.get("MOCK_VRAM_UUID", "")
    vram_name_ovr = os.environ.get("MOCK_VRAM_NAME", "")
    if emit_vram:
        for idx_d, d in enumerate(vram_devs):
            tot_b = vram_totals[idx_d] if idx_d < len(vram_totals) else 16682713088
            pci_field = vram_pci_ovr if vram_pci_ovr else f"0000:0{idx_d + 1}:00.0"
            uuid_part = f" uuid={vram_uuid_ovr}" if vram_uuid_ovr else ""
            name_part = f" name={vram_name_ovr}" if vram_name_ovr else ""
            print(
                f"VRAM dev={d} pci={pci_field}{uuid_part}{name_part} total={tot_b} free={tot_b - 500000000} "
                f"weights=18552672 kv=1717280 ctx={ready_ctx}",
                flush=True,
            )
    if os.environ.get("MOCK_PRE_READY_T", "0") == "1":
        print("T 42", flush=True)
    ready_extra = f" multi={multi_slots}" if multi_slots > 0 else ""
    post_ready_line = os.environ.get("MOCK_POST_READY_BEFORE_GEN_LINE", "")
    if post_ready_line:
        sys.stdout.write(f"READY {ready_ctx} stop pause{ready_extra}\\n{post_ready_line}\\n")
        sys.stdout.flush()
    else:
        print(f"READY {ready_ctx} stop pause{ready_extra}", flush=True)

    req_counter = 0
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            post_quit = os.environ.get("MOCK_POST_QUIT_LINE", "")
            if post_quit:
                print(post_quit, flush=True)
            hold_s = float(os.environ.get("MOCK_HOLD_STDOUT_AFTER_QUIT_S", "0") or "0")
            if hold_s > 0.0:
                import subprocess as _sp
                _sp.Popen([sys.executable, "-c", f"import time; time.sleep({hold_s})"], close_fds=False)
            break
        if log_gen_path:
            with open(log_gen_path, "a", encoding="utf-8") as lf:
                lf.write(line + "\\n")
        parts = line.split()
        if parts[0] != "GEN":
            print(f"ERR unsupported command {parts[0]}", flush=True)
            continue
        max_new = int(parts[1])
        prompt_ids = [int(x) for x in parts[-1].split(",")]
        n_prompt = len(prompt_ids)
        rid_val = None
        stop_ids_req = []
        for p_tok in parts[2:-1]:
            if p_tok.startswith("rid="):
                rid_val = int(p_tok.split("=", 1)[1])
            elif p_tok.startswith("stop_ids="):
                stop_ids_req = [int(x) for x in p_tok.split("=", 1)[1].split(",") if x.strip()]
        rid_pfx = f"{rid_val} " if (multi_slots > 0 and rid_val is not None) else ""
        cur_idx = req_counter
        req_counter += 1

        if fault == "err_with_pp":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            print(f"ERR {rid_pfx}simulated GPU fault", flush=True)
            print(f"DONE {rid_pfx}0 {n_prompt} 0.0 0.0 cancel 0 0 0 0 0", flush=True)
            continue
        if fault == "cancel":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 cancel 0 0 0 0 0", flush=True)
            continue
        if fault == "token_mismatch":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}{max_new} {n_prompt} 10.0 20.0 length 0 0 0 0 0", flush=True)
            continue
        if fault == "prompt_mismatch":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            for i in range(max_new):
                print(f"T {rid_pfx}{10 + i}", flush=True)
            print(f"DONE {rid_pfx}{max_new} {n_prompt - 1} 10.0 20.0 length 0 0 0 0 0", flush=True)
            continue
        if fault == "cache_hit":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            for i in range(max_new):
                print(f"T {rid_pfx}{10 + i}", flush=True)
            print(f"DONE {rid_pfx}{max_new} {n_prompt} 10.0 20.0 length 0 0 64 1 1", flush=True)
            continue
        if fault == "missing_done":
            print(f"PP {rid_pfx}{n_prompt} {n_prompt} 10.0 51200.0 0", flush=True)
            print(f"T {rid_pfx}42", flush=True)
            break
        if fault == "future_rid" and multi_slots > 0:
            # Emit unsolicited token for a future rid before active DONE.
            print(f"T {(rid_val or 1) + 99} 42", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 20.0 length 0 0 0 0 0", flush=True)
            continue
        if fault == "early_eos":
            print(f"T {rid_pfx}558", flush=True)
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}558", flush=True)
            print(f"DONE {rid_pfx}3 {n_prompt} 10.0 20.0 stop 0 0 0 0 0", flush=True)
            continue
        if fault == "stop_on_id_777":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}777", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 stop 0 0 0 0 0", flush=True)
            continue
        if fault == "fractional_draft":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}43", flush=True)
            print(f"DP {rid_pfx}kept=1.5 offered=2 ds_kept=1 ds_offered=2 lk_kept=0 lk_offered=0 rounds=1", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 length 1 2 0 0 0", flush=True)
            continue
        if fault == "one_tok_draft":
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 length 1 1 0 0 0", flush=True)
            continue
        if fault == "malformed_done_req1" and cur_idx == 1:
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}not_an_int {n_prompt} 10.0 5.0 length", flush=True)
            continue
        if fault == "exit_after_req0" and cur_idx == 0:
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 length 0 0 0 0 0", flush=True)
            sys.exit(0)
        if fault == "neg_token_id":
            print(f"T {rid_pfx}-1", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 length 0 0 0 0 0", flush=True)
            continue
        if fault == "surplus_t_col":
            print(f"T {rid_pfx}42 extra", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 length 0 0 0 0 0", flush=True)
            continue
        if fault == "surplus_done_col":
            print(f"T {rid_pfx}42", flush=True)
            print(f"DONE {rid_pfx}1 {n_prompt} 10.0 5.0 length 0 0 0 0 0 999", flush=True)
            continue
        if fault == "incomplete_dp":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}43", flush=True)
            print(f"DP {rid_pfx}kept=1 offered=2", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 length 1 2 0 0 0", flush=True)
            continue
        if fault == "stop_empty_eos":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}558", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 stop 0 0 0 0 0", flush=True)
            continue
        if fault == "native_midblock_stop":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}558", flush=True)
            print(f"DP {rid_pfx}kept=4 offered=4 ds_kept=4 ds_offered=4 lk_kept=0 lk_offered=0 rounds=0", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 stop 4 4 0 0 0", flush=True)
            continue
        if fault == "native_midblock_impossible":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}558", flush=True)
            print(f"DP {rid_pfx}kept=5 offered=5 ds_kept=5 ds_offered=5 lk_kept=0 lk_offered=0 rounds=0", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 stop 5 5 0 0 0", flush=True)
            continue
        if fault == "mtp_max2_1_1":
            print(f"T {rid_pfx}42", flush=True)
            print(f"T {rid_pfx}43", flush=True)
            print(f"DP {rid_pfx}kept=1 offered=1 ds_kept=1 ds_offered=1 lk_kept=0 lk_offered=0 rounds=1", flush=True)
            print(f"DONE {rid_pfx}2 {n_prompt} 10.0 20.0 length 1 1 0 0 0", flush=True)
            continue
        if fault in ("dspark_max6_5_4_len", "dspark_max6_5_4_stop"):
            fin = "stop" if fault.endswith("_stop") else "length"
            toks = [42, 43, 44, 45, 46, 558 if fin == "stop" else 47]
            for tk in toks:
                print(f"T {rid_pfx}{tk}", flush=True)
            print(f"DP {rid_pfx}kept=4 offered=5 ds_kept=4 ds_offered=5 lk_kept=0 lk_offered=0 rounds=0", flush=True)
            print(f"DONE {rid_pfx}6 {n_prompt} 10.0 20.0 {fin} 4 5 0 0 0", flush=True)
            continue
        if fault == "dspark_max6_4_4_len":
            for tk in (42, 43, 44, 45, 46, 47):
                print(f"T {rid_pfx}{tk}", flush=True)
            print(f"DP {rid_pfx}kept=4 offered=4 ds_kept=4 ds_offered=4 lk_kept=0 lk_offered=0 rounds=0", flush=True)
            print(f"DONE {rid_pfx}6 {n_prompt} 10.0 20.0 length 4 4 0 0 0", flush=True)
            continue

        out_tokens = []
        do_retrieve = kv_retrieve_rep if is_repeatable else kv_retrieve
        if do_retrieve and n_prompt >= 16 and cur_idx != kv_fail_probe:
            # Retrieve the answer tokens immediately following the matching 2-token query cue.
            cue = prompt_ids[-2:]
            found = None
            for idx in range(len(prompt_ids) - 2 - max_new - 1, -1, -1):
                if prompt_ids[idx : idx + 2] == cue:
                    found = prompt_ids[idx + 2 : idx + 2 + max_new]
                    break
            if found is not None and len(found) == max_new:
                out_tokens = found

        if not out_tokens:
            seed_val = int(hashlib.sha256(parts[-1].encode("utf-8")).hexdigest()[:8], 16)
            out_tokens = [10 + ((seed_val + i * 31) % 500) for i in range(max_new)]

        print(f"PP {rid_pfx}{n_prompt} {n_prompt} 12.5 {n_prompt / 0.0125:.1f} 0", flush=True)
        for tid in out_tokens:
            print(f"T {rid_pfx}{tid}", flush=True)
        if draft_on and max_new >= 8 and not zero_draft_offers:
            offered = min(max_new - 2, max(0, (max_new * 3) // 4))
            kept = (offered * 3) // 4
        else:
            kept = 0
            offered = 0
        if draft_on:
            if lookup_only_draft and offered > 0:
                print(
                    f"DP {rid_pfx}kept={kept} offered={offered} ds_kept=0 ds_offered=0 "
                    f"lk_kept={kept} lk_offered={offered} rounds={max(1, max_new // 4)}",
                    flush=True,
                )
            else:
                print(
                    f"DP {rid_pfx}kept={kept} offered={offered} ds_kept={kept} ds_offered={offered} "
                    f"lk_kept=0 lk_offered=0 rounds={max(1, max_new // 4) if offered else 0}",
                    flush=True,
                )
        prompt_ms = 12.5
        decode_ms = 40.0 if max_new > 1 else 0.0
        done_line = (
            f"DONE {rid_pfx}{max_new} {n_prompt} {prompt_ms:.1f} {decode_ms:.1f} length "
            f"{kept} {offered} 0 {expert_hits} {expert_lookups}"
        )
        post_done_line = os.environ.get("MOCK_POST_DONE_BEFORE_NEXT_GEN_LINE", "")
        if post_done_line and cur_idx == 0:
            sys.stdout.write(f"{done_line}\\n{post_done_line}\\n")
            sys.stdout.flush()
        else:
            print(done_line, flush=True)
    """
).strip()


def _make_mock_engine_cmd(tmp_dir: Path, name: str = "mock_engine.py") -> List[str]:
    """Create a cross-platform Python mock engine invoked via [sys.executable, script_path]."""
    script_path = tmp_dir / name
    script_path.write_text(f"{_MOCK_SERVE_ENGINE_CODE}\n", encoding="utf-8")
    return [sys.executable, str(script_path)]


def _mock_host_5060(indices: Sequence[int] = (0,)) -> List[Dict[str, Any]]:
    """Deterministic host GPU table matching mock engine PCI/VRAM for RTX 5060 Ti tests."""
    return [
        {
            "runtime_index": int(r_idx),
            "pci": f"0000:0{slot_i + 1}:00.0",
            "total_bytes": 16682713088,
            "name": "NVIDIA GeForce RTX 5060 Ti",
            "backend": "cuda",
        }
        for slot_i, r_idx in enumerate(indices)
    ]


def _mock_live_session_hw(
    *,
    model_id: str = "qwen4moe",
    topology_id: str = "1x_rtx5060ti",
    kv: str = "q8",
    vram_verified: bool = True,
    vram_source: str = "serve_vram+host_probe",
    variant_verified: bool = True,
    include_recall: bool = False,
    ready_context: Optional[int] = None,
    checkpoint_id: str = "",
    recall_verdict: Optional[BG.Recall2334Verdict] = None,
    serve_cmd: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic per-session hardware verification dict matching ServeHardwareValidation.to_dict()."""
    topo = BG.resolve_topology(topology_id)
    eff_ctx = int(ready_context) if ready_context is not None else (468032 if include_recall else 2048)
    eff_ckpt = checkpoint_id
    if not eff_ckpt and recall_verdict is not None and recall_verdict.checkpoint_id:
        eff_ckpt = recall_verdict.checkpoint_id
    if not eff_ckpt and serve_cmd is not None:
        eff_ckpt = BG._checkpoint_id_from_cmd(serve_cmd)

    def _one(session_name: str, repeatable: bool) -> Dict[str, Any]:
        eff_info_kv = BG._format_effective_kv_with_tail(kv, model_id=model_id, repeatable=repeatable)
        phys_kv = BG.effective_kv_storage_format(kv, model_id=model_id, repeatable=repeatable)
        mapped = [
            {
                "slot": idx,
                "local_dev": idx,
                "requested_gpu": int(topo.default_gpus[idx]),
                "pci": f"0000:0{idx + 1}:00.0" if vram_verified else None,
                "uuid": None,
                "total_bytes": int(dev.vram_gb * (1 << 30)) if vram_verified else None,
                "name": f"NVIDIA GeForce {dev.name}" if vram_verified else None,
                "identity_corroborated": vram_verified,
                "matched_id_kind": "pci" if vram_verified else None,
                "matched_id_value": f"0000:0{idx + 1}:00.0" if vram_verified else None,
            }
            for idx, dev in enumerate(topo.devices)
        ]
        sid = f"live:{session_name}:{topology_id}:{model_id}"
        ordered_rids: List[str] = []
        if recall_verdict is not None:
            if session_name == "fast_recall":
                if recall_verdict.fast_session_id:
                    sid = recall_verdict.fast_session_id
                ordered_rids = list(recall_verdict.fast_ordered_response_ids)
            elif session_name == "repeatable_recall":
                if recall_verdict.repeatable_session_id:
                    sid = recall_verdict.repeatable_session_id
                ordered_rids = list(recall_verdict.repeatable_ordered_response_ids)
        rec: Dict[str, Any] = {
            "model_id": model_id,
            "topology_id": topology_id,
            "backend": "cuda",
            "effective_kv": eff_info_kv,
            "physical_kv_storage": phys_kv,
            "ready_context": eff_ctx,
            "vram_verified": vram_verified,
            "vram_source": vram_source,
            "variant_verified": variant_verified,
            "variant_source": "gguf_header" if variant_verified else "unverified",
            "mapped_devices": mapped,
            "checkpoint_id": eff_ckpt,
            "session_id": sid,
        }
        if ordered_rids:
            rec["ordered_response_ids"] = ordered_rids
        return rec

    out: Dict[str, Any] = {
        "fast_speed": _one("fast_speed", False),
        "repeatable_speed": _one("repeatable_speed", True),
    }
    if include_recall:
        out["fast_recall"] = _one("fast_recall", False)
        out["repeatable_recall"] = _one("repeatable_recall", True)
    return out


def _make_frozen_recall_cases(
    probes: Sequence[Dict[str, Any]],
    *,
    model_id: str = "qwen4moe",
    topology_id: str = "2x_rtx5060ti",
    context_tokens: int = 468000,
    recall_origin: str = "dry_run",
    release_evidence: bool = True,
    fail_indices: Sequence[int] = (),
    skip_repeatable_indices: Sequence[int] = (),
    ready_context: int = 468032,
    kv_format: Optional[str] = None,
    serve_cmd: Optional[Sequence[str]] = None,
    checkpoint_id: str = "",
    command_digest: str = "",
    cmd_prefix_len: int = 1,
    fast_session_id: Optional[str] = None,
    repeatable_session_id: Optional[str] = None,
) -> tuple[BG.Recall2334MaterializedPlan, List[BG.Recall2334Case]]:
    """Freeze a materialized recall plan and construct provenance-bound Recall2334Case objects."""
    eff_kv = kv_format if kv_format is not None else BG.MODEL_CEILING_PROFILES[model_id].default_kv
    eff_ckpt = checkpoint_id or (
        BG._checkpoint_id_from_cmd(serve_cmd, prefix_len=cmd_prefix_len) if serve_cmd is not None else ""
    )
    eff_cmd_dig = command_digest or (
        BG._recall_command_binding_digest(serve_cmd, prefix_len=cmd_prefix_len) if serve_cmd is not None else ""
    )
    frozen_plan = BG.freeze_recall_2334_plan(
        probes,
        topology=topology_id,
        context_tokens=context_tokens,
        release_evidence=release_evidence,
        model_id=model_id,
        recall_origin=recall_origin,
        kv_format=eff_kv,
        checkpoint_id=eff_ckpt,
        command_digest=eff_cmd_dig,
        serve_cmd=serve_cmd,
        cmd_prefix_len=cmd_prefix_len,
    )
    eff_fast_sid = (
        fast_session_id
        if fast_session_id is not None
        else BG._make_session_id(recall_origin, "fast_recall", seed_material=frozen_plan.plan_digest)
    )
    eff_rep_sid = (
        repeatable_session_id
        if repeatable_session_id is not None
        else BG._make_session_id(recall_origin, "repeatable_recall", seed_material=frozen_plan.plan_digest)
    )
    fail_set = set(fail_indices)
    skip_rep_set = set(skip_repeatable_indices)
    cases: List[BG.Recall2334Case] = []
    for seq_i, fp in enumerate(frozen_plan.probes):
        idx = fp.probe_index
        exp = fp.expected_tokens
        act = tuple(t + 1 for t in exp) if idx in fail_set else exp
        rep_toks = None if idx in skip_rep_set else act
        fast_rec = BG._make_recall_response_record(
            origin=recall_origin,
            lane="fast",
            model_id=model_id,
            topology_id=topology_id,
            kv_format=eff_kv,
            checkpoint_id=eff_ckpt,
            command_digest=eff_cmd_dig,
            probe_index=idx,
            sent_prompt_digest=fp.prompt_digest,
            tokens=act,
            ready_context=ready_context,
            prompt_tokens=fp.context_tokens,
            prompt_ms=40.0 + idx * 0.2,
            decode_ms=2.0,
            session_id=eff_fast_sid,
            request_seq=seq_i,
        )
        fast_rid = fast_rec.response_id
        if rep_toks is None:
            rep_rec = None
            rep_rid = ""
        else:
            rep_rec = BG._make_recall_response_record(
                origin=recall_origin,
                lane="repeatable",
                model_id=model_id,
                topology_id=topology_id,
                kv_format=eff_kv,
                checkpoint_id=eff_ckpt,
                command_digest=eff_cmd_dig,
                probe_index=idx,
                sent_prompt_digest=fp.prompt_digest,
                tokens=rep_toks,
                ready_context=ready_context,
                prompt_tokens=fp.context_tokens,
                prompt_ms=41.0 + idx * 0.2,
                decode_ms=2.1,
                session_id=eff_rep_sid,
                request_seq=seq_i,
            )
            rep_rid = rep_rec.response_id
        cases.append(
            BG.Recall2334Case(
                probe_index=idx,
                context_tokens=fp.context_tokens,
                needle_position=fp.needle_position,
                expected_tokens=exp,
                actual_tokens=act,
                matched=(act == exp) and (rep_toks is None or rep_toks == exp),
                latency_ms=40.0,
                repeatable_tokens=rep_toks,
                repeatable_matched=(rep_toks == exp) if rep_toks is not None else None,
                sent_prompt_digest=fp.prompt_digest,
                key_tokens=fp.key_tokens,
                query_tokens=fp.query_tokens,
                model_id=model_id,
                case_origin=recall_origin,
                fast_response_id=fast_rid,
                repeatable_response_id=rep_rid,
                kv_format=frozen_plan.kv_format,
                kv_tail_tokens=frozen_plan.kv_tail_tokens,
                checkpoint_id=eff_ckpt,
                command_digest=eff_cmd_dig,
                fast_ready_context=ready_context,
                repeatable_ready_context=ready_context if rep_toks is not None else 0,
                fast_response_record=fast_rec,
                repeatable_response_record=rep_rec,
            )
        )
    return frozen_plan, cases


def _make_shipping_parity_evidence(
    *,
    model_id: str,
    topology_id: str,
    ceiling: BG.HardwareCeiling,
    delivered_p512_tps: float,
    delivered_tg128_tps: float,
    ratio: float = 1.05,
    entry_origin: str = "dry_run",
    baseline_version: str = "v1.2.43",
    baseline_build: str = "v1.2.43-cuda-shipping",
    serve_cmd: Optional[Sequence[str]] = None,
    checkpoint_path: Optional[str] = None,
    backend: str = "cuda",
) -> BG.ShippingParityEvidence:
    """Build valid independent workload-matched ShippingParityEvidence at the given speed ratio."""
    topo = BG.resolve_topology(topology_id)
    if checkpoint_path is not None:
        ckpt = str(checkpoint_path)
    elif serve_cmd is not None:
        ckpt = BG._extract_cmd_flag_value(serve_cmd, ("--model",), prefix_len=1) or f"{model_id}.gguf"
    else:
        ckpt = f"{model_id}.gguf"
    if serve_cmd is not None:
        gpus_str = BG._extract_cmd_flag_value(serve_cmd, ("--gpus",), prefix_len=1) or ",".join(
            str(g) for g in topo.default_gpus
        )
    else:
        gpus_str = ",".join(str(g) for g in topo.default_gpus)
    kv_base = ceiling.kv_format.split(":", 1)[0]
    kv_tail = BG._parse_kv_tail_tokens(ceiling.kv_format, model_id=model_id)
    bcmd: List[str] = [
        f"maya-core-{baseline_version}",
        "--serve",
        "--model",
        ckpt,
        "--backend",
        backend,
        "--gpus",
        gpus_str,
        "--kv",
        kv_base,
    ]
    if kv_tail > 0:
        bcmd.extend(["--kv-tail", str(kv_tail)])
    devices = tuple(f"NVIDIA GeForce {d.name}" for d in topo.devices)
    base_ev = BG.ShippingParityEvidence(
        model_id=model_id,
        topology_id=topology_id,
        baseline_version=baseline_version,
        baseline_origin=entry_origin,
        kv_format=ceiling.kv_format,
        prefill_prompt_tokens=ceiling.prefill_prompt_tokens,
        decode_prompt_tokens=ceiling.decode_prompt_tokens,
        decode_gen_tokens=ceiling.decode_gen_tokens,
        shipping_p512_tps=float(delivered_p512_tps) / float(ratio),
        shipping_tg128_tps=float(delivered_tg128_tps) / float(ratio),
        baseline_command=tuple(bcmd),
        baseline_build=baseline_build,
        checkpoint_path=ckpt,
        devices=devices,
        backend=backend,
    )
    mid = BG.compute_shipping_parity_measurement_id(base_ev)
    return BG.ShippingParityEvidence(**{**base_ev.__dict__, "measurement_id": mid})


def _write_minimal_gguf(
    path: Path,
    kv_pairs: Sequence[tuple[str, str, Any]],
    *,
    pad_bytes: int = 0,
    tensors: Sequence[tuple[str, Sequence[int], int, int]] = (),
) -> None:
    """Write a valid minimal GGUF v3 file with typed metadata key-value entries and optional tensors."""
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kv_pairs)))
    for key, kind, val in kv_pairs:
        buf.extend(_pack_str(key))
        if kind == "str":
            buf.extend(struct.pack("<I", 8))
            buf.extend(_pack_str(str(val)))
        elif kind == "u16":
            buf.extend(struct.pack("<IH", 2, int(val)))
        elif kind == "u32":
            buf.extend(struct.pack("<II", 4, int(val)))
        elif kind == "i32":
            buf.extend(struct.pack("<Ii", 5, int(val)))
        elif kind == "u32_arr":
            vals = [int(x) for x in val]
            buf.extend(struct.pack("<IIQ", 9, 4, len(vals)))
            for x in vals:
                buf.extend(struct.pack("<I", x))
        elif kind == "bool_arr":
            vals = [1 if bool(x) else 0 for x in val]
            buf.extend(struct.pack("<IIQ", 9, 7, len(vals)))
            for x in vals:
                buf.extend(struct.pack("<B", x))
        elif kind == "nested_arr":
            # Array whose element type is ARRAY (9) - forbidden by q4_gguf.cpp:562-563!
            buf.extend(struct.pack("<IIQ", 9, 9, 1))
            buf.extend(struct.pack("<IQ", 4, 1))
            buf.extend(struct.pack("<I", int(val)))
        else:
            raise ValueError(f"unsupported test GGUF kind {kind}")
    for t_name, t_dims, t_type, t_off in tensors:
        buf.extend(_pack_str(t_name))
        buf.extend(struct.pack("<I", len(t_dims)))
        for d in t_dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", int(t_type), int(t_off)))
    if pad_bytes > 0:
        buf.extend(b"\x00" * pad_bytes)
    path.write_bytes(bytes(buf))


class TestV2SixTopologyCeilingHarness(unittest.TestCase):
    """Comprehensive unit and mock-subprocess tests for v2 6-topology ceiling harness."""

    def test_verified_serve_flags_allowlist_and_engine_dependencies(self) -> None:
        cmd = BG.build_maya_core_serve_cmd(
            "maya-core",
            "model.gguf",
            backend="cuda",
            gpus=(0, 1),
            max_context=32768,
            kv="q8",
            prompt_cache=0,
            profile="experts.profile",
            repeatable=True,
            drafting="mtp",
            eos=(0,),
        )
        self.assertEqual(cmd[0], "maya-core")
        self.assertIn("--serve", cmd)
        self.assertIn("--model", cmd)
        self.assertIn("--backend", cmd)
        self.assertIn("cuda", cmd)
        self.assertIn("--gpus", cmd)
        self.assertIn("0,1", cmd)
        self.assertIn("--max-context", cmd)
        self.assertIn("--kv", cmd)
        self.assertIn("--prompt-cache", cmd)
        self.assertIn("--profile", cmd)
        self.assertIn("--repeatable", cmd)
        self.assertIn("--eos", cmd)

        # Reject forbidden / non-existent flags and engine-invalid combinations (P1-01).
        bad_cmds = [
            ["maya-core", "--serve", "--model", "m.gguf", "--port", "8080"],
            ["maya-core", "--serve", "--model", "m.gguf", "--tp", "4"],
            ["maya-core", "--serve", "--model", "m.gguf", "--bench"],
            ["maya-core", "--serve", "--model", "m.gguf", "--drafting", "dspark"],
            ["maya-core", "--serve", "--model", "m.gguf", "--unknown-flag", "1"],
            ["maya-core", "--serve", "--model", "m.gguf", "--kv", "fp4"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "vulkan"],
            ["maya-core", "--model", "m.gguf"],  # missing --serve
            ["maya-core", "--serve", "--backend", "cuda"],  # missing --model
            ["maya-core", "--serve", "--model=m.gguf"],  # equals syntax disallowed
            # Engine q4_kv_config.h & q4_main.cpp dependency checks:
            ["maya-core", "--serve", "--model", "m.gguf", "--k", "k8v4"],
            ["maya-core", "--serve", "--model", "m.gguf", "--k", "f16", "--v", "q8"],
            ["maya-core", "--serve", "--model", "m.gguf", "--k", "kvarn4", "--v", "q8"],
            ["maya-core", "--serve", "--model", "m.gguf", "--k", "kvarn4", "--v", "kvarn8"],
            ["maya-core", "--serve", "--model", "m.gguf", "--kv", "f16", "--kv-tail", "128"],
            ["maya-core", "--serve", "--model", "m.gguf", "--kv", "q8", "--kv-tail", "100"],
            ["maya-core", "--serve", "--model", "m.gguf", "--max-context", "256", "--kv", "q8", "--kv-tail", "512"],
            ["maya-core", "--serve", "--model", "m.gguf", "--kv-kvarn-iters", "12"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "0,0"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda+sycl", "--gpus", "0,1"],  # missing --layer-split
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda+sycl", "--gpus", "0,1,2", "--layer-split", "10,10"],
            ["maya-core", "--serve", "--model", "m.gguf", "--draft", "dflash2"],  # missing --draft-model
            ["maya-core", "--serve", "--model", "m.gguf", "--draft-model", "d.gguf"],  # missing --draft dflash2
            ["maya-core", "--serve", "--model", "m.gguf", "--dflash-tree", "2"],  # missing --draft dflash2
            ["maya-core", "--serve", "--model", "m.gguf", "--draft", "dflash2", "--draft-model", "d.gguf", "--drafting", "mtp"],
            ["maya-core", "--serve", "--model", "m.gguf", "--spec-min-p", "1.5"],
            ["maya-core", "--serve", "--model", "m.gguf", "--parallel", "0"],
            ["maya-core", "--serve", "--model", "m.gguf", "--kv-streaming", "bogus"],
            ["maya-core", "--serve", "--model", "m.gguf", "--reserve-gb", "nan"],
            # Round 3 P1-01 checks:
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cpu", "--kv", "q4_0"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cpu", "--kv", "k8v4"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cpu", "--kv", "kvarn4"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--eos", "2147483648"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--require-mtp", "--drafting", "off"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "\u0660"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "\uff10,1"],
        ]
        for bad in bad_cmds:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                BG.validate_maya_core_serve_cmd(bad)

        # P1-01: builder must reject parallel=0 instead of silently omitting it.
        with self.assertRaises(ValueError):
            BG.build_maya_core_serve_cmd("maya-core", "m.gguf", backend="cuda", parallel=0)
        with self.assertRaises(ValueError):
            BG.build_maya_core_serve_cmd("maya-core", "m.gguf", backend="cuda", parallel=-2)

        # Valid engine dependency combinations pass cleanly.
        BG.validate_maya_core_serve_cmd(
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda+sycl", "--gpus", "0,0", "--layer-split", "20,20"]
        )
        BG.validate_maya_core_serve_cmd(
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--k", "kvarn8", "--v", "kvarn6", "--kv-tail", "128", "--max-context", "2048"]
        )

        # Cross-check every allowlisted flag against maya-core/q4_main.cpp when present.
        q4_main = REPO_ROOT / "maya-core" / "q4_main.cpp"
        if q4_main.is_file():
            src = q4_main.read_text(encoding="utf-8", errors="replace")
            for flag in sorted(BG.VERIFIED_SERVE_FLAGS_BOOL | BG.VERIFIED_SERVE_FLAGS_VALUE):
                self.assertIn(f'"{flag}"', src, f"allowlisted flag {flag} not found in maya-core/q4_main.cpp")

    def test_explicit_relative_binary_preserved_without_path_search(self) -> None:
        # P1-05: './engine' must NEVER be stripped to 'engine' (which triggers PATH search).
        cmd = BG.build_maya_core_serve_cmd("./engine", "model.gguf", backend="cuda", gpus=(0,))
        self.assertEqual(cmd[0], "./engine")
        self.assertTrue(BG._is_explicit_binary_path(cmd[0]))

        ns_gate = BG.build_parser().parse_args(["--ceiling-live", "--binary", "./engine", "--model-path", "m.gguf"])
        self.assertEqual(ns_gate.binary, "./engine")

        ns_live = _build_live_parser().parse_args(["--live", "--binary", "./engine", "--model", "m.gguf"])
        self.assertEqual(ns_live.binary, "./engine")

    def test_serve_stdin_protocol_format_and_transcript_parser(self) -> None:
        gen_line = BG.format_gen_command(128, [1, 2, 3, 4], temperature=0.0, cold=True)
        self.assertEqual(gen_line, "GEN 128 temperature=0 cold=1 1,2,3,4")

        gen_rid = BG.format_gen_command(
            128,
            [10, 20],
            temperature=0.0,
            cold=True,
            rid=3,
            logit_bias={556: -100.0, 558: -100.0},
        )
        self.assertEqual(gen_rid, "GEN 128 rid=3 temperature=0 cold=1 logit_bias=556:-100,558:-100 10,20")

        transcript = [
            "INFO engine=0.1.0-test engine_kind=qwen4moe context=4096 kv=q8 spec=mtp mtp=1 eos=556,558\n",
            "VRAM dev=0 total=16682713088 free=16000000000 weights=18552672 kv=1717280\n",
            "READY 4096 stop pause\n",
            "PP 512 512 20.0 25600.0 0\n",
            "T 42\n",
            "T 43\n",
            "T 44\n",
            "T 45\n",
            "DP kept=3 offered=4 ds_kept=3 ds_offered=4 lk_kept=0 lk_offered=0 rounds=1\n",
            "DONE 4 512 20.0 50.0 length 3 4 0 0 0\n",
        ]
        ready_ctx, info, vram_lines, results = BG.parse_serve_transcript(transcript)
        self.assertEqual(ready_ctx, 4096)
        self.assertEqual(info["kv"], "q8")
        self.assertEqual(len(vram_lines), 1)
        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res.tokens, (42, 43, 44, 45))
        self.assertAlmostEqual(res.prefill_tps, 25600.0, places=2)
        self.assertAlmostEqual(res.decode_tps, 80.0, places=2)
        self.assertEqual(res.drafts_accepted, 3)
        self.assertEqual(res.drafts_offered, 4)
        self.assertIsNotNone(res.draft_acceptance_rate)
        self.assertAlmostEqual(res.draft_acceptance_rate or 0.0, 0.75, places=4)

        # Errored transcript with stale PP line MUST report 0.0 tok/s, NEVER 51200.0 (P0-09).
        err_transcript = [
            "INFO engine=0.1.0-test engine_kind=qwen4moe context=4096 kv=q8\n",
            "READY 4096 stop pause\n",
            "PP 512 512 10.0 51200.0 0\n",
            "ERR simulated GPU error\n",
            "DONE 0 512 0.0 0.0 cancel 0 0 0 0 0\n",
        ]
        _, _, _, err_results = BG.parse_serve_transcript(err_transcript)
        self.assertEqual(err_results[0].prefill_tps, 0.0)
        self.assertEqual(err_results[0].decode_tps, 0.0)
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(err_results[0], expected_prompt_tokens=512, expected_max_new=1)

    def test_mock_serve_subprocess_session_end_to_end_and_plain_greedy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-mock-") as tmp:
            mock_script = Path(tmp) / "mock_maya_core.py"
            mock_script.write_text(_MOCK_SERVE_ENGINE_CODE, encoding="utf-8")
            fake_model = Path(tmp) / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)
            gen_log = Path(tmp) / "gen_lines.log"

            cmd = [
                sys.executable,
                str(mock_script),
                "--serve",
                "--model",
                str(fake_model),
                "--backend",
                "cuda",
                "--gpus",
                "0",
                "--max-context",
                "2048",
                "--kv",
                "q8",
                "--prompt-cache",
                "0",
                "--drafting",
                "mtp",
                "--eos",
                "0",
                "--repeatable",
            ]
            BG.validate_maya_core_serve_cmd(["maya-core"] + cmd[2:])

            p512_ids = [(i % 200) + 10 for i in range(512)]
            tg128_ids = [(i % 200) + 10 for i in range(128)]
            results = BG.run_maya_core_serve_session(
                cmd,
                [
                    {"max_new": 1, "prompt_ids": p512_ids, "temperature": 0.0, "cold": True},
                    {"max_new": 128, "prompt_ids": tg128_ids, "temperature": 0.0, "cold": True},
                    {"max_new": 128, "prompt_ids": tg128_ids, "temperature": 0.0, "cold": True},
                ],
                env={"MOCK_LOG_GEN": str(gen_log), "MOCK_FLOOD_STDERR": "1"},
                validate_cmd=False,
            )
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0].prompt_tokens, 512)
            self.assertGreater(results[0].prefill_tps, 0.0)
            self.assertEqual(len(results[1].tokens), 128)
            self.assertEqual(len(results[2].tokens), 128)
            self.assertGreater(results[1].decode_tps, 0.0)
            self.assertIsNotNone(results[1].draft_acceptance_rate)
            self.assertGreater(results[1].draft_acceptance_rate or 0.0, 0.5)

            # P1-02: verify NO -100 logit_bias was injected (plain_greedy() preserved).
            logged = gen_log.read_text(encoding="utf-8")
            self.assertNotIn("logit_bias=", logged)

            parity = BG.evaluate_repeatable_parity(results[1].tokens, results[2].tokens, expected_tokens=128)
            self.assertTrue(parity.exact)
            self.assertEqual(parity.status, "128/128 EXACT")

    def test_protocol_err_cancel_token_mismatch_and_cache_hit_rejected(self) -> None:
        # P0-09: strictly fail on ERR, cancel, token-count mismatch, prompt mismatch,
        # unexpected prompt-cache hit, or missing DONE.
        with tempfile.TemporaryDirectory(prefix="maya-v2-proto-") as tmp:
            mock_script = Path(tmp) / "mock_maya_core.py"
            mock_script.write_text(_MOCK_SERVE_ENGINE_CODE, encoding="utf-8")
            fake_model = Path(tmp) / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=1024)
            cmd = [
                sys.executable,
                str(mock_script),
                "--serve",
                "--model",
                str(fake_model),
                "--backend",
                "cuda",
                "--gpus",
                "0",
                "--max-context",
                "2048",
                "--kv",
                "q8",
                "--prompt-cache",
                "0",
            ]
            req = [{"max_new": 8, "prompt_ids": [10, 11, 12, 13], "temperature": 0.0, "cold": True}]

            for fault in ("err_with_pp", "cancel", "token_mismatch", "prompt_mismatch", "cache_hit", "missing_done"):
                with self.assertRaises(RuntimeError, msg=f"fault={fault!r} must raise RuntimeError"):
                    BG.run_maya_core_serve_session(cmd, req, env={"MOCK_FAULT": fault}, validate_cmd=False)

    def test_hung_child_process_tree_timeout_and_cleanup(self) -> None:
        # P0-10: hung child spawning a grandchild must time out cleanly and kill+reap the entire process tree.
        with tempfile.TemporaryDirectory(prefix="maya-v2-hang-") as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            hang_script = Path(tmp) / "hang_engine.py"
            hang_script.write_text(
                textwrap.dedent(
                    f"""
                    import subprocess, sys, time
                    print("INFO engine=0.1.0-hang engine_kind=qwen4moe arch=qwen4exp context=2048 kv=q8 backend=cuda", flush=True)
                    print("VRAM dev=0 total=16682713088 free=16000000000 weights=1024 kv=1024 ctx=2048", flush=True)
                    print("READY 2048 stop pause", flush=True)
                    gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                    with open({str(pid_file)!r}, "w", encoding="utf-8") as f:
                        f.write(str(gc.pid))
                    # Block forever without replying DONE
                    time.sleep(60)
                    """
                ).strip(),
                encoding="utf-8",
            )
            cmd = [sys.executable, str(hang_script)]
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 4, "prompt_ids": [10, 11, 12], "temperature": 0.0, "cold": True}],
                    startup_timeout_s=5.0,
                    per_request_timeout_s=0.6,
                    shutdown_timeout_s=1.0,
                    validate_cmd=False,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 6.0, "hung child should be terminated promptly after per_request_timeout_s")

            if os.name == "posix" and pid_file.is_file():
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                # Give kernel brief moment to complete SIGKILL teardown.
                alive = True
                for _ in range(20):
                    try:
                        os.kill(gc_pid, 0)
                        time.sleep(0.05)
                    except ProcessLookupError:
                        alive = False
                        break
                    except PermissionError:
                        break
                self.assertFalse(alive, f"grandchild pid {gc_pid} survived process-tree cleanup")

    def test_all_6_nvidia_topologies_verified_geometry_kv_precision_and_separate_ceilings(self) -> None:
        # Confirm all 6 canonical topology groups are represented.
        groups_present = {t.topology_group for t in BG.NVIDIA_TOPOLOGIES.values()}
        self.assertEqual(groups_present, {1, 2, 3, 4, 5, 6})

        # P0-07: verify exact model geometries against manifests/ledgers.
        self.assertEqual(BG.MODEL_CEILING_PROFILES["ik2"].n_hidden, 2304)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["nemochonk"].n_hidden, 3072)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["glm53"].n_hidden, 4096)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["hy4"].n_layers, 42)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["hy4"].n_hidden, 3072)

        # P2-02: verify display names are sourced from models/<id>/manifest.json.
        for mid in BG.LAUNCH_MODELS:
            mpath = REPO_ROOT / "models" / mid / "manifest.json"
            if mpath.is_file():
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                expected_name = BG.get_manifest_display_name(mid)
                self.assertEqual(BG.MODEL_CEILING_PROFILES[mid].display_name, expected_name)
                if mid != "ik2":
                    self.assertEqual(expected_name, mdata["display_name"])

        t5060 = BG.resolve_topology("1x_rtx5060ti")
        t2x = BG.resolve_topology("2x_rtx5060ti")
        t4x = BG.resolve_topology("4x_rtx5060ti")
        t8x = BG.resolve_topology("8x_rtx5060ti")
        t9gpu = BG.resolve_topology("9gpu_1x3090_8x5060ti")

        # P0-06: changing prompt_tokens MUST NOT alter decode ceiling tg128_ceiling_tps.
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_p512 = BG.compute_hardware_ceiling(t5060, prof, prompt_tokens=512, decode_prompt_tokens=128, decode_gen_tokens=128, kv_format="q8")
        c_p32k = BG.compute_hardware_ceiling(t5060, prof, prompt_tokens=32768, decode_prompt_tokens=128, decode_gen_tokens=128, kv_format="q8")
        self.assertEqual(c_p512.tg128_ceiling_tps, c_p32k.tg128_ceiling_tps)
        self.assertEqual(c_p512.kv_read_bytes_per_tok, c_p32k.kv_read_bytes_per_tok)
        self.assertGreater(c_p32k.prefill_kv_bytes_per_tok, c_p512.prefill_kv_bytes_per_tok)

        # P0-07: changing --kv precision MUST change KV byte cost and decode ceiling.
        c_f16 = BG.compute_hardware_ceiling(t5060, prof, prompt_tokens=512, decode_prompt_tokens=2048, decode_gen_tokens=128, kv_format="f16")
        c_fp4 = BG.compute_hardware_ceiling(t5060, prof, prompt_tokens=512, decode_prompt_tokens=2048, decode_gen_tokens=128, kv_format="mla_fp4")
        self.assertGreater(c_f16.kv_read_bytes_per_tok, c_fp4.kv_read_bytes_per_tok)
        self.assertLess(c_f16.tg128_ceiling_tps, c_fp4.tg128_ceiling_tps)

        # P0-07: quant hint / file metadata scales weight byte cost.
        p_q8 = BG.derive_model_ceiling_profile_from_file("qwen4moe", Path("nonexistent-Q8_0.gguf"), kv_format="q8")
        p_q4 = BG.derive_model_ceiling_profile_from_file("qwen4moe", Path("nonexistent-Q4_0.gguf"), kv_format="q8")
        self.assertGreater(p_q8.active_weight_bytes, p_q4.active_weight_bytes)

        # Verify monotonic decode ceiling scaling from 1x -> 2x -> 4x -> 8x -> 9-GPU.
        prof_ds4 = BG.MODEL_CEILING_PROFILES["ds4"]
        c1 = BG.compute_hardware_ceiling(t5060, prof_ds4)
        c2 = BG.compute_hardware_ceiling(t2x, prof_ds4)
        c4 = BG.compute_hardware_ceiling(t4x, prof_ds4)
        c8 = BG.compute_hardware_ceiling(t8x, prof_ds4)
        c9 = BG.compute_hardware_ceiling(t9gpu, prof_ds4)
        self.assertLess(c1.tg128_ceiling_tps, c2.tg128_ceiling_tps)
        self.assertLess(c2.tg128_ceiling_tps, c4.tg128_ceiling_tps)
        self.assertLess(c4.tg128_ceiling_tps, c8.tg128_ceiling_tps)
        self.assertLess(c8.tg128_ceiling_tps, c9.tg128_ceiling_tps)

    def test_prefill_and_decode_both_gated_and_nan_nonpositive_targets_rejected(self) -> None:
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["ds4"]
        c1 = BG.compute_hardware_ceiling(t5060, prof)
        cmd = BG.build_maya_core_serve_cmd("maya-core", "ds4.gguf", backend="cuda", gpus=t5060.default_gpus, kv=prof.default_kv)
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))

        # P0-03: 1% prefill + 81% decode MUST FAIL!
        e_bad_prefill = BG.evaluate_ceiling_entry(
            "ds4",
            t5060,
            cmd,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.01,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.81,
            ceiling=c1,
            repeatable_parity=parity_ok,
            target_ceiling_pct=80.0,
        )
        self.assertFalse(e_bad_prefill.passed)
        self.assertTrue(any("p512 ceiling" in f for f in e_bad_prefill.failures))
        self.assertFalse(e_bad_prefill.to_dict()["ceiling_pct"]["meets_target"])

        # P0-03: unrounded 79.999% MUST FAIL even though round(79.999, 2) == 80.0.
        e_sub80 = BG.evaluate_ceiling_entry(
            "ds4",
            t5060,
            cmd,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.85,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.79999,
            ceiling=c1,
            repeatable_parity=parity_ok,
            target_ceiling_pct=80.0,
        )
        self.assertFalse(e_sub80.passed)

        # Inclusive >= 80.0% on BOTH passes.
        e_exact = BG.evaluate_ceiling_entry(
            "ds4",
            t5060,
            cmd,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.80,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.80,
            ceiling=c1,
            repeatable_parity=parity_ok,
            target_ceiling_pct=80.0,
        )
        self.assertTrue(e_exact.passed)
        self.assertTrue(e_exact.to_dict()["ceiling_pct"]["meets_target"])

        # P0-04: nan, inf, <= 0, None, bool, and < 80.0 (release mode) MUST be rejected.
        for bad_target in (float("nan"), float("inf"), float("-inf"), 0.0, -10.0, 50.0, None, True):
            with self.assertRaises(ValueError, msg=f"bad target {bad_target!r} must raise ValueError"):
                BG.evaluate_ceiling_entry(
                    "ds4",
                    t5060,
                    cmd,
                    delivered_p512_tps=c1.p512_ceiling_tps * 0.85,
                    delivered_tg128_tps=c1.tg128_ceiling_tps * 0.85,
                    ceiling=c1,
                    repeatable_parity=parity_ok,
                    target_ceiling_pct=bad_target,  # type: ignore[arg-type]
                )

        # CLI must exit 2 on --target-ceiling-pct nan / 0 / 50.
        for bad_str in ("nan", "inf", "0", "-5", "50"):
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = BG.main(["--ceiling-dry-run", "--target-ceiling-pct", bad_str])
            self.assertEqual(rc, 2, f"CLI --target-ceiling-pct {bad_str} must return 2")

        # P1-03 & P1-06: match kv_format so KV mismatch never masks zero-divisor error; assert exact message!
        zero_ceil = BG.HardwareCeiling(
            topology_id=t5060.topology_id,
            model_id="ds4",
            p512_ceiling_tps=0.0,
            tg128_ceiling_tps=100.0,
            active_weight_bytes=1000,
            kv_read_bytes_per_tok=100,
            effective_vram_bw_gbps=448.0,
            effective_fp16_tflops=95.0,
            comm_overhead_us_per_tok=0.0,
            kv_format=prof.default_kv,
        )
        with self.assertRaisesRegex(ValueError, "ceiling divisors"):
            BG.evaluate_ceiling_entry(
                "ds4",
                t5060,
                cmd,
                delivered_p512_tps=100.0,
                delivered_tg128_tps=100.0,
                ceiling=zero_ceil,
                repeatable_parity=parity_ok,
            )

        e_none = BG.evaluate_ceiling_entry(
            "ds4",
            t5060,
            cmd,
            delivered_p512_tps=None,  # type: ignore[arg-type]
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.85,
            ceiling=c1,
            repeatable_parity=parity_ok,
        )
        self.assertFalse(e_none.passed)

        e_90 = BG.evaluate_ceiling_entry(
            "ds4",
            t5060,
            cmd,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.95,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.95,
            ceiling=c1,
            repeatable_parity=parity_ok,
            target_ceiling_pct=90.0,
        )
        with self.assertRaises(ValueError):
            BG.build_ceiling_report([e_exact, e_90], target_ceiling_pct=80.0)

    def test_require_all_models_enforced_on_ceiling_branch(self) -> None:
        # P0-05: --require-all-models must fail when any of the 6 launch models is omitted.
        rep = BG.run_6topo_ceiling_dry_run(models=("qwen4moe",), topology_ids=("1x_rtx5060ti",), require_all_models=True)
        self.assertFalse(rep.passed)
        self.assertEqual(len(rep.missing_models), 5)

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = BG.main(
                [
                    "--ceiling-dry-run",
                    "--models",
                    "qwen4moe,ds4",
                    "--topologies",
                    "1x_rtx5060ti",
                    "--require-all-models",
                    "--json",
                ]
            )
        self.assertEqual(rc, 1)
        payload = json.loads(out_buf.getvalue())
        self.assertFalse(payload["passed"])
        self.assertEqual(set(payload["missing_models"]), {"ik2", "nemochonk", "glm53", "hy4"})

    def test_recall_2334_duplicate_probe_wrong_answer_and_clamping_rejection(self) -> None:
        # P0-01: duplicate probes MUST be rejected.
        probes = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        self.assertEqual(len(probes), 10)
        self.assertEqual(len({p["needle_position"] for p in probes}), 10)
        for p in probes:
            self.assertGreaterEqual(p["needle_position"], int(468000 * 0.90))

        dup_case = BG.Recall2334Case(
            probe_index=probes[0]["probe_index"],
            context_tokens=probes[0]["context_tokens"],
            needle_position=probes[0]["needle_position"],
            expected_tokens=probes[0]["expected_tokens"],
            actual_tokens=probes[0]["expected_tokens"],
            matched=True,
            latency_ms=41.2,
        )
        with self.assertRaises(ValueError):
            BG.evaluate_recall_2334([dup_case] * 10, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="mla_fp4")

        # Duplicate needle_position with distinct probe_index MUST also be rejected.
        dup_pos_cases = [
            BG.Recall2334Case(
                probe_index=i,
                context_tokens=468000,
                needle_position=probes[0]["needle_position"],
                expected_tokens=probes[i]["expected_tokens"],
                actual_tokens=probes[i]["expected_tokens"],
                matched=True,
                latency_ms=41.2,
            )
            for i in range(10)
        ]
        with self.assertRaises(ValueError):
            BG.evaluate_recall_2334(dup_pos_cases, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="mla_fp4")

        # P0-01 + P0-02 live recall tests against cross-platform [sys.executable, script] mock engine.
        with tempfile.TemporaryDirectory(prefix="maya-v2-recall-live-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            # P0-02: non-smoke recall on topology with supports_recall_2334=False MUST fail.
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    max_context=468032,
                    run_recall_2334=True,
                    recall_context=468000,
                    smoke_mode=False,
                )

            # P0-02: insufficient max_context headroom (< recall_context + 12) MUST fail (no silent clamping!).
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    max_context=468000,  # needs >= 468012
                    run_recall_2334=True,
                    recall_context=468000,
                    smoke_mode=False,
                )

            # P0-01: supplying only 1 probe in release mode MUST be rejected (must be 10/10, never 1/1 PASS!).
            one_probe = BG.build_recall_2334_probes(context_tokens=468000, num_probes=1)
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    max_context=468032,
                    run_recall_2334=True,
                    recall_context=468000,
                    recall_probes=one_probe,
                    smoke_mode=False,
                )

            # P0-02: supplied prompt_ids with corrupted key/answer slice MUST be rejected.
            bad_probes = BG.build_recall_2334_probes(context_tokens=512, num_probes=10)
            bad_prompt = BG.build_recall_2334_prompt(bad_probes[0])
            bad_prompt[bad_probes[0]["needle_position"]] = 999  # corrupt key slice
            bad_probes[0]["prompt_ids"] = bad_prompt
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    max_context=2048,
                    run_recall_2334=True,
                    recall_context=512,
                    recall_probes=bad_probes,
                    smoke_mode=True,
                )

            # P0-01: two identical WRONG outputs (fast == repeatable != ground truth) MUST FAIL 0/10!
            rep_wrong = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                max_context=2048,
                run_recall_2334=True,
                recall_context=512,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_KV_RETRIEVE": "0"},
            )
            self.assertFalse(rep_wrong.passed)
            self.assertEqual(rep_wrong.entries[0].recall_2334.verdict, "0/10 FAIL")
            self.assertEqual(rep_wrong.entries[0].recall_2334.context_tokens, 512)

            # P0-01: fast passes ground truth, repeatable fails -> MUST FAIL 0/10!
            rep_rep_wrong = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                max_context=2048,
                run_recall_2334=True,
                recall_context=512,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_KV_RETRIEVE": "1", "MOCK_KV_RETRIEVE_REP": "0"},
            )
            self.assertFalse(rep_rep_wrong.passed)
            self.assertEqual(rep_rep_wrong.entries[0].recall_2334.verdict, "0/10 FAIL")

            # P1-06: 9/10 recall failure (1 probe wrong) MUST FAIL both in live mock and dry-run!
            rep_9of10 = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                max_context=2048,
                run_recall_2334=True,
                recall_context=512,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_KV_RETRIEVE": "1", "MOCK_KV_FAIL_PROBE": "9"},
            )
            self.assertFalse(rep_9of10.passed)
            self.assertEqual(rep_9of10.entries[0].recall_2334.verdict, "9/10 FAIL")

            dry_9of10 = BG.run_6topo_ceiling_dry_run(
                models=("qwen4moe",),
                topology_ids=("2x_rtx5060ti",),
                inject_recall_failures=1,
            )
            self.assertFalse(dry_9of10.passed)
            self.assertEqual(dry_9of10.entries[0].recall_2334.verdict, "9/10 FAIL")

            # P0-02: recall process's OWN READY context < input + outputs + 8 MUST fail
            # even if the fast tg128 session reported plenty of READY context!
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    max_context=2048,
                    run_recall_2334=True,
                    recall_context=512,
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_KV_RETRIEVE": "1", "MOCK_READY_CTX_FAST": "2048", "MOCK_READY_CTX_REP": "516"},
                )

            # When both fast and repeatable retrieve the planted needle at exact planned offset, 10/10 PASS!
            rep_right = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                max_context=2048,
                run_recall_2334=True,
                recall_context=512,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_KV_RETRIEVE": "1"},
            )
            self.assertTrue(rep_right.passed)
            self.assertEqual(rep_right.entries[0].recall_2334.verdict, "10/10 PASS")
            self.assertEqual(rep_right.entries[0].recall_2334.context_tokens, 512)
            # P0-02: Markdown MUST NOT label a 512-token smoke row as 468K!
            md_smoke = BG.format_ceiling_markdown_report(rep_right)
            self.assertNotIn("#2334 468K", md_smoke)
            self.assertNotIn("468K", md_smoke)
            self.assertIn("512 tok", md_smoke)

    def test_live_gpus_default_and_info_vram_validation(self) -> None:
        # P0-08: _build_live_parser() defaults --gpus to None (using topology default_gpus).
        ns = _build_live_parser().parse_args(
            ["--live", "--binary", "./maya-core", "--model", "m.gguf", "--topology", "2x_rtx5060ti"]
        )
        self.assertIsNone(ns.gpus)

        with tempfile.TemporaryDirectory(prefix="maya-v2-hwval-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            # Mismatched --gpus count vs topology (1 GPU passed for 2x_rtx5060ti) MUST fail.
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    gpus="0",
                    smoke_mode=True,
                )

            # P0-08: CPU backend against GPU topology ceiling MUST be rejected.
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    backend="cpu",
                    smoke_mode=True,
                )

            # P0-08: Native local dev=0..N-1 indices MUST map cleanly to requested physical GPUs (e.g. --gpus 2 and --gpus 2,3)
            # and corroborate card identity against host_gpus!
            rep_gpu2 = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                gpus="2",
                smoke_mode=True,
                host_gpus=_mock_host_5060((2,)),
                env={"MOCK_VRAM_DEVS": "0"},
            )
            self.assertTrue(rep_gpu2.passed)
            self.assertTrue(rep_gpu2.entries[0].vram_verified)
            self.assertEqual(rep_gpu2.entries[0].vram_source, "serve_vram+host_probe")

            rep_gpu23 = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="2x_rtx5060ti",
                gpus="2,3",
                smoke_mode=True,
                host_gpus=_mock_host_5060((2, 3)),
                env={"MOCK_VRAM_DEVS": "0,1"},
            )
            self.assertTrue(rep_gpu23.passed)
            self.assertTrue(rep_gpu23.entries[0].vram_verified)
            self.assertEqual(rep_gpu23.entries[0].vram_source, "serve_vram+host_probe")

            # Wrong loaded model in INFO (engine reports ds4 when qwen4moe expected) MUST fail.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_ENGINE_KIND": "ds4", "MOCK_ARCH": "deepseek41"},
                )

            # P0-08: 78-layer out-of-scope variant (arch=glm-dsa or layers=78) MUST NOT map into 45L glm53 launch family.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="glm53",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_ENGINE_KIND": "glm53", "MOCK_ARCH": "glm-dsa"},
                )
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="glm53",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_ENGINE_KIND": "glm53", "MOCK_ARCH": "glm5-next", "MOCK_INFO_LAYERS": "78"},
                )

            # P0-08: Effective INFO kv mismatch (requested q8, engine fell back to f16) MUST fail.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    kv="q8",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_INFO_KV": "f16"},
                )

            # P0-08: Wrong VRAM capacity (16 GB card claiming to be 24 GB RTX 3090) MUST fail.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx3090",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_VRAM_TOTALS": "16682713088"},
                )

            # Wrong VRAM device IDs (engine reports dev=1 when --gpus 0 expected) MUST fail.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_VRAM_DEVS": "1"},
                )

            # Wrong VRAM GPU count (engine reports 1 VRAM line for 2x_rtx5060ti) MUST fail.
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0, 1)),
                    env={"MOCK_VRAM_DEVS": "0"},
                )

    def test_dry_run_contradictions_fixed_and_rejected(self) -> None:
        # P1-04: dry-run with enable_draft=False has --drafting off and 0 accepted/offered.
        rep_off = BG.run_6topo_ceiling_dry_run(enable_draft=False)
        self.assertTrue(rep_off.passed)
        for e in rep_off.entries:
            self.assertIn("--drafting", e.serve_cmd)
            self.assertEqual(e.drafts_accepted, 0)
            self.assertEqual(e.drafts_offered, 0)
            self.assertFalse(e.draft_enabled)

        # Dry-run with enable_draft=True has consistent drafter flags and >= 468012 ctx on all 468K recall entries.
        rep_on = BG.run_6topo_ceiling_dry_run(enable_draft=True)
        self.assertTrue(rep_on.passed)
        for e in rep_on.entries:
            self.assertTrue(e.draft_enabled)
            self.assertGreater(e.drafts_accepted, 0)
            # Never --drafting off when draft_enabled is True without external drafter.
            if "--drafting" in e.serve_cmd:
                idx = e.serve_cmd.index("--drafting")
                self.assertNotEqual(e.serve_cmd[idx + 1], "off")
            if e.recall_2334.enabled:
                ctx_idx = e.serve_cmd.index("--max-context")
                self.assertGreaterEqual(int(e.serve_cmd[ctx_idx + 1]), 468012)

        # Contradictory entry (--drafting off + non-zero accepted drafts) MUST fail evaluation.
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c1 = BG.compute_hardware_ceiling(t5060, prof)
        cmd_off = BG.build_maya_core_serve_cmd("maya-core", "qwen4moe.gguf", gpus=(0,), drafting="off", max_context=2048)
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        e_contra_draft = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_off,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.90,
            ceiling=c1,
            repeatable_parity=parity_ok,
            draft_enabled=True,
            draft_mode="mtp",
            drafts_accepted=10,
            drafts_offered=12,
        )
        self.assertFalse(e_contra_draft.passed)
        self.assertTrue(any("contradictory draft" in f for f in e_contra_draft.failures))

        # Contradictory 468K recall on 2048 max-context MUST fail evaluation.
        t2x = BG.resolve_topology("2x_rtx5060ti")
        c2x = BG.compute_hardware_ceiling(t2x, prof)
        cmd_off_2x = BG.build_maya_core_serve_cmd("maya-core", "qwen4moe.gguf", gpus=(0, 1), drafting="off", max_context=2048)
        probes = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        fplan_468k, cases = _make_frozen_recall_cases(
            probes,
            model_id="qwen4moe",
            topology_id=t2x.topology_id,
            context_tokens=468000,
            recall_origin="dry_run",
        )
        v_468k = BG.evaluate_recall_2334(
            cases,
            topology_id=t2x.topology_id,
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_468k,
            release_evidence=True,
            recall_origin="dry_run",
            model_id="qwen4moe",
        )
        e_contra_ctx = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_off_2x,
            delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
            ceiling=c2x,
            repeatable_parity=parity_ok,
            recall_2334=v_468k,
        )
        self.assertFalse(e_contra_ctx.passed)
        self.assertTrue(any("contradictory #2334 recall context" in f for f in e_contra_ctx.failures))

    def test_all_6_in_scope_models_and_out_of_scope_rejection(self) -> None:
        self.assertEqual(set(BG.MODEL_CEILING_PROFILES.keys()), set(BG.LAUNCH_MODELS))
        for oos in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"):
            with self.assertRaises(ValueError):
                BG.normalize_launch_model(oos)

    def test_repeatable_128_exact_parity_pass_and_fail_closed(self) -> None:
        seq = [i * 3 + 5 for i in range(128)]
        v_ok = BG.evaluate_repeatable_parity(seq, list(seq), expected_tokens=128)
        self.assertTrue(v_ok.exact)
        self.assertEqual(v_ok.matched_tokens, 128)
        self.assertIsNone(v_ok.first_mismatch_index)
        self.assertEqual(v_ok.status, "128/128 EXACT")

        bad_seq = list(seq)
        bad_seq[127] += 1
        v_bad = BG.evaluate_repeatable_parity(seq, bad_seq, expected_tokens=128)
        self.assertFalse(v_bad.exact)
        self.assertEqual(v_bad.first_mismatch_index, 127)
        self.assertIn("MISMATCH", v_bad.status)

        v_short = BG.evaluate_repeatable_parity(seq[:64], seq[:64], expected_tokens=128)
        self.assertFalse(v_short.exact)
        self.assertIn("SHORT", v_short.status)

        # P0-06: exact equality (== 128, not >= 128) MUST reject longer matching sequences.
        long_seq = [i * 3 + 5 for i in range(200)]
        v_long = BG.evaluate_repeatable_parity(long_seq, list(long_seq), expected_tokens=128)
        self.assertFalse(v_long.exact)
        self.assertIn("LENGTH_MISMATCH", v_long.status)

    def test_authentic_module_transcript_zero_vram_and_host_probe(self) -> None:
        # R2-P0-01: module_backend.cpp sets INFO gpus=N and emits zero VRAM rows.
        with tempfile.TemporaryDirectory(prefix="maya-v2-mod-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "ds4-tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            mod_env = {
                "MOCK_ENGINE_KIND": "ds4",
                "MOCK_ARCH": "deepseek41",
                "MOCK_EMIT_VRAM": "0",
                "MOCK_INFO_KV": "mla_fp4",
            }
            valid_host_gpus = [
                {"runtime_index": 0, "pci": "0000:5e:00.0", "total_bytes": 16311 * 1024 * 1024, "name": "RTX 5060 Ti"},
                {"runtime_index": 1, "pci": "0000:60:00.0", "total_bytes": 16311 * 1024 * 1024, "name": "RTX 5060 Ti"},
            ]
            # P0-08: host-only module slot WITHOUT common PCI/UUID in INFO MUST NOT verify by ordinal alone!
            rep_uncorr_mod = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ds4",
                topology_id="2x_rtx5060ti",
                kv="mla_fp4",
                smoke_mode=True,
                env=mod_env,
                host_gpus=valid_host_gpus,
            )
            self.assertTrue(rep_uncorr_mod.passed)
            self.assertFalse(rep_uncorr_mod.entries[0].vram_verified)
            self.assertEqual(rep_uncorr_mod.entries[0].vram_source, "host_probe_uncorroborated")

            # WITH matching common PCI bus IDs in INFO, module host probe corroborates cleanly!
            rep_probed = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ds4",
                topology_id="2x_rtx5060ti",
                kv="mla_fp4",
                smoke_mode=True,
                env={**mod_env, "MOCK_INFO_EXTRA": "device_pcis=0000:5e:00.0,0000:60:00.0"},
                host_gpus=valid_host_gpus,
            )
            self.assertTrue(rep_probed.passed)
            self.assertTrue(rep_probed.entries[0].vram_verified)
            self.assertEqual(rep_probed.entries[0].vram_source, "host_probe")

            # Without host probe, valid multi-GPU module transcript passes with explicit vram_verified=False.
            rep_unprobed = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ds4",
                topology_id="2x_rtx5060ti",
                kv="mla_fp4",
                smoke_mode=True,
                env=mod_env,
                probe_host_on_empty_vram=False,
            )
            self.assertTrue(rep_unprobed.passed)
            self.assertFalse(rep_unprobed.entries[0].vram_verified)
            self.assertEqual(rep_unprobed.entries[0].vram_source, "module_no_vram")
            js = rep_unprobed.to_dict()
            self.assertFalse(js["entries"][0]["hardware_verification"]["vram_verified"])
            self.assertEqual(js["entries"][0]["hardware_verification"]["vram_source"], "module_no_vram")

            # Host probe capacity mismatch (2x 24GB claiming 2x 16GB) MUST still fail!
            bad_host_gpus = [
                {"runtime_index": 0, "pci": "0000:3b:00.0", "total_bytes": 24576 * 1024 * 1024, "name": "RTX 3090"},
                {"runtime_index": 1, "pci": "0000:3c:00.0", "total_bytes": 24576 * 1024 * 1024, "name": "RTX 3090"},
            ]
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="ds4",
                    topology_id="2x_rtx5060ti",
                    kv="mla_fp4",
                    smoke_mode=True,
                    env=mod_env,
                    host_gpus=bad_host_gpus,
                )

            # Native qwen4moe emitting zero VRAM rows MUST still fail closed!
            with self.assertRaises(RuntimeError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    kv="q8",
                    smoke_mode=True,
                    env={"MOCK_EMIT_VRAM": "0"},
                    probe_host_on_empty_vram=False,
                )

    def test_cold_expert_hits_vs_prompt_reuse_and_protocol_hardening(self) -> None:
        # R2-P0-02: cold request with reused=0 and valid expert-cache hits (0 <= hits <= lookups) MUST PASS.
        transcript_expert_hits = [
            "INFO engine=0.1.0-test engine_kind=qwen4moe arch=qwen4exp context=4096 kv=q8 backend=cuda eos=556,558\n",
            "READY 4096 stop pause\n",
            "T 42\n",
            "T 43\n",
            "T 44\n",
            "T 45\n",
            "DONE 4 512 20.0 50.0 length 0 0 0 64 128\n",
        ]
        _, _, _, res_hits = BG.parse_serve_transcript(transcript_expert_hits)
        BG.validate_serve_protocol_result(res_hits[0], expected_prompt_tokens=512, expected_max_new=4, expect_cold=True)
        self.assertEqual(res_hits[0].reused, 0)
        self.assertEqual(res_hits[0].cache_hits, 64)
        self.assertEqual(res_hits[0].cache_lookups, 128)

        # R2-P0-02: cold request with prompt-cache reuse (reused > 0) MUST FAIL.
        transcript_prompt_reuse = [
            "INFO engine=0.1.0-test engine_kind=qwen4moe arch=qwen4exp context=4096 kv=q8 backend=cuda eos=556,558\n",
            "READY 4096 stop pause\n",
            "T 42\n",
            "T 43\n",
            "T 44\n",
            "T 45\n",
            "DONE 4 512 20.0 50.0 length 0 0 64 0 0\n",
        ]
        _, _, _, res_reuse = BG.parse_serve_transcript(transcript_prompt_reuse)
        with self.assertRaises(RuntimeError) as ctx_reuse:
            BG.validate_serve_protocol_result(
                res_reuse[0], expected_prompt_tokens=512, expected_max_new=4, expect_cold=True, request_index=1
            )
        self.assertIn("request #1:", str(ctx_reuse.exception))

        # R2-P0-02 & P0-09: invalid expert-cache counters (hits > lookups, negative lookups) MUST FAIL.
        for bad_done in (
            "DONE 4 512 20.0 50.0 length 0 0 0 10 5\n",
            "DONE 4 512 20.0 50.0 length 0 0 0 -1 5\n",
            "DONE 4 512 20.0 50.0 length 0 0 0 0 -1\n",
        ):
            _, _, _, r = BG.parse_serve_transcript(["READY 4096 stop pause\n", "T 1\n", "T 2\n", "T 3\n", "T 4\n", bad_done])
            with self.assertRaises(RuntimeError, msg=f"bad expert counters {bad_done!r} must fail"):
                BG.validate_serve_protocol_result(r[0], expected_prompt_tokens=512, expected_max_new=4, expect_cold=True)

        # P0-09: negative reused (-512 must NOT inflate read tokens!) MUST yield 0 prefill_tps and FAIL.
        _, _, _, r_neg_reused = BG.parse_serve_transcript(
            ["READY 4096 stop pause\n", "T 1\n", "T 2\n", "T 3\n", "T 4\n", "DONE 4 512 20.0 50.0 length 0 0 -512 0 0\n"]
        )
        self.assertEqual(r_neg_reused[0].prefill_tps, 0.0)
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(r_neg_reused[0], expected_prompt_tokens=512, expected_max_new=4)

        # P0-09: zero prompt_ms must NOT inherit prior PP rate!
        _, _, _, r_zero_pms = BG.parse_serve_transcript(
            [
                "READY 4096 stop pause\n",
                "PP 512 512 10.0 51200.0 0\n",
                "T 1\n",
                "T 2\n",
                "DONE 2 512 0.0 20.0 length 0 0 0 0 0\n",
            ]
        )
        self.assertEqual(r_zero_pms[0].prefill_tps, 0.0)
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(r_zero_pms[0], expected_prompt_tokens=512, expected_max_new=2)

        # P0-09: finish='stop' final token must be in end set.
        _, _, _, r_stop_ok = BG.parse_serve_transcript(
            [
                "INFO engine=0.1.0-test engine_kind=qwen4moe arch=qwen4exp eos=556,558\n",
                "READY 4096 stop pause\n",
                "T 42\n",
                "T 558\n",
                "DONE 2 512 20.0 25.0 stop 0 0 0 0 0\n",
            ]
        )
        BG.validate_serve_protocol_result(r_stop_ok[0], expected_prompt_tokens=512, expected_max_new=4)

        _, _, _, r_stop_bad = BG.parse_serve_transcript(
            [
                "INFO engine=0.1.0-test engine_kind=qwen4moe arch=qwen4exp eos=556,558\n",
                "READY 4096 stop pause\n",
                "T 42\n",
                "T 99\n",
                "DONE 2 512 20.0 25.0 stop 0 0 0 0 0\n",
            ]
        )
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(r_stop_bad[0], expected_prompt_tokens=512, expected_max_new=4)

        # P0-09: inconsistent DP vs DONE and impossible draft counts (accepted > generated) MUST FAIL.
        _, _, _, r_dp_bad = BG.parse_serve_transcript(
            [
                "READY 4096 stop pause\n",
                "T 1\n",
                "T 2\n",
                "T 3\n",
                "T 4\n",
                "DP kept=2 offered=4 ds_kept=2 ds_offered=4 lk_kept=0 lk_offered=0 rounds=1\n",
                "DONE 4 512 20.0 50.0 length 3 4 0 0 0\n",
            ]
        )
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(r_dp_bad[0], expected_prompt_tokens=512, expected_max_new=4)

        _, _, _, r_draft_imp = BG.parse_serve_transcript(
            ["READY 4096 stop pause\n", "T 1\n", "T 2\n", "DONE 2 512 20.0 25.0 length 3 4 0 0 0\n"]
        )
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(r_draft_imp[0], expected_prompt_tokens=512, expected_max_new=2)

        # P0-09: multi-request interleaved rid matching on T and DONE.
        multi_tx = [
            "READY 4096 stop pause multi=2\n",
            "T 1 101\n",
            "T 2 201\n",
            "T 1 102\n",
            "T 2 202\n",
            "DONE 2 2 16 10.0 20.0 length 0 0 0 0 0\n",
            "DONE 1 2 16 10.0 20.0 length 0 0 0 0 0\n",
        ]
        _, _, _, multi_res = BG.parse_serve_transcript(multi_tx)
        self.assertEqual(len(multi_res), 2)
        self.assertEqual(multi_res[0].rid, 2)
        self.assertEqual(multi_res[0].tokens, (201, 202))
        self.assertEqual(multi_res[1].rid, 1)
        self.assertEqual(multi_res[1].tokens, (101, 102))
        with self.assertRaises(RuntimeError):
            BG.validate_serve_protocol_result(multi_res[0], expected_prompt_tokens=16, expected_max_new=2, expected_rid=1)

    def test_p0_06_standard_live_lengths_and_custom_smoke_labels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-p006-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            # Non-smoke live with non-standard lengths MUST be rejected.
            with self.assertRaises(ValueError):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    p512_tokens=64,
                    tg128_prompt_tokens=32,
                    tg128_gen_tokens=16,
                    smoke_mode=False,
                )

            # Smoke live with short lengths uses custom labels (p64 / p32_tg16), NOT p512 / tg128!
            rep_short = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                p512_tokens=64,
                tg128_prompt_tokens=32,
                tg128_gen_tokens=16,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_EXPERT_HITS": "48", "MOCK_EXPERT_LOOKUPS": "64"},
            )
            self.assertTrue(rep_short.passed)
            js_entry = rep_short.to_dict()["entries"][0]
            self.assertEqual(js_entry["delivered"]["prefill_label"], "p64")
            self.assertEqual(js_entry["delivered"]["decode_label"], "p32_tg16")
            self.assertIn("p64_tps", js_entry["delivered"])
            self.assertIn("p32_tg16_tps", js_entry["delivered"])
            self.assertNotIn("p512_tps", js_entry["delivered"])
            self.assertNotIn("tg128_tps", js_entry["delivered"])
            md = BG.format_ceiling_markdown_report(rep_short)
            self.assertIn("`p64`", md)
            self.assertIn("`p32_tg16`", md)
            self.assertNotIn("p512 (tok/s)", md)

    def test_p0_07_gguf_header_shards_sidecars_ik2_pooled_q8_swa_avg_and_calibration(self) -> None:
        # 1. Exact pooled Q8 keys for qwen4moe: 1122 B/layer (1056 * 34/32), NOT 1088 B/layer.
        p_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        self.assertAlmostEqual(p_q4.kv_layer_bytes_per_tok("q8"), 1122.0, places=4)
        self.assertEqual(p_q4.kv_bytes_per_tok, 11220)

        # 2. Exact per-position SWA average: P=1024, W=512 -> 384.25 (NOT 512).
        self.assertAlmostEqual(BG._mean_attended_positions(1, 1024, window=512), 384.25, places=6)
        p_hy4 = BG.MODEL_CEILING_PROFILES["hy4"]
        # hy4 has 12 full + 30 SWA (W=512), q8 -> idx_i8_row_bytes(576) = 580 B/layer.
        expected_hy4_p1024_kv = (12 * 580.0 * 512.5) + (30 * 580.0 * 384.25)
        self.assertAlmostEqual(p_hy4.kv_bytes_for_range(1, 1024, "q8"), expected_hy4_p1024_kv, places=4)

        # 3. ik2 uses 48 executed visits (8 full + 40 SWA w=1024); heuristic ring comm stays informational ONLY!
        p_ik2 = BG.MODEL_CEILING_PROFILES["ik2"]
        self.assertEqual(p_ik2.n_layers, 24)
        self.assertEqual(p_ik2.executed_layers, 48)
        self.assertEqual(p_ik2.n_attn_layers, 8)
        self.assertEqual(p_ik2.n_swa_layers, 40)
        self.assertEqual(p_ik2.kv_bytes_per_tok, 8 * 2048 * 2)  # 32 KB/tok in FP16
        t2x = BG.resolve_topology("2x_rtx5060ti")
        c_ik2_2x = BG.compute_hardware_ceiling(t2x, p_ik2)
        # Heuristic ring comm is informational ONLY and kept strictly OUT of graded tg128_ceiling_tps!
        self.assertGreater(c_ik2_2x.comm_overhead_us_per_tok, 144.0)
        pure_decode_tps = (c_ik2_2x.effective_vram_bw_gbps * 1.0e9) / float(
            c_ik2_2x.active_weight_bytes + c_ik2_2x.kv_read_bytes_per_tok
        )
        self.assertAlmostEqual(c_ik2_2x.tg128_ceiling_tps, pure_decode_tps, places=4)
        self.assertGreater(c_ik2_2x.tg128_ceiling_tps, c_ik2_2x.informational_ring_decode_tps)
        self.assertGreater(c_ik2_2x.p512_ceiling_tps, c_ik2_2x.informational_tile64_prefill_tps)

        # 4. Actual KV storage mapping for module backends (q4_main.cpp:1962 + GpuStore::parse_format).
        self.assertEqual(BG.effective_kv_storage_format("seal4", model_id="nemochonk"), "mla_fp4")
        self.assertEqual(BG.effective_kv_storage_format("kvarn6", model_id="ds4"), "fp8")
        self.assertEqual(BG.effective_kv_storage_format("k8v4", model_id="ds4", repeatable=False), "q8")
        self.assertEqual(BG.effective_kv_storage_format("k8v4", model_id="ds4", repeatable=True), "q8")
        self.assertEqual(BG.effective_kv_storage_format("k8v4", model_id="qwen4moe"), "k8v4")

        # 5. Measured D2D calibration (835 / 386-390 GB/s) is now the default graded basis; spec-sheet is informational unless explicitly selected!
        t3090 = BG.resolve_topology("1x_rtx3090")
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_3090 = BG.compute_hardware_ceiling(t3090, p_q4)
        c_5060 = BG.compute_hardware_ceiling(t5060, p_q4)
        self.assertEqual(c_3090.bw_basis, "measured_calibration")
        self.assertEqual(c_3090.effective_vram_bw_gbps, 835.0)
        self.assertEqual(c_3090.spec_vram_bw_gbps, 936.0)
        self.assertEqual(c_3090.measured_vram_bw_gbps, 835.0)
        self.assertEqual(c_5060.effective_vram_bw_gbps, 388.0)
        self.assertEqual(c_5060.spec_vram_bw_gbps, 448.0)
        self.assertEqual(c_5060.measured_vram_bw_gbps, 388.0)
        self.assertEqual(t5060.devices[0].measured_d2d_bw_range_gbps, (386.0, 390.0))
        d_5060 = c_5060.to_dict()
        self.assertEqual(d_5060["bw_basis"], "measured_calibration")
        self.assertEqual(d_5060["measured_calibration"]["effective_vram_bw_gbps"], 388.0)
        self.assertLess(d_5060["measured_calibration"]["tg128_tps"], d_5060["spec_sheet"]["tg128_tps"])
        c_5060_spec = BG.compute_hardware_ceiling(t5060, p_q4, bw_basis="spec_sheet")
        self.assertEqual(c_5060_spec.bw_basis, "spec_sheet")
        self.assertEqual(c_5060_spec.effective_vram_bw_gbps, 448.0)

        # 6. Real GGUF header parsing, numbered shard summation, sidecar exclusion, and 78L GLM rejection.
        with tempfile.TemporaryDirectory(prefix="maya-v2-gguf-") as tmp:
            tmp_dir = Path(tmp)
            shard1 = tmp_dir / "qwen4moe-Q4_K_M-00001-of-00002.gguf"
            shard2 = tmp_dir / "qwen4moe-Q4_K_M-00002-of-00002.gguf"
            mmproj = tmp_dir / "mmproj-qwen4moe-f16.gguf"
            drafter = tmp_dir / "qwen4moe-dspark.gguf"
            _write_minimal_gguf(
                shard1,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("general.file_type", "u32", 15),  # Q4_K_M
                    ("qwen4exp.block_count", "u32", 8),
                    ("qwen4exp.embedding_length", "u32", 1024),
                    ("qwen4exp.context_length", "u32", 8192),
                    ("split.no", "u16", 0),
                    ("split.count", "u16", 2),
                ],
                pad_bytes=2 * 1024 * 1024,
            )
            _write_minimal_gguf(
                shard2,
                [("split.no", "u16", 1), ("split.count", "u16", 2)],
                pad_bytes=2 * 1024 * 1024,
            )
            mmproj.write_bytes(b"\x00" * (20 * 1024 * 1024))
            drafter.write_bytes(b"\x00" * (10 * 1024 * 1024))

            # Resolving shard1 finds shard1 + shard2 ONLY (never mmproj or drafter!).
            resolved_from_file, first_g = BG.resolve_checkpoint_files(shard1)
            self.assertEqual([p.name for p in resolved_from_file], [shard1.name, shard2.name])
            self.assertEqual(first_g, shard1)

            # Resolving directory also sums only primary shards and excludes mmproj/dspark sidecars.
            resolved_from_dir, _ = BG.resolve_checkpoint_files(tmp_dir)
            self.assertEqual([p.name for p in resolved_from_dir], [shard1.name, shard2.name])

            prof_parsed = BG.derive_model_ceiling_profile_from_file("qwen4moe", shard1, kv_format="q8")
            self.assertEqual(prof_parsed.n_layers, 8)
            self.assertEqual(prof_parsed.n_hidden, 1024)
            self.assertEqual(prof_parsed.default_context, 8192)
            self.assertEqual(prof_parsed.quant_label, "Q4_K_M")
            # Active bytes derived from ~4 MiB shards, NOT 34 MiB with sidecars.
            self.assertLess(prof_parsed.active_weight_bytes, 5 * 1024 * 1024)

            # Sharded DS4 EXL3 safetensors dir (matching is_ds4_exl3_config) excludes sidecar .safetensors files.
            sf_dir = tmp_dir / "sf_model"
            sf_dir.mkdir()
            (sf_dir / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3"}}),
                encoding="utf-8",
            )
            (sf_dir / "model-00001-of-00002.safetensors").write_bytes(b"a" * 1024)
            (sf_dir / "model-00002-of-00002.safetensors").write_bytes(b"b" * 1024)
            (sf_dir / "mmproj.safetensors").write_bytes(b"c" * 99999)
            (sf_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"l0.w": "model-00001-of-00002.safetensors", "l1.w": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            sf_files, _ = BG.resolve_checkpoint_files(sf_dir)
            self.assertEqual(
                [p.name for p in sf_files],
                ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
            )

            # 78-layer glm-dsa GGUF MUST be rejected for 45-layer glm53 launch family.
            glm744 = tmp_dir / "glm53-744b.gguf"
            _write_minimal_gguf(
                glm744,
                [
                    ("general.architecture", "str", "glm-dsa"),
                    ("glm-dsa.block_count", "u32", 78),
                    ("glm-dsa.embedding_length", "u32", 6144),
                ],
                pad_bytes=4096,
            )
            with self.assertRaises(ValueError):
                BG.derive_model_ceiling_profile_from_file("glm53", glm744)

    def test_p0_10_silent_startup_blocked_writer_resistant_descendant_and_timeout_cli(self) -> None:
        # P0-10: CLI exposes long-request timeout flags on both parsers.
        ns_gate = BG.build_parser().parse_args(
            ["--ceiling-live", "--binary", "./maya-core", "--model-path", "m.gguf", "--timeout-s", "1800", "--request-timeout-s", "900", "--startup-timeout-s", "120"]
        )
        self.assertEqual(ns_gate.timeout_s, 1800.0)
        self.assertEqual(ns_gate.request_timeout_s, 900.0)
        self.assertEqual(ns_gate.startup_timeout_s, 120.0)

        ns_live = _build_live_parser().parse_args(
            ["--live", "--binary", "./maya-core", "--model", "m.gguf", "--timeout-s", "1800", "--request-timeout-s", "900", "--startup-timeout-s", "120"]
        )
        self.assertEqual(ns_live.timeout_s, 1800.0)
        self.assertEqual(ns_live.request_timeout_s, 900.0)
        self.assertEqual(ns_live.startup_timeout_s, 120.0)

        with tempfile.TemporaryDirectory(prefix="maya-v2-p010-") as tmp:
            tmp_dir = Path(tmp)

            # 1. Silent startup (child never prints READY) -> prompt TimeoutError.
            silent_script = tmp_dir / "silent_startup.py"
            silent_script.write_text("import time; time.sleep(60)\n", encoding="utf-8")
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                BG.run_maya_core_serve_session(
                    [sys.executable, str(silent_script)],
                    [{"max_new": 4, "prompt_ids": [1, 2, 3]}],
                    startup_timeout_s=0.4,
                    per_request_timeout_s=1.0,
                    shutdown_timeout_s=0.5,
                    validate_cmd=False,
                )
            self.assertLess(time.monotonic() - t0, 4.0)

            # 2. Blocked stdin writer (child prints sufficient READY, never reads stdin while large prompt fills pipe).
            blocked_script = tmp_dir / "blocked_stdin.py"
            blocked_script.write_text(
                "import time; print('READY 200000 stop pause', flush=True); time.sleep(60)\n",
                encoding="utf-8",
            )
            huge_prompt = [10] * 120000
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                BG.run_maya_core_serve_session(
                    [sys.executable, str(blocked_script)],
                    [{"max_new": 1, "prompt_ids": huge_prompt}],
                    startup_timeout_s=3.0,
                    per_request_timeout_s=0.4,
                    shutdown_timeout_s=0.5,
                    validate_cmd=False,
                )
            self.assertLess(time.monotonic() - t0, 5.0)

            # 3. Resistant descendant outliving exited wrapper while holding stdout open (POSIX process group!).
            if os.name == "posix":
                pid_file = tmp_dir / "descendant.pid"
                wrapper_script = tmp_dir / "wrapper_exits.py"
                wrapper_script.write_text(
                    textwrap.dedent(
                        f"""
                        import signal, subprocess, sys
                        gc = subprocess.Popen(
                            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
                            stdout=sys.stdout,
                            stderr=sys.stderr,
                        )
                        with open({str(pid_file)!r}, "w", encoding="utf-8") as f:
                            f.write(str(gc.pid))
                        print("READY 2048 stop pause", flush=True)
                        sys.exit(0)
                        """
                    ).strip(),
                    encoding="utf-8",
                )
                t0 = time.monotonic()
                with self.assertRaises((TimeoutError, RuntimeError)):
                    BG.run_maya_core_serve_session(
                        [sys.executable, str(wrapper_script)],
                        [{"max_new": 2, "prompt_ids": [1, 2, 3]}],
                        startup_timeout_s=3.0,
                        per_request_timeout_s=0.4,
                        shutdown_timeout_s=0.3,
                        validate_cmd=False,
                    )
                self.assertLess(time.monotonic() - t0, 5.0)
                if pid_file.is_file():
                    gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    alive = True
                    for _ in range(30):
                        try:
                            os.kill(gc_pid, 0)
                            time.sleep(0.05)
                        except ProcessLookupError:
                            alive = False
                            break
                        except PermissionError:
                            break
                    self.assertFalse(alive, f"SIGTERM-ignoring descendant {gc_pid} survived wrapper-exit killpg cleanup")

            # 4. Timed-out QUIT (child completes DONE, then ignores QUIT and sleeps).
            hang_quit = tmp_dir / "hang_quit.py"
            hang_quit.write_text(
                textwrap.dedent(
                    """
                    import sys, time
                    print("INFO engine=0.1.0 engine_kind=qwen4moe arch=qwen4exp context=2048 kv=q8 backend=cuda", flush=True)
                    print("READY 2048 stop pause", flush=True)
                    line = sys.stdin.readline()
                    print("T 10", flush=True)
                    print("DONE 1 3 5.0 0.0 length 0 0 0 0 0", flush=True)
                    time.sleep(60)
                    """
                ).strip(),
                encoding="utf-8",
            )
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                BG.run_maya_core_serve_session(
                    [sys.executable, str(hang_quit)],
                    [{"max_new": 1, "prompt_ids": [1, 2, 3]}],
                    startup_timeout_s=3.0,
                    per_request_timeout_s=3.0,
                    shutdown_timeout_s=0.4,
                    validate_cmd=False,
                )
            self.assertLess(time.monotonic() - t0, 5.0)

    def test_r2_p1_01_p1_02_p1_03_schema1_overflow_draft_states_and_guards(self) -> None:
        # R2-P1-01: --min-ratio 1e307 (* 100 -> inf) MUST exit 2 cleanly inside error boundary.
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = BG.main(["--dry-run", "--min-ratio", "1e307", "--json"])
        self.assertEqual(rc, 2)
        self.assertIn("min_ratio", err_buf.getvalue())

        # P1-02: separate requested/configured/observed drafting + flag explicit drafting with 0 offers.
        with tempfile.TemporaryDirectory(prefix="maya-v2-p102-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            rep_zero_offer = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                drafting="mtp",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_ZERO_DRAFT_OFFERS": "1"},
            )
            self.assertFalse(rep_zero_offer.passed)
            e0 = rep_zero_offer.entries[0]
            self.assertEqual(e0.draft_requested, "mtp")
            self.assertEqual(e0.draft_configured, "mtp")
            self.assertFalse(e0.draft_observed)
            self.assertTrue(any("offered 0 draft tokens" in f for f in e0.failures))
            self.assertIn("explicit_eos:0", e0.end_token_policy)

            # P1-02: ignore_eos=True in session request MUST fail loudly (never silently ignored).
            with self.assertRaises(ValueError):
                BG.run_maya_core_serve_session(
                    mock_bin,
                    [{"max_new": 4, "prompt_ids": [1, 2, 3], "ignore_eos": True}],
                    validate_cmd=False,
                )

        # P1-03: zero PCIe bandwidth division guarded.
        bad_dev = BG.DeviceSpec(name="BadGPU", arch="sm_120", vram_gb=16.0, vram_bw_gbps=448.0, fp16_tflops=95.0, pcie_bw_gbps=0.0)
        bad_topo = BG.TopologySpec(
            topology_id="2x_bad",
            topology_group=3,
            label="2x Bad",
            devices=(bad_dev, bad_dev),
            default_gpus=(0, 1),
            interconnect="pcie",
            comm_efficiency=0.9,
        )
        with self.assertRaises(ValueError):
            BG.compute_hardware_ceiling(bad_topo, BG.MODEL_CEILING_PROFILES["qwen4moe"])

        # P1-03: non-finite recall latency rejected.
        probes = BG.build_recall_2334_probes(context_tokens=512, num_probes=10)
        bad_lat_cases = [
            BG.Recall2334Case(
                probe_index=p["probe_index"],
                context_tokens=512,
                needle_position=p["needle_position"],
                expected_tokens=p["expected_tokens"],
                actual_tokens=p["expected_tokens"],
                matched=True,
                latency_ms=float("nan") if i == 0 else 10.0,
            )
            for i, p in enumerate(probes)
        ]
        with self.assertRaises(ValueError):
            BG.evaluate_recall_2334(bad_lat_cases, topology_id="2x_rtx5060ti", context_tokens=512, kv_format="q8")

        # P1-03: cross-record model/topology/KV mismatches rejected.
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        t3090 = BG.resolve_topology("1x_rtx3090")
        c_q4 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        with self.assertRaises(ValueError):
            BG.evaluate_ceiling_entry("ds4", t5060, cmd_q4, delivered_p512_tps=1000.0, delivered_tg128_tps=200.0, ceiling=c_q4, repeatable_parity=parity_ok)
        with self.assertRaises(ValueError):
            BG.evaluate_ceiling_entry("qwen4moe", t3090, cmd_q4, delivered_p512_tps=1000.0, delivered_tg128_tps=200.0, ceiling=c_q4, repeatable_parity=parity_ok)

        # P1-03: smoke-to-live and dry_run-to-live aggregation rejected (mode="live" MUST NOT accept simulated/smoke entries!).
        e_smoke = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_q4.p512_ceiling_tps * 0.01,
            delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.01,
            ceiling=c_q4,
            repeatable_parity=parity_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live_smoke",
            enforce_ceiling=False,
            smoke_mode=True,
            session_hardware_verification=_mock_live_session_hw(),
        )
        self.assertTrue(e_smoke.passed)
        with self.assertRaisesRegex(ValueError, "cannot aggregate entry"):
            BG.build_ceiling_report([e_smoke], mode="live", target_ceiling_pct=80.0)

        e_dry = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_q4.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.90,
            ceiling=c_q4,
            repeatable_parity=parity_ok,
            vram_source="dry_run",
            entry_origin="dry_run",
        )
        with self.assertRaisesRegex(ValueError, "mode='live'"):
            BG.build_ceiling_report([e_dry], mode="live", target_ceiling_pct=80.0)

        # P1-03: required_models=[] MUST NOT override require_all_models=True.
        e_ok = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_q4.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.90,
            ceiling=c_q4,
            repeatable_parity=parity_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=_mock_live_session_hw(),
        )
        with self.assertRaisesRegex(ValueError, "required_models must be non-empty"):
            BG.build_ceiling_report([e_ok], mode="live", require_all_models=True, required_models=[])
        with self.assertRaisesRegex(ValueError, "cannot override require_all_models=True"):
            BG.build_ceiling_report([e_ok], mode="live", require_all_models=True, required_models=["qwen4moe"])

    def test_ceiling_dry_run_cli_and_json_schema_hygiene(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-ceil-") as tmp:
            j_out = Path(tmp) / "ceiling.json"
            m_out = Path(tmp) / "ceiling.md"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = BG.main(["--ceiling-dry-run", "--require-all-models", "--json-out", str(j_out), "--md-out", str(m_out)])
            self.assertEqual(rc, 0)

            json_text = j_out.read_text(encoding="utf-8")
            md_text = m_out.read_text(encoding="utf-8")
            payload = json.loads(json_text)

            self.assertEqual(payload["schema"], 2)
            self.assertEqual(payload["gate"], "v2_6topo_ceiling")
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["models_evaluated"], list(BG.LAUNCH_MODELS))
            self.assertEqual(payload["missing_models"], [])
            self.assertEqual(payload["topologies_evaluated"], list(BG.CANONICAL_TOPOLOGY_IDS))
            self.assertEqual(payload["total_entries"], 6 * len(BG.CANONICAL_TOPOLOGY_IDS))
            self.assertEqual(payload["recall_2334_summary"]["verdict"], "PASS")
            self.assertEqual(payload["recall_2334_summary"]["passed"], 6)

            for entry in payload["entries"]:
                self.assertGreaterEqual(entry["ceiling_pct"]["p512_pct"], 80.0)
                self.assertGreaterEqual(entry["ceiling_pct"]["tg128_pct"], 80.0)
                self.assertTrue(entry["ceiling_pct"]["meets_target"])
                self.assertIsNotNone(entry["draft"]["acceptance_rate"])
                self.assertEqual(entry["repeatable_parity"]["status"], "128/128 EXACT")
                if entry["topology_id"] == "2x_rtx5060ti":
                    self.assertEqual(entry["recall_2334"]["verdict"], "10/10 PASS")
                else:
                    self.assertEqual(entry["recall_2334"]["verdict"], "NOT_RUN")

            # Hygiene checks on generated JSON, Markdown, and owned source files (P2-01, P2-02).
            for text in (json_text, md_text):
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)
                self.assertIsNone(re.search(r"/home/[A-Za-z0-9._-]+/", text))

        for owned in (
            REPO_ROOT / "tools" / "cutover_bench_gate.py",
            REPO_ROOT / "tests" / "test_v2_6topo_ceiling.py",
        ):
            head_lines = owned.read_text(encoding="utf-8").splitlines()[:15]
            head_blob = "\n".join(head_lines)
            self.assertIn("SPDX-License-Identifier: MIT", head_blob)
            self.assertIn("# Spec: docs/maya-core/spec/contract-gates.md", head_blob)
            full_text = owned.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", full_text)
            self.assertNotIn("\u2013", full_text)

    def test_r3_p0_01_and_r3_p0_02_k8v4_module_and_launcher_prefix_rejection(self) -> None:
        # R3-P0-01 + R6-P0-07: all 5 module families map --kv k8v4 to INFO kv=q8 in BOTH fast and repeatable modes,
        # while physical storage separates F16 fallback (ik2/nemochonk/glm53) from Q8 idx_i8 (ds4/hy4).
        for mod in BG.MODULE_BACKEND_MODELS:
            self.assertEqual(BG.effective_kv_info_format("k8v4", model_id=mod, repeatable=False), "q8")
            self.assertEqual(BG.effective_kv_info_format("k8v4", model_id=mod, repeatable=True), "q8")
            expected_phys = "f16" if mod in ("ik2", "nemochonk", "glm53") else "q8"
            self.assertEqual(BG.effective_kv_storage_format("k8v4", model_id=mod, repeatable=False), expected_phys)
            self.assertEqual(BG.effective_kv_storage_format("k8v4", model_id=mod, repeatable=True), expected_phys)

        with tempfile.TemporaryDirectory(prefix="maya-v2-r3p0-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "ds4-tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            # Authentic module backend --kv k8v4 emitting INFO kv=q8 MUST PASS both fast & repeatable!
            rep_k8v4 = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ds4",
                topology_id="1x_rtx5060ti",
                kv="k8v4",
                smoke_mode=True,
                env={
                    "MOCK_ENGINE_KIND": "ds4",
                    "MOCK_ARCH": "deepseek41",
                    "MOCK_EMIT_VRAM": "0",
                },
                probe_host_on_empty_vram=False,
            )
            self.assertTrue(rep_k8v4.passed)

            # R3-P0-02: reject benchmark flags smuggled inside binary=[...] launcher prefix.
            bad_prefixes = [
                [sys.executable, str(tmp_dir / "mock_engine.py"), "--repeatable"],
                ["maya-core", "--repeatable"],
                [sys.executable, "-m", "mock_engine"],
                ["--serve"],
                [sys.executable, "--kv", "q8"],
            ]
            for bad_pfx in bad_prefixes:
                with self.assertRaisesRegex(ValueError, "launcher prefix|forbidden"):
                    BG.build_maya_core_serve_cmd(bad_pfx, fake_model, backend="cuda", gpus=(0,))
                with self.assertRaisesRegex(ValueError, "launcher prefix|forbidden"):
                    BG.run_6topo_ceiling_live(
                        binary=bad_pfx,
                        model_path=fake_model,
                        model_id="qwen4moe",
                        topology_id="1x_rtx5060ti",
                        smoke_mode=True,
                    )

            # validate_maya_core_serve_cmd directly rejects prefix_len > 2 or flags in prefix.
            with self.assertRaisesRegex(ValueError, "launcher prefix|executable"):
                BG.validate_maya_core_serve_cmd(
                    [sys.executable, "mock.py", "--repeatable", "--serve", "--model", "m.gguf"],
                    prefix_len=3,
                )
            with self.assertRaisesRegex(ValueError, "forbidden"):
                BG.validate_maya_core_serve_cmd(
                    ["maya-core", "--repeatable", "--serve", "--model", "m.gguf"],
                    prefix_len=2,
                )

            # R3-P0-02: if fast session reports INFO repeatable=1, fail closed!
            with self.assertRaisesRegex(RuntimeError, "fast mode session reported INFO repeatable=1"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_INFO_REPEATABLE": "1"},
                )

    def test_r2_p0_01_multi_session_hw_verification_propagation_json_and_md(self) -> None:
        # Fast speed session emits nameless VRAM without host probe (uncorroborated) and repeatable omits VRAM
        # -> weakest status (vram_verified=False, vram_source="module_no_vram") MUST propagate to JSON & MD!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r2p001-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "ds4-tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=2 * 1024 * 1024)

            rep = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ds4",
                topology_id="1x_rtx5060ti",
                kv="mla_fp4",
                smoke_mode=True,
                probe_host_on_empty_vram=False,
                env={
                    "MOCK_ENGINE_KIND": "ds4",
                    "MOCK_ARCH": "deepseek41",
                    "MOCK_INFO_KV": "mla_fp4",
                    "MOCK_EMIT_VRAM_FAST": "1",
                    "MOCK_EMIT_VRAM_REP": "0",
                },
            )
            self.assertTrue(rep.passed)
            e0 = rep.entries[0]
            self.assertFalse(e0.vram_verified)
            self.assertEqual(e0.vram_source, "module_no_vram")
            js = rep.to_dict()
            self.assertFalse(js["hardware_verification_summary"]["all_vram_verified"])
            self.assertEqual(js["hardware_verification_summary"]["unverified_vram_entries"], 1)
            hw_j = js["entries"][0]["hardware_verification"]
            self.assertFalse(hw_j["vram_verified"])
            self.assertEqual(hw_j["vram_source"], "module_no_vram")
            # Native VRAM row without host probe corroboration MUST also report vram_verified=False!
            self.assertFalse(hw_j["sessions"]["fast_speed"]["vram_verified"])
            self.assertEqual(hw_j["sessions"]["fast_speed"]["vram_source"], "serve_vram_uncorroborated")
            self.assertFalse(hw_j["sessions"]["repeatable_speed"]["vram_verified"])
            md = BG.format_ceiling_markdown_report(rep)
            self.assertIn("UNVERIFIED", md)
            self.assertIn("module_no_vram", md)

    def test_p0_01_p0_02_release_recall_strict_10_uniform_validation_zero_dispatch_and_dynamic_spare(self) -> None:
        # P0-01: release_evidence=True requires len == 10 (not >= 10), mandatory plan, mandatory repeatable, distinct probes.
        probes10 = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        fplan10, cases10 = _make_frozen_recall_cases(
            probes10,
            model_id="ds4",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
        )
        # 10/10 with plan and repeatable passes cleanly.
        v_ok = BG.evaluate_recall_2334(
            cases10,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="mla_fp4",
            frozen_plan=fplan10,
            release_evidence=True,
            recall_origin="dry_run",
            model_id="ds4",
        )
        self.assertTrue(v_ok.passed)

        # Missing planned_probes / frozen_plan in release mode MUST fail.
        with self.assertRaisesRegex(ValueError, "mandatory frozen_plan or planned_probes"):
            BG.evaluate_recall_2334(
                cases10,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="mla_fp4",
                planned_probes=None,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="ds4",
            )

        # len == 11 (strictly != 10) in release mode MUST fail!
        probes11 = BG.build_recall_2334_probes(context_tokens=468000, num_probes=11)
        _, cases11 = _make_frozen_recall_cases(
            probes11,
            model_id="ds4",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
            release_evidence=False,
        )
        with self.assertRaisesRegex(ValueError, "strictly 10"):
            BG.evaluate_recall_2334(
                cases11,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="mla_fp4",
                planned_probes=probes11,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="ds4",
            )

        # Missing repeatable_tokens (None) in release mode MUST fail!
        _, cases_no_rep = _make_frozen_recall_cases(
            probes10,
            model_id="ds4",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
            skip_repeatable_indices=(0,),
        )
        with self.assertRaisesRegex(ValueError, "missing repeatable_tokens"):
            BG.evaluate_recall_2334(
                cases_no_rep,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="mla_fp4",
                frozen_plan=fplan10,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="ds4",
            )

        # Indistinguishable probes (duplicate key_tokens or expected_tokens) MUST fail!
        dup_key_plan = [dict(p) for p in probes10]
        dup_key_plan[1]["key_tokens"] = dup_key_plan[0]["key_tokens"]
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            BG.evaluate_recall_2334(
                cases10,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="mla_fp4",
                planned_probes=dup_key_plan,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="ds4",
            )

        # P0-02: uniform tail/key/answer/cue validation applies to plans WITHOUT prompt_ids!
        bad_no_prompt_probe = {
            "probe_index": 0,
            "context_tokens": 512,
            "needle_position": 10,  # outside 90..100% tail (>= 460)!
            "key_tokens": (220, 221),
            "expected_tokens": (300, 301, 302, 303),
            "query_tokens": (220, 221),
        }
        with self.assertRaisesRegex(ValueError, "outside end-of-list tail"):
            BG.build_recall_2334_prompt(bad_no_prompt_probe)

        empty_key_probe = {
            "probe_index": 0,
            "context_tokens": 512,
            "needle_position": 470,
            "key_tokens": (),
            "expected_tokens": (300, 301, 302, 303),
            "query_tokens": (220, 221),
        }
        with self.assertRaisesRegex(ValueError, "non-empty key_tokens"):
            BG.build_recall_2334_prompt(empty_key_probe)

        # P0-02 & P1-06: zero-dispatch on insufficient READY capacity (GEN must NEVER be sent!).
        with tempfile.TemporaryDirectory(prefix="maya-v2-ready0-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            gen_log = tmp_dir / "gen.log"

            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")
            with self.assertRaisesRegex(RuntimeError, "aborting before GEN dispatch"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 4, "prompt_ids": [10] * 512, "min_spare_context": 8}],
                    env={"MOCK_READY_CTX": "520", "MOCK_LOG_GEN": str(gen_log)},
                    cmd_prefix_len=len(mock_bin),
                )
            self.assertFalse(gen_log.exists(), "GEN was dispatched despite insufficient READY capacity!")

        # P0-02: actual required spare positions (len(answer) + 8 = 24 for 16-token answers) carried through aggregation!
        probes_16 = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10, answer_len=16)
        fplan_16, cases_16 = _make_frozen_recall_cases(
            probes_16,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
        )
        v16 = BG.evaluate_recall_2334(
            cases_16,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_16,
            release_evidence=True,
            recall_origin="dry_run",
            model_id="qwen4moe",
        )
        self.assertEqual(v16.required_spare_positions, 24)
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c2x = BG.compute_hardware_ceiling(t2x, prof_q4, kv_format="q8")
        # 468012 passes hardcoded 12, but MUST FAIL dynamic spare 24 (needs >= 468024)!
        cmd_468012 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468012, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        e_short_spare = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_468012,
            delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
            ceiling=c2x,
            repeatable_parity=parity_ok,
            recall_2334=v16,
        )
        self.assertFalse(e_short_spare.passed)
        self.assertTrue(any("468024" in f for f in e_short_spare.failures))

    def test_p0_06_nested_ceiling_labels_and_1tok_parity_binding(self) -> None:
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_short = BG.compute_hardware_ceiling(
            t5060,
            prof,
            prompt_tokens=64,
            decode_prompt_tokens=32,
            decode_gen_tokens=16,
            kv_format="q8",
        )
        # Nested theoretical_ceiling, spec_sheet, and measured_calibration MUST NOT emit p512_tps or tg128_tps!
        cd = c_short.to_dict()
        self.assertNotIn("p512_tps", cd)
        self.assertNotIn("tg128_tps", cd)
        self.assertIn("p64_tps", cd)
        self.assertIn("p32_tg16_tps", cd)
        self.assertNotIn("p512_tps", cd["spec_sheet"])
        self.assertNotIn("tg128_tps", cd["spec_sheet"])
        self.assertNotIn("p512_tps", cd["measured_calibration"])
        self.assertNotIn("tg128_tps", cd["measured_calibration"])
        self.assertIn("p32_tg16_tps", cd["measured_calibration"])

        # Mismatched 1-token parity against 128-token ceiling MUST raise ValueError.
        c_std = BG.compute_hardware_ceiling(t5060, prof, kv_format="q8")
        cmd = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        p1 = BG.evaluate_repeatable_parity([42], [42], expected_tokens=1)
        with self.assertRaisesRegex(ValueError, "workload mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd,
                delivered_p512_tps=c_std.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_std.tg128_ceiling_tps * 0.90,
                ceiling=c_std,
                repeatable_parity=p1,
                vram_source="serve_vram",
                entry_origin="live",
            )
        # Short 64/32/16 entry cannot be created with smoke_mode=False!
        p16 = BG.evaluate_repeatable_parity(list(range(16)), list(range(16)), expected_tokens=16)
        with self.assertRaisesRegex(ValueError, "standard 512/128/128"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd,
                delivered_p512_tps=c_short.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_short.tg128_ceiling_tps * 0.90,
                ceiling=c_short,
                repeatable_parity=p16,
                vram_source="serve_vram",
                entry_origin="live",
                smoke_mode=False,
            )

    def test_p0_07_pointers_splits_large_header_kv_bytes_and_bw_basis(self) -> None:
        # 1. Actual stored KV row bytes matching engine C++ layouts (P0-07):
        #    - ik2 F16 fallback = 4096 B, nemochonk F16 fallback = 1024 B
        #    - glm53 45L has 0 RoPE width, rank 512 -> 1024 B main row & 11 attn layers (NOT 12 / 1152 B!)
        #    - ds4 custom packed MLA_FP4 = (448/16)*9 + 64*2 = 380 B; Q8 = 516 B; FP8/kvarn6 = 528 B; F16 = 1024 B
        #    - hy4 native idx_i8_row_bytes(576) = 580 B
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ik2"].kv_layer_bytes_per_tok("q8"), 4096.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["nemochonk"].kv_layer_bytes_per_tok("q8"), 1024.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["glm53"].kv_layer_bytes_per_tok("q8"), 1024.0, places=4)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["glm53"].n_attn_layers, 11)
        self.assertEqual(BG.MODEL_CEILING_PROFILES["glm53"].kv_rope_dim, 0)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ds4"].kv_layer_bytes_per_tok("mla_fp4"), 380.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ds4"].kv_layer_bytes_per_tok("q8"), 516.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ds4"].kv_layer_bytes_per_tok("fp8"), 528.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ds4"].kv_layer_bytes_per_tok("kvarn6"), 528.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["ds4"].kv_layer_bytes_per_tok("f16"), 1024.0, places=4)
        self.assertAlmostEqual(BG.MODEL_CEILING_PROFILES["hy4"].kv_layer_bytes_per_tok("q8"), 580.0, places=4)

        # 2. Native KVarN F16 tail verified against brute-force per-position sum.
        for lo, hi, tail in ((1, 512, 128), (128, 255, 128), (2048, 2175, 128), (50, 400, 0)):
            pm, fm = BG._mean_kvarn_packed_and_tail(lo, hi, tail=tail, is_kvarn=True)
            bf_p = sum(max(0, ((t - 1) // 128) * 128 - tail) for t in range(lo, hi + 1)) / float(hi - lo + 1)
            bf_f = sum(t - max(0, ((t - 1) // 128) * 128 - tail) for t in range(lo, hi + 1)) / float(hi - lo + 1)
            self.assertAlmostEqual(pm, bf_p, places=6)
            self.assertAlmostEqual(fm, bf_f, places=6)
        # At decode 128..255 with default KVarN tail=128, all tokens are in FP16 tail (> packed KVarN alone).
        p_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        kv_k4_short = p_q4.kv_bytes_for_range(128, 255, "kvarn4")
        kv_f16_short = p_q4.kv_bytes_for_range(128, 255, "f16")
        self.assertAlmostEqual(kv_k4_short, kv_f16_short, places=4)
        kv_k4_long = p_q4.kv_bytes_for_range(2048, 2175, "kvarn4")
        kv_f16_long = p_q4.kv_bytes_for_range(2048, 2175, "f16")
        self.assertLess(kv_k4_long, kv_f16_long)

        # 3. Spec-sheet vs measured_calibration preserved accurately in BOTH JSON and Markdown!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_meas = BG.compute_hardware_ceiling(t5060, p_q4, kv_format="q8", bw_basis="measured_calibration")
        cd_m = c_meas.to_dict()
        self.assertEqual(cd_m["graded_bw_basis"], "measured_calibration")
        self.assertEqual(cd_m["effective_vram_bw_gbps"], 388.0)
        self.assertEqual(cd_m["spec_effective_vram_bw_gbps"], 448.0)
        self.assertTrue(cd_m["measured_calibration"]["graded"])
        self.assertFalse(cd_m["spec_sheet"]["graded"])
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        e_meas = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_meas.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_meas.tg128_ceiling_tps * 0.90,
            ceiling=c_meas,
            repeatable_parity=parity_ok,
        )
        md_meas = BG.format_ceiling_markdown_report(BG.build_ceiling_report([e_meas], mode="dry_run"))
        self.assertIn("Graded on `measured_calibration`", md_meas)

        # 4. .gguf_file pointer, split.no/split.count completeness, loose multi-model rejection, large header geometry.
        with tempfile.TemporaryDirectory(prefix="maya-v2-p007-") as tmp:
            tmp_dir = Path(tmp)

            # .gguf_file pointer resolves exact single target, ignoring sibling unrelated models!
            ptr_dir = tmp_dir / "ptr_pack"
            ptr_dir.mkdir()
            real_target = ptr_dir / "chosen-Q4_K_M.gguf"
            other_model = ptr_dir / "unrelated-other.gguf"
            _write_minimal_gguf(real_target, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            _write_minimal_gguf(other_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=99999)
            (ptr_dir / ".gguf_file").write_text("chosen-Q4_K_M.gguf\n", encoding="utf-8")
            files_ptr, first_ptr = BG.resolve_checkpoint_files(ptr_dir)
            self.assertEqual([p.name for p in files_ptr], ["chosen-Q4_K_M.gguf"])
            self.assertEqual(first_ptr, real_target)

            # Multiple loose .gguf models in a directory follow engine inspect.cpp:200-235 lexical order!
            loose_dir = tmp_dir / "loose_two"
            loose_dir.mkdir()
            _write_minimal_gguf(loose_dir / "model_b.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            _write_minimal_gguf(loose_dir / "model_a.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=1024)
            loose_files, loose_first = BG.resolve_checkpoint_files(loose_dir)
            self.assertEqual([p.name for p in loose_files], ["model_a.gguf"])
            self.assertEqual(loose_first, loose_dir / "model_a.gguf")

            # Incomplete numbered shard set (only 1 of 2 present, typed u16 per q4_gguf.cpp:818-861) MUST raise ValueError!
            partial_dir = tmp_dir / "partial_shards"
            partial_dir.mkdir()
            p1 = partial_dir / "ds4-00001-of-00002.gguf"
            _write_minimal_gguf(
                p1,
                [("general.architecture", "str", "deepseek41"), ("split.no", "u16", 0), ("split.count", "u16", 2)],
                pad_bytes=1024,
            )
            with self.assertRaisesRegex(ValueError, "incomplete (shard|GGUF split) set"):
                BG.resolve_checkpoint_files(p1)
            with self.assertRaisesRegex(ValueError, "incomplete (shard|GGUF split) set"):
                BG.resolve_checkpoint_files(partial_dir)

            # Complete u16 split.no / split.count metadata resolves cleanly from part 0 (p1)!
            p2 = partial_dir / "ds4-00002-of-00002.gguf"
            _write_minimal_gguf(p2, [("split.no", "u16", 1), ("split.count", "u16", 2)], pad_bytes=1024)
            split_files, split_first = BG.resolve_checkpoint_files(p1)
            self.assertEqual([p.name for p in split_files], [p1.name, p2.name])
            self.assertEqual(split_first, p1)
            # Passing non-zero input part (p2, split.no=1) MUST be rejected per q4_gguf.cpp:832-835!
            with self.assertRaisesRegex(ValueError, "part 2 of 2 of a split model"):
                BG.resolve_checkpoint_files(p2)

            # Large file (>= 512 MiB sparse file) honours parsed GGUF header geometry!
            large_gguf = tmp_dir / "qwen4-large-Q4_K_M.gguf"
            _write_minimal_gguf(
                large_gguf,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("general.file_type", "u32", 15),
                    ("qwen4exp.block_count", "u32", 32),
                    ("qwen4exp.embedding_length", "u32", 2560),
                    ("qwen4exp.attention.head_count_kv", "u32", 4),
                    ("qwen4exp.attention.key_length", "u32", 256),
                    ("qwen4exp.full_attention_interval", "u32", 4),
                ],
            )
            with large_gguf.open("r+b") as lf:
                lf.truncate(600 * 1024 * 1024)
            prof_large = BG.derive_model_ceiling_profile_from_file("qwen4moe", large_gguf, kv_format="q8")
            self.assertEqual(prof_large.n_layers, 32)
            self.assertEqual(prof_large.n_hidden, 2560)
            self.assertEqual(prof_large.n_attn_layers, 8)
            self.assertEqual(prof_large.kv_elems_per_tok, 2 * 4 * 256)

    def test_p0_08_ordered_slots_card_names_missing_backend_kv_and_48l_ik2_variant(self) -> None:
        # 1. Heterogeneous ordered slot matching rejects swapped slot order (16GB, 24GB instead of 24GB, 16GB)!
        t_het = BG.resolve_topology("hetero_1x3090_1x5060ti")
        with self.assertRaisesRegex(RuntimeError, "slot 0 VRAM capacity mismatch"):
            BG._validate_device_capacities(
                [16682713088, 25769803776],
                t_het,
                source_label="VRAM",
            )
        # Tight capacity rejects 20 GiB card claiming to be 24 GB RTX 3090 or 16 GB RTX 5060 Ti.
        with self.assertRaisesRegex(RuntimeError, "slot 0 VRAM capacity mismatch"):
            BG._validate_device_capacities([20 * (1 << 30)], BG.resolve_topology("1x_rtx3090"), source_label="VRAM")

        # Card name matching rejects wrong model with matching VRAM (RTX 4090 or RTX 3090 Ti != RTX 3090).
        with self.assertRaisesRegex(RuntimeError, "card type mismatch"):
            BG._validate_device_capacities(
                [25769803776],
                BG.resolve_topology("1x_rtx3090"),
                source_label="host_probe",
                reported_names=["NVIDIA GeForce RTX 4090"],
            )
        with self.assertRaisesRegex(RuntimeError, "card type mismatch"):
            BG._validate_device_capacities(
                [25769803776],
                BG.resolve_topology("1x_rtx3090"),
                source_label="host_probe",
                reported_names=["NVIDIA GeForce RTX 3090 Ti"],
            )
        BG._validate_device_capacities(
            [25769803776, 16682713088],
            t_het,
            source_label="host_probe",
            reported_names=["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 5060 Ti"],
        )

        # 2. Reject missing backend= or missing kv= in INFO, and verify 24L vs 48L ik2 variant!
        with tempfile.TemporaryDirectory(prefix="maya-v2-p008-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)

            with self.assertRaisesRegex(RuntimeError, "missing required backend="):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_OMIT_BACKEND": "1"},
                )
            with self.assertRaisesRegex(RuntimeError, "missing required kv="):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_OMIT_KV": "1"},
                )

            # 48-layer / 4608d ik2 GGUF MUST be rejected (NOT 4096)!
            ik2_48 = tmp_dir / "ik2-48l.gguf"
            _write_minimal_gguf(
                ik2_48,
                [("general.architecture", "str", "inkling2"), ("inkling2.block_count", "u32", 48)],
                pad_bytes=4096,
            )
            with self.assertRaisesRegex(ValueError, "48L/4608d"):
                BG.derive_model_ceiling_profile_from_file("ik2", ik2_48)

            # 24-layer ik2 GGUF positively verifies variant_verified=True!
            ik2_24 = tmp_dir / "ik2-24l.gguf"
            _write_minimal_gguf(
                ik2_24,
                [
                    ("general.architecture", "str", "inkling2"),
                    ("inkling2.block_count", "u32", 24),
                    ("inkling2.embedding_length", "u32", 2304),
                ],
                pad_bytes=4096,
            )
            rep_ik2_ok = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=ik2_24,
                model_id="ik2",
                topology_id="1x_rtx5060ti",
                kv="f16",
                smoke_mode=True,
                probe_host_on_empty_vram=False,
                env={"MOCK_ENGINE_KIND": "ik2", "MOCK_ARCH": "inkling2", "MOCK_EMIT_VRAM": "0", "MOCK_INFO_KV": "f16"},
            )
            self.assertTrue(rep_ik2_ok.entries[0].variant_verified)

            # ik2 without layer metadata MUST mark variant_verified=False and surface it in JSON & MD!
            rep_ik2_unver = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="ik2",
                topology_id="1x_rtx5060ti",
                kv="f16",
                smoke_mode=True,
                probe_host_on_empty_vram=False,
                env={"MOCK_ENGINE_KIND": "ik2", "MOCK_ARCH": "inkling2", "MOCK_EMIT_VRAM": "0", "MOCK_INFO_KV": "f16"},
            )
            self.assertFalse(rep_ik2_unver.entries[0].variant_verified)
            self.assertFalse(rep_ik2_unver.to_dict()["hardware_verification_summary"]["all_variant_verified"])
            self.assertIn("variant:UNVERIFIED", BG.format_ceiling_markdown_report(rep_ik2_unver))

    def test_p0_09_and_r3_p1_01_active_rid_eos_stop_ids_int_drafts_and_error_context(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-p009-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            # 1. Unsolicited/orphan future-ID line while streaming MUST fail closed with request index!
            with self.assertRaisesRegex(RuntimeError, r"request #0: unsolicited T line for inactive/future rid="):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12], "rid": 1}],
                    env={"MOCK_MULTI_SLOTS": "2", "MOCK_FAULT": "future_rid"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 2. Early EOS before final token on finish=stop MUST fail closed!
            with self.assertRaisesRegex(RuntimeError, r"request #0: early EOS/stop token 558 at index 0"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 4, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "early_eos"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 3. R3-P1-01: per-request extra_keys["stop_ids"] accepted on THAT request only, never leaking to next!
            res_stop_ok = BG.run_maya_core_serve_session(
                cmd,
                [{"max_new": 4, "prompt_ids": [10, 11, 12], "extra_keys": {"stop_ids": "777"}}],
                env={"MOCK_FAULT": "stop_on_id_777"},
                cmd_prefix_len=len(mock_bin),
            )
            self.assertEqual(res_stop_ok[0].tokens, (42, 777))
            self.assertEqual(res_stop_ok[0].finish, "stop")

            # Request #0 has stop_ids=777, request #1 does NOT -> request #1 MUST fail on stop token 777!
            with self.assertRaisesRegex(RuntimeError, r"request #1: serve protocol finish='stop' final token 777"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [
                        {"max_new": 4, "prompt_ids": [10, 11, 12], "extra_keys": {"stop_ids": "777"}},
                        {"max_new": 4, "prompt_ids": [10, 11, 12]},
                    ],
                    env={"MOCK_FAULT": "stop_on_id_777"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 4. Fractional draft count (1.5) in DP MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, r"request #0:.*expected exact integer"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 2, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "fractional_draft"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 5. Impossible 1/1 draft on a 1-token request MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, r"request #0: impossible draft"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "one_tok_draft"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 6. Request index preserved on malformed DONE line AND on BrokenPipe stdin write error!
            with self.assertRaisesRegex(RuntimeError, r"request #1:.*malformed DONE"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [
                        {"max_new": 1, "prompt_ids": [10, 11, 12]},
                        {"max_new": 1, "prompt_ids": [10, 11, 12]},
                    ],
                    env={"MOCK_FAULT": "malformed_done_req1"},
                    cmd_prefix_len=len(mock_bin),
                )
            with self.assertRaisesRegex(RuntimeError, r"request #1:"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [
                        {"max_new": 1, "prompt_ids": [10, 11, 12]},
                        {"max_new": 1, "prompt_ids": [10] * 100000},
                    ],
                    env={"MOCK_FAULT": "exit_after_req0", "MOCK_READY_CTX": "200000"},
                    cmd_prefix_len=len(mock_bin),
                )

    def test_p0_10_windows_job_object_cleanup_timeout_and_raw_byte_stderr(self) -> None:
        # 1. Verify _WindowsJobObject lifecycle (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE from creation).
        calls: List[tuple[str, Any]] = []

        class _FakeKernel32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                calls.append(("CreateJobObjectW", (sa, name)))
                return 0xBEEF

            def SetInformationJobObject(self, handle: int, info_class: int, ptr: Any, size: int) -> int:
                calls.append(("SetInformationJobObject", (handle, info_class, size)))
                return 1

            def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                calls.append(("AssignProcessToJobObject", (handle, proc_h)))
                return 1

            def TerminateJobObject(self, handle: int, code: int) -> int:
                calls.append(("TerminateJobObject", (handle, code)))
                return 1

            def CloseHandle(self, handle: int) -> int:
                calls.append(("CloseHandle", handle))
                return 1

        job = BG._WindowsJobObject(kernel32=_FakeKernel32())
        job.create_and_configure()
        self.assertEqual(job.limit_flags, BG._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
        job.assign_process(0x1234)
        self.assertTrue(job.assigned)
        job.terminate_and_close(1)
        self.assertEqual(
            [c[0] for c in calls],
            ["CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject", "TerminateJobObject", "CloseHandle"],
        )

        # 2. Verify _terminate_process_tree surfaces cleanup/final-wait timeout instead of swallowing it!
        class _UnreapableProc:
            pid = 99999999

            def poll(self) -> None:
                return None

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

            def wait(self, timeout: Optional[float] = None) -> int:
                raise BG.subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0.01)

        with self.assertRaisesRegex(TimeoutError, "cleanup timed out"):
            # P1-06 safety: isolate os.killpg/os.kill/os.getpgid so fake PID 99999999 NEVER reaches host OS!
            orig_killpg = getattr(BG.os, "killpg", None)
            orig_kill = getattr(BG.os, "kill", None)
            orig_getpgid = getattr(BG.os, "getpgid", None)
            fake_sig_calls: List[tuple[str, int]] = []
            try:
                if orig_killpg is not None:
                    BG.os.killpg = lambda pg, sig: fake_sig_calls.append(("killpg", pg))  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = lambda p, sig: fake_sig_calls.append(("kill", p))  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = lambda p: p  # type: ignore[assignment]
                BG._terminate_process_tree(_UnreapableProc(), pgid=99999999, grace_s=0.05)  # type: ignore[arg-type]
            finally:
                if orig_killpg is not None:
                    BG.os.killpg = orig_killpg  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = orig_kill  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = orig_getpgid  # type: ignore[assignment]

        # 3. Verify raw-byte 65,536-byte stderr cap handles multi-byte UTF-8 floods without exceeding cap.
        with tempfile.TemporaryDirectory(prefix="maya-v2-utf8err-") as tmp:
            tmp_dir = Path(tmp)
            utf8_script = tmp_dir / "utf8_err.py"
            utf8_script.write_text(
                textwrap.dedent(
                    """
                    import sys
                    sys.stderr.buffer.write(("\\U0001f680" * 40000).encode("utf-8"))
                    sys.stderr.buffer.write(b"TAIL_MARKER_END")
                    sys.stderr.buffer.flush()
                    sys.exit(1)
                    """
                ).strip(),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "TAIL_MARKER_END"):
                BG.run_maya_core_serve_session(
                    [sys.executable, str(utf8_script)],
                    [{"max_new": 1, "prompt_ids": [1, 2, 3]}],
                    validate_cmd=False,
                )

    def test_p1_01_p1_02_p1_03_hardening(self) -> None:
        # P1-01: underscore floats, trailing newlines in GPU lists, pre-validation rounding, omitted --backend.
        for bad_cmd in (
            ["maya-core", "--serve", "--model", "m.gguf", "--spec-min-p", "0.5_0"],
            ["maya-core", "--serve", "--model", "m.gguf", "--draft-floor", "0.2_5"],
            ["maya-core", "--serve", "--model", "m.gguf", "--reserve-gb", "1_0.0"],
            ["maya-core", "--serve", "--model", "m.gguf", "--gpus", "0,1\n"],
            ["maya-core", "--serve", "--model", "m.gguf", "--layer-split", "10,10\n"],
            ["maya-core", "--serve", "--model", "m.gguf", "--eos", "0\n"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cpu", "--kv", "k8v4"],
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_cmd!r}"):
                BG.validate_maya_core_serve_cmd(bad_cmd)

        # P1-01: Omitted --backend WITHOUT --gpus defaults to CPU (rejects packed KV per q4_main.cpp:354,1095-1102),
        # while omitted --backend WITH --gpus auto-selects GPU!
        with self.assertRaisesRegex(ValueError, "omitted --backend without --gpus defaults to cpu"):
            BG.validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", "--kv", "k8v4"])
        with self.assertRaisesRegex(ValueError, "omitted --backend without --gpus defaults to cpu"):
            BG.validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", "--kv", "kvarn4", "--max-context", "2048"])
        BG.validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", "--gpus", "0", "--kv", "k8v4"])
        BG.validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", "--gpus", "0", "--kv", "kvarn4", "--max-context", "2048"])

        # Pre-validation rounding (1.00001 -> 1) and trailing newline in builder MUST fail!
        with self.assertRaisesRegex(ValueError, "spec-min-p"):
            BG.build_maya_core_serve_cmd("maya-core", "m.gguf", spec_min_p=1.00001)
        with self.assertRaisesRegex(ValueError, "newlines"):
            BG.build_maya_core_serve_cmd("maya-core", "m.gguf", gpus="0\n")

        # P1-02: requested drafting source must contribute offers (lookup-only cannot satisfy --drafting mtp!).
        with tempfile.TemporaryDirectory(prefix="maya-v2-p102r4-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            # --drafting mtp with lookup-only DP offers violates protocol (spec='mtp' has no lookup -> RuntimeError)!
            with self.assertRaisesRegex(RuntimeError, "contradictory DP draft source"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    drafting="mtp",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_LOOKUP_ONLY_DRAFT": "1"},
                )
            # --drafting mtp+lookup with lookup-only offers (ds_offered=0) MUST fail entry evaluation!
            rep_lk_only = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                drafting="mtp+lookup",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_LOOKUP_ONLY_DRAFT": "1"},
            )
            self.assertFalse(rep_lk_only.passed)
            self.assertTrue(any("ds_offered=0" in f for f in rep_lk_only.entries[0].failures))

            # Explicit --drafting off overrides --dspark / --dfly2 path!
            cmd_off_ext = BG.build_maya_core_serve_cmd(
                "maya-core", "q4.gguf", gpus=(0,), drafting="off", dspark="dspark.gguf"
            )
            self.assertEqual(BG._infer_requested_drafting(cmd_off_ext), ("off", False))
            t5060 = BG.resolve_topology("1x_rtx5060ti")
            c_q4 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
            parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
            e_off_ext_bad = BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_off_ext,
                delivered_p512_tps=c_q4.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.90,
                ceiling=c_q4,
                repeatable_parity=parity_ok,
                draft_enabled=True,
                draft_mode="dspark",
                drafts_accepted=10,
                drafts_offered=12,
                draft_source_offers={"ds_kept": 10, "ds_offered": 12, "lk_kept": 0, "lk_offered": 0},
            )
            self.assertFalse(e_off_ext_bad.passed)
            self.assertTrue(any("contradictory draft" in f for f in e_off_ext_bad.failures))

            # Configured-but-idle renders separately from 'off' in Markdown!
            rep_idle = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                drafting="mtp",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_ZERO_DRAFT_OFFERS": "1"},
            )
            md_idle = BG.format_ceiling_markdown_report(rep_idle)
            self.assertIn("idle (mtp, 0 offers)", md_idle)

        # P1-03: --k/--v override resolved KV checked against ceiling, single-card non-finite PCIe rejected, 0.001 BW valid!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_q8 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        cmd_kv_override = [
            "maya-core", "--serve", "--model", "q4.gguf", "--backend", "cuda", "--gpus", "0",
            "--kv", "q8", "--k", "f16", "--v", "f16",
        ]
        with self.assertRaisesRegex(ValueError, "cross-record KV mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_kv_override,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
            )

        bad_1card = BG.DeviceSpec(
            name="Bad1", arch="sm_120", vram_gb=16.0, vram_bw_gbps=448.0, fp16_tflops=95.0, pcie_bw_gbps=float("nan")
        )
        bad_1topo = BG.TopologySpec(
            topology_id="1x_bad", topology_group=2, label="1x Bad", devices=(bad_1card,),
            default_gpus=(0,), interconnect="single_gpu", comm_efficiency=1.0,
        )
        with self.assertRaisesRegex(ValueError, "non-positive or non-finite"):
            BG.compute_hardware_ceiling(bad_1topo, BG.MODEL_CEILING_PROFILES["qwen4moe"], bw_basis="spec_sheet")

        tiny_bw_dev = BG.DeviceSpec(
            name="TinyBW", arch="sm_120", vram_gb=16.0, vram_bw_gbps=0.001, fp16_tflops=0.001, pcie_bw_gbps=1.0
        )
        tiny_topo = BG.TopologySpec(
            topology_id="1x_tiny", topology_group=2, label="1x Tiny", devices=(tiny_bw_dev,),
            default_gpus=(0,), interconnect="single_gpu", comm_efficiency=1.0,
        )
        c_tiny = BG.compute_hardware_ceiling(tiny_topo, BG.MODEL_CEILING_PROFILES["qwen4moe"], bw_basis="spec_sheet")
        self.assertGreater(c_tiny.tg128_ceiling_tps, 0.0)
        self.assertGreater(c_tiny.p512_ceiling_tps, 0.0)

    def test_r5_p0_01_p0_02_materialized_prompt_distinctness_recall_provenance_and_8pos_spare(self) -> None:
        # P0-01: Planted key_tokens and expected_tokens MUST differ from background filler on BOTH input forms!
        filler_key_probe = {
            "probe_index": 0,
            "context_tokens": 512,
            "needle_position": 470,
            "key_tokens": (10, 11),  # appears in background filler 10..209!
            "expected_tokens": (300, 301, 302, 303),
            "query_tokens": (10, 11),
        }
        with self.assertRaisesRegex(ValueError, "filler"):
            BG.build_recall_2334_prompt(filler_key_probe)

        filler_ans_probe = {
            "probe_index": 0,
            "context_tokens": 512,
            "needle_position": 470,
            "key_tokens": (220, 221),
            "expected_tokens": (20, 21, 22, 23),  # occurs in background filler!
            "query_tokens": (220, 221),
        }
        with self.assertRaisesRegex(ValueError, "filler"):
            BG.build_recall_2334_prompt(filler_ans_probe)

        # Supplied prompt_ids where planted answer appears in background filler MUST also be rejected!
        base_probes = BG.build_recall_2334_probes(context_tokens=512, num_probes=10)
        p0_prompt = BG.build_recall_2334_prompt(base_probes[0])
        bad_bg_prompt = list(p0_prompt)
        bad_bg_prompt[0 : len(base_probes[0]["expected_tokens"])] = list(base_probes[0]["expected_tokens"])
        with self.assertRaisesRegex(ValueError, "background filler"):
            BG.validate_recall_2334_prompt(base_probes[0], bad_bg_prompt)

        # P0-01: 10 probes materializing identical prompts MUST be rejected BEFORE dispatch across BOTH input forms!
        # Construct 2 probes with different needle_position/key/expected metadata whose supplied prompt_ids are identical
        # (via overlapping non-distinct prompt content) -> rejected by validate_recall_2334_plan before dispatch.
        dup_mat_probes = [dict(p) for p in base_probes]
        for idx, p in enumerate(dup_mat_probes):
            p["prompt_ids"] = BG.build_recall_2334_prompt(p)
        # Force probe 1's supplied prompt_ids to match probe 0's materialized prompt (and plant probe 1's slices into both!).
        shared_prompt = list(dup_mat_probes[0]["prompt_ids"])
        p1 = dup_mat_probes[1]
        p1_pos = p1["needle_position"]
        p1_needle = list(p1["key_tokens"]) + list(p1["expected_tokens"])
        # Same query_tokens would be caught by duplicate query_tokens, so make distinct query_tokens at tail
        # is impossible for identical prompts unless we also verify shared_prompt fails either query or content check.
        dup_mat_probes[1]["prompt_ids"] = list(shared_prompt)
        with self.assertRaises(ValueError):
            BG.validate_recall_2334_plan(
                dup_mat_probes,
                topology="1x_rtx5060ti",
                context_tokens=512,
                release_evidence=False,
                max_context=2048,
            )

        # P0-02: Shared validate_recall_2334_plan rejects unsupported topology, < 468,000 ctx, and mismatched probe ctx!
        probes_468k = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        with self.assertRaisesRegex(ValueError, "supports_recall_2334=False"):
            BG.validate_recall_2334_plan(
                probes_468k, topology="1x_rtx5060ti", context_tokens=468000, release_evidence=True, max_context=468032
            )
        with self.assertRaisesRegex(ValueError, ">= 468000"):
            BG.validate_recall_2334_plan(
                base_probes, topology="2x_rtx5060ti", context_tokens=512, release_evidence=True, max_context=2048
            )
        mismatch_ctx_probes = [dict(p) for p in probes_468k]
        mismatch_ctx_probes[3]["context_tokens"] = 468100
        with self.assertRaisesRegex(ValueError, "does not match plan context_tokens"):
            BG.validate_recall_2334_plan(
                mismatch_ctx_probes, topology="2x_rtx5060ti", context_tokens=468000, release_evidence=True, max_context=469000
            )

        # P0-01: Diagnostic / dry_run / live_smoke recall verdicts MUST be rejected in live release mode
        # in BOTH evaluate_ceiling_entry and build_ceiling_report!
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c2x = BG.compute_hardware_ceiling(t2x, prof, kv_format="q8")
        cmd_2x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468032, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        for bad_origin in ("diagnostic", "dry_run", "live_smoke"):
            fplan_bad, cases_bad = _make_frozen_recall_cases(
                probes_468k,
                model_id="qwen4moe",
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                recall_origin=bad_origin,
            )
            v_bad_origin = BG.evaluate_recall_2334(
                cases_bad,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                frozen_plan=fplan_bad,
                release_evidence=True,
                recall_origin=bad_origin,
                model_id="qwen4moe",
            )
            with self.assertRaisesRegex(ValueError, "rejects non-live recall verdict"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe",
                    t2x,
                    cmd_2x,
                    delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                    delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                    ceiling=c2x,
                    repeatable_parity=parity_ok,
                    recall_2334=v_bad_origin,
                    vram_verified=True,
                    vram_source="serve_vram+host_probe",
                    entry_origin="live",
                    session_hardware_verification=_mock_live_session_hw(topology_id="2x_rtx5060ti", include_recall=True),
                )

        # Valid live recall provenance passes entry & report; tampered cases_binding_digest MUST be rejected!
        fplan_live, cases_live = _make_frozen_recall_cases(
            probes_468k,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="live",
            serve_cmd=cmd_2x,
        )
        v_live_ok = BG.evaluate_recall_2334(
            cases_live,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_live,
            release_evidence=True,
            recall_origin="live",
            model_id="qwen4moe",
            serve_cmd=cmd_2x,
        )
        self.assertTrue(v_live_ok.release_validated)
        self.assertTrue(v_live_ok.plan_validated)
        self.assertEqual(len(v_live_ok.plan_digest), 64)
        e_live_ok = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_2x,
            delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
            ceiling=c2x,
            repeatable_parity=parity_ok,
            recall_2334=v_live_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=_mock_live_session_hw(
                topology_id="2x_rtx5060ti", include_recall=True, recall_verdict=v_live_ok, serve_cmd=cmd_2x
            ),
        )
        self.assertTrue(e_live_ok.passed)
        rep_live = BG.build_ceiling_report([e_live_ok], mode="live")
        self.assertTrue(rep_live.passed)

        v_tampered = BG.Recall2334Verdict(**{**v_live_ok.__dict__, "cases_binding_digest": "0" * 64})
        with self.assertRaisesRegex(ValueError, "cases_binding_digest does not match"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_2x,
                delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                ceiling=c2x,
                repeatable_parity=parity_ok,
                recall_2334=v_tampered,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=_mock_live_session_hw(
                    topology_id="2x_rtx5060ti", include_recall=True, recall_verdict=v_live_ok, serve_cmd=cmd_2x
                ),
            )

        # P0-02: Default preflight spare budget is 8 positions for EVERY request (including speed 512+1 / 128+128)!
        with tempfile.TemporaryDirectory(prefix="maya-v2-spare8-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            gen_log = tmp_dir / "gen_spare.log"

            # Speed preflight in run_6topo_ceiling_live MUST reject max_context=520 for 512+1 (needs 512+1+8=521)!
            with self.assertRaisesRegex(ValueError, "521"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    max_context=520,
                    p512_tokens=512,
                    tg128_prompt_tokens=128,
                    tg128_gen_tokens=128,
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                )
            # Speed preflight MUST also reject max_context=263 for 128+128 (needs 128+128+8=264)!
            with self.assertRaisesRegex(ValueError, "264"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    max_context=263,
                    p512_tokens=64,
                    tg128_prompt_tokens=128,
                    tg128_gen_tokens=128,
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                )
            # run_maya_core_serve_session defaults min_spare_context=8 even when omitted!
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")
            with self.assertRaisesRegex(RuntimeError, "spare=8"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10] * 512}],  # min_spare_context omitted -> defaults to 8 -> needs 521!
                    env={"MOCK_READY_CTX": "520", "MOCK_LOG_GEN": str(gen_log)},
                    cmd_prefix_len=len(mock_bin),
                )
            self.assertFalse(gen_log.exists(), "GEN was dispatched despite READY 520 < 512+1+8=521")

            # Passing min_spare_context < 8 MUST raise ValueError!
            with self.assertRaisesRegex(ValueError, "min_spare_context"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10] * 512, "min_spare_context": 0}],
                    cmd_prefix_len=len(mock_bin),
                )

            # READY 521 satisfies 512+1+8=521 cleanly!
            res_521 = BG.run_maya_core_serve_session(
                cmd,
                [{"max_new": 1, "prompt_ids": [10] * 512}],
                env={"MOCK_READY_CTX": "521"},
                cmd_prefix_len=len(mock_bin),
            )
            self.assertEqual(len(res_521), 1)
            self.assertEqual(res_521[0].prompt_tokens, 512)

    def test_r5_p0_07_engine_file_selection_u16_splits_model_rows_and_measured_release(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r5p007-") as tmp:
            tmp_dir = Path(tmp)

            # 1. Engine file selection order (q4_main.cpp:1789-1794, inspect.cpp:169-235):
            #    FITQ > EXL3 (is_ds4_exl3_config) > valid .gguf_file pointer > first shards > .gguf before .gguf_file > lexical!
            # 1a. FITQ beats EXL3 and GGUF in same directory!
            d_fitq = tmp_dir / "fitq_wins"
            d_fitq.mkdir()
            (d_fitq / "model.fitq").write_bytes(b"FITQ" + b"\x00" * 1024)
            (d_fitq / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3"}}),
                encoding="utf-8",
            )
            (d_fitq / "model.safetensors").write_bytes(b"S" * 4096)
            _write_minimal_gguf(d_fitq / "aaa.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=2048)
            f_fitq, first_g = BG.resolve_checkpoint_files(d_fitq)
            self.assertEqual([p.name for p in f_fitq], ["model.fitq"])
            self.assertIsNone(first_g)

            # 1b. Non-DS4-EXL3 safetensors does NOT hijack a GGUF directory!
            d_non_exl3 = tmp_dir / "non_exl3_dir"
            d_non_exl3.mkdir()
            (d_non_exl3 / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
            (d_non_exl3 / "weights.safetensors").write_bytes(b"S" * 8192)
            _write_minimal_gguf(d_non_exl3 / "target.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=2048)
            f_ne, g_ne = BG.resolve_checkpoint_files(d_non_exl3)
            self.assertEqual([p.name for p in f_ne], ["target.gguf"])
            self.assertEqual(g_ne, d_non_exl3 / "target.gguf")

            # 1c. Invalid .gguf_file pointer falls through to GGUF candidates (first shard beats loose model)!
            d_badptr = tmp_dir / "bad_ptr_fallthrough"
            d_badptr.mkdir()
            (d_badptr / ".gguf_file").write_text("nonexistent.gguf\n", encoding="utf-8")
            _write_minimal_gguf(d_badptr / "aaa_loose.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=1024)
            s1 = d_badptr / "zzz-00001-of-00002.gguf"
            s2 = d_badptr / "zzz-00002-of-00002.gguf"
            _write_minimal_gguf(s1, [("general.architecture", "str", "qwen4exp"), ("split.no", "u16", 0), ("split.count", "u16", 2)], pad_bytes=1024)
            _write_minimal_gguf(s2, [("split.no", "u16", 1), ("split.count", "u16", 2)], pad_bytes=1024)
            f_bp, g_bp = BG.resolve_checkpoint_files(d_badptr)
            self.assertEqual([p.name for p in f_bp], [s1.name, s2.name])
            self.assertEqual(g_bp, s1)

            # 2. Strict u16 split metadata (q4_gguf.cpp:818-861): u32 split keys MUST be rejected!
            d_u32 = tmp_dir / "u32_split_bad"
            d_u32.mkdir()
            u32_s1 = d_u32 / "bad-00001-of-00002.gguf"
            u32_s2 = d_u32 / "bad-00002-of-00002.gguf"
            _write_minimal_gguf(u32_s1, [("general.architecture", "str", "qwen4exp"), ("split.no", "u32", 0), ("split.count", "u32", 2)], pad_bytes=1024)
            _write_minimal_gguf(u32_s2, [("split.no", "u32", 1), ("split.count", "u32", 2)], pad_bytes=1024)
            with self.assertRaisesRegex(ValueError, "u16"):
                BG.resolve_checkpoint_files(u32_s1)

            # 3. Derive actual main row bytes and layer counts per model from GGUF arrays:
            #    glm53 45-layer with rope.dimension_count=0, kv_lora_rank=512, per-layer head_count_kv array -> 11 attn layers, 1024 B/row!
            glm_gguf = tmp_dir / "glm53-45l-Q4_K_M.gguf"
            kv_heads_45 = [2 if (i % 4 == 3) else 0 for i in range(45)]
            self.assertEqual(sum(1 for h in kv_heads_45 if h > 0), 11)
            _write_minimal_gguf(
                glm_gguf,
                [
                    ("general.architecture", "str", "glm5-next"),
                    ("glm5-next.block_count", "u32", 45),
                    ("glm5-next.embedding_length", "u32", 4096),
                    ("glm5-next.attention.kv_lora_rank", "u32", 512),
                    ("glm5-next.rope.dimension_count", "u32", 0),
                    ("glm5-next.attention.head_count_kv", "u32_arr", kv_heads_45),
                ],
                pad_bytes=4096,
            )
            prof_glm = BG.derive_model_ceiling_profile_from_file("glm53", glm_gguf, kv_format="q8")
            self.assertEqual(prof_glm.n_layers, 45)
            self.assertEqual(prof_glm.n_attn_layers, 11)
            self.assertEqual(prof_glm.kv_rope_dim, 0)
            self.assertAlmostEqual(prof_glm.kv_layer_bytes_per_tok("q8"), 1024.0, places=4)
            self.assertEqual(prof_glm.kv_bytes_per_tok, 11 * 1024)

            #    ds4 with attention.key_length=512, rope.dimension_count=64, kv_source_layers=[2,8,14,20] -> 4 KV source layers, 380 B MLA_FP4!
            ds4_gguf = tmp_dir / "ds4-Q4_K_M.gguf"
            _write_minimal_gguf(
                ds4_gguf,
                [
                    ("general.architecture", "str", "deepseek41"),
                    ("deepseek41.block_count", "u32", 40),
                    ("deepseek41.embedding_length", "u32", 5120),
                    ("deepseek41.attention.key_length", "u32", 512),
                    ("deepseek41.rope.dimension_count", "u32", 64),
                    ("deepseek41.attention.kv_source_layers", "u32_arr", [2, 8, 14, 20]),
                ],
                pad_bytes=4096,
            )
            prof_ds4 = BG.derive_model_ceiling_profile_from_file("ds4", ds4_gguf, kv_format="mla_fp4")
            self.assertEqual(prof_ds4.n_attn_layers, 4)
            self.assertEqual(prof_ds4.kv_rope_dim, 64)
            self.assertAlmostEqual(prof_ds4.kv_layer_bytes_per_tok("mla_fp4"), 380.0, places=4)
            self.assertAlmostEqual(prof_ds4.kv_layer_bytes_per_tok("q8"), 516.0, places=4)
            self.assertAlmostEqual(prof_ds4.kv_layer_bytes_per_tok("fp8"), 528.0, places=4)

        # 4. Measured calibration MUST NEVER silently substitute spec-sheet BW for uncalibrated devices!
        uncal_dev = BG.DeviceSpec(
            name="UncalGPU", arch="sm_120", vram_gb=16.0, vram_bw_gbps=448.0, fp16_tflops=95.0, pcie_bw_gbps=32.0,
            measured_d2d_bw_gbps=0.0,
        )
        uncal_topo = BG.TopologySpec(
            topology_id="1x_uncal", topology_group=2, label="1x Uncal", devices=(uncal_dev,),
            default_gpus=(0,), interconnect="single_gpu", comm_efficiency=1.0,
        )
        with self.assertRaisesRegex(ValueError, "lacks measured D2D calibration"):
            BG.compute_hardware_ceiling(uncal_topo, BG.MODEL_CEILING_PROFILES["qwen4moe"], bw_basis="measured_calibration")

        # 5. Release verdicts reject spec_sheet basis UNLESS independent shipping parity is verified!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        prof_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_spec = BG.compute_hardware_ceiling(t5060, prof_q4, kv_format="q8", bw_basis="spec_sheet")
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        with self.assertRaisesRegex(ValueError, "bw_basis='measured_calibration' or verified independent"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q4,
                delivered_p512_tps=c_spec.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_spec.tg128_ceiling_tps * 0.90,
                ceiling=c_spec,
                repeatable_parity=parity_ok,
                release_evidence=True,
            )
        # With verified independent workload-matched shipping parity (>= 1.0), spec_sheet release verdict PASSES!
        ship_ev = _make_shipping_parity_evidence(
            model_id="qwen4moe",
            topology_id=t5060.topology_id,
            ceiling=c_spec,
            delivered_p512_tps=c_spec.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_spec.tg128_ceiling_tps * 0.90,
            ratio=1.05,
            serve_cmd=cmd_q4,
        )
        e_ship = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_spec.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_spec.tg128_ceiling_tps * 0.90,
            ceiling=c_spec,
            repeatable_parity=parity_ok,
            release_evidence=True,
            shipping_parity_verified=True,
            shipping_parity_ratio=1.05,
            shipping_parity_evidence=ship_ev,
        )
        self.assertTrue(e_ship.passed)
        rep_ship = BG.build_ceiling_report([e_ship], mode="dry_run")
        self.assertTrue(rep_ship.passed)

    def test_r5_p0_08_nameless_native_vram_corroboration_conflicts_and_release_identity_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r5p008-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)

            # 1. Nameless native VRAM row through FULL validator WITHOUT host corroboration -> vram_verified=False!
            rep_uncorr = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                smoke_mode=True,
                probe_host_on_empty_vram=False,
            )
            self.assertTrue(rep_uncorr.passed)
            self.assertFalse(rep_uncorr.entries[0].vram_verified)
            self.assertEqual(rep_uncorr.entries[0].vram_source, "serve_vram_uncorroborated")

            # 2. Nameless native VRAM row WITH matching host_gpus -> vram_verified=True ('serve_vram+host_probe')!
            rep_corr = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
            )
            self.assertTrue(rep_corr.passed)
            self.assertTrue(rep_corr.entries[0].vram_verified)
            self.assertEqual(rep_corr.entries[0].vram_source, "serve_vram+host_probe")

            # 3. Same 16 GB capacity but WRONG card model (RTX 4060 Ti != RTX 5060 Ti) MUST FAIL!
            wrong_card_host = [
                {
                    "runtime_index": 0,
                    "pci": "0000:01:00.0",
                    "total_bytes": 16682713088,
                    "name": "NVIDIA GeForce RTX 4060 Ti",
                    "backend": "cuda",
                }
            ]
            with self.assertRaisesRegex(RuntimeError, "card type mismatch"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=wrong_card_host,
                )

            # 4. Incompatible backend on host probe ('hip' vs NVIDIA sm_120) MUST FAIL!
            wrong_be_host = [
                {
                    "runtime_index": 0,
                    "pci": "0000:01:00.0",
                    "total_bytes": 16682713088,
                    "name": "NVIDIA GeForce RTX 5060 Ti",
                    "backend": "hip",
                }
            ]
            with self.assertRaisesRegex(RuntimeError, "backend mismatch"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=wrong_be_host,
                )

            # 5. Conflicting engine_kind vs arch MUST FAIL!
            with self.assertRaisesRegex(RuntimeError, "conflicting loaded model identity"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={"MOCK_ENGINE_KIND": "qwen4moe", "MOCK_ARCH": "deepseek41"},
                )

            # 6. ik2 conflicting hidden widths (4608d second variant and bogus 4096d) MUST FAIL!
            for bad_width in (4608, 4096):
                ik2_badw = tmp_dir / f"ik2-w{bad_width}.gguf"
                _write_minimal_gguf(
                    ik2_badw,
                    [
                        ("general.architecture", "str", "inkling2"),
                        ("inkling2.block_count", "u32", 24),
                        ("inkling2.embedding_length", "u32", bad_width),
                    ],
                    pad_bytes=4096,
                )
                with self.assertRaisesRegex(ValueError, "2304"):
                    BG.derive_model_ceiling_profile_from_file("ik2", ik2_badw)

        # 7. Unverified VRAM or variant identity MUST NEVER pass in a live release entry/report!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_q4 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))

        e_unver_vram = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_q4.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.90,
            ceiling=c_q4,
            repeatable_parity=parity_ok,
            vram_verified=False,
            vram_source="serve_vram_uncorroborated",
            entry_origin="live",
            session_hardware_verification=_mock_live_session_hw(
                vram_verified=False, vram_source="serve_vram_uncorroborated"
            ),
        )
        self.assertFalse(e_unver_vram.passed)
        self.assertTrue(any("unverified hardware/VRAM identity" in f for f in e_unver_vram.failures))
        rep_unver = BG.build_ceiling_report([e_unver_vram], mode="live")
        self.assertFalse(rep_unver.passed)

        e_unver_var = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_q4.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q4.tg128_ceiling_tps * 0.90,
            ceiling=c_q4,
            repeatable_parity=parity_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            variant_verified=False,
            entry_origin="live",
            session_hardware_verification=_mock_live_session_hw(variant_verified=False),
        )
        self.assertFalse(e_unver_var.passed)
        self.assertTrue(any("unverified model variant identity" in f for f in e_unver_var.failures))

    def test_r5_p0_09_startup_once_trailing_neg_tok_surplus_cols_empty_eos_and_native_midblock_stop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r5p009-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            # 1. Out-of-request T line before READY MUST be rejected (never replayed into request #0!).
            with self.assertRaisesRegex(RuntimeError, "out-of-request"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_PRE_READY_T": "1"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 2. Trailing response emitted after QUIT completion MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, "trailing response after completion"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_POST_QUIT_LINE": "T 99"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 3. Negative token ID, surplus T column, and surplus DONE column MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, "invalid negative|nonnegative|non-negative"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "neg_token_id"},
                    cmd_prefix_len=len(mock_bin),
                )
            with self.assertRaisesRegex(RuntimeError, "surplus|malformed T"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "surplus_t_col"},
                    cmd_prefix_len=len(mock_bin),
                )
            with self.assertRaisesRegex(RuntimeError, r"expected 5\.\.10 fields"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "surplus_done_col"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 4. finish='stop' with empty end-set evidence MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, "no active end-set evidence"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 4, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "stop_empty_eos", "MOCK_INFO_EOS": ""},
                    cmd_prefix_len=len(mock_bin),
                )

            # 5. CLI --eos disagreeing with INFO eos= (no blind CLI override!) MUST be rejected!
            cmd_eos0 = BG.build_maya_core_serve_cmd(
                mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8", eos=(0,)
            )
            with self.assertRaisesRegex(RuntimeError, "end-set mismatch"):
                BG.run_maya_core_serve_session(
                    cmd_eos0,
                    [{"max_new": 2, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_INFO_EOS": "556,558"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 6. Native mid-block speculative stop (gpu_model.cpp:9473-9488, q4_serve.cpp:2266-2386):
            #    generated=2, max_new=10, accepted=4, finish='stop', spec='dspark', rounds=0 MUST BE ACCEPTED!
            res_mid = BG.run_maya_core_serve_session(
                cmd,
                [{"max_new": 10, "prompt_ids": [10, 11, 12]}],
                env={
                    "MOCK_FAULT": "native_midblock_stop",
                    "MOCK_INFO_SPEC": "dspark",
                    "MOCK_INFO_MTP": "1",
                    "MOCK_INFO_LOOKUP": "0",
                },
                cmd_prefix_len=len(mock_bin),
            )
            self.assertEqual(len(res_mid), 1)
            self.assertEqual(res_mid[0].finish, "stop")
            self.assertEqual(res_mid[0].generated, 2)
            self.assertEqual(res_mid[0].drafts_accepted, 4)

            #    Impossible mid-block count (accepted=5 > max_new - 2 = 4 when max_new=6) MUST STILL BE REJECTED!
            with self.assertRaisesRegex(RuntimeError, "impossible draft counts"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 6, "prompt_ids": [10, 11, 12]}],
                    env={
                        "MOCK_FAULT": "native_midblock_impossible",
                        "MOCK_INFO_SPEC": "dspark",
                        "MOCK_INFO_MTP": "1",
                        "MOCK_INFO_LOOKUP": "0",
                    },
                    cmd_prefix_len=len(mock_bin),
                )

    def test_r5_p0_10_windows_suspended_job_handle_safety_fallback_failure_and_short_writes(self) -> None:
        # 1. Suspended creation -> AssignProcessToJobObject -> ResumeThread, verifying zero handle leaks on EVERY error path!
        def _run_spawn_scenario(*, fail_at: Optional[str] = None) -> Tuple[List[str], set[int], List[str]]:
            import ctypes

            events: List[str] = []
            open_handles: set[int] = set()
            proc_actions: List[str] = []
            next_h = [0x100]

            def _alloc(tag: str) -> int:
                h = next_h[0]
                next_h[0] += 1
                open_handles.add(h)
                events.append(f"alloc:{tag}:{h}")
                return h

            class _FakeKernel32:
                def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                    if fail_at == "create_job":
                        return 0
                    return _alloc("job")

                def SetInformationJobObject(self, handle: int, info_class: int, ptr: Any, size: int) -> int:
                    events.append("SetInformationJobObject")
                    return 0 if fail_at == "set_info" else 1

                def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                    events.append("AssignProcessToJobObject")
                    return 0 if fail_at == "assign" else 1

                def CreateToolhelp32Snapshot(self, flags: int, pid: int) -> int:
                    events.append("CreateToolhelp32Snapshot")
                    if fail_at == "snapshot":
                        return -1
                    return _alloc("snap")

                def Thread32First(self, snap: int, entry_ptr: Any) -> int:
                    events.append("Thread32First")
                    obj = entry_ptr._obj
                    obj.th32OwnerProcessID = 4242
                    obj.th32ThreadID = 777
                    return 1

                def Thread32Next(self, snap: int, entry_ptr: Any) -> int:
                    return 0

                def OpenThread(self, access: int, inherit: bool, tid: int) -> int:
                    events.append("OpenThread")
                    if fail_at == "open_thread":
                        return 0
                    return _alloc("thread")

                def ResumeThread(self, h_thr: int) -> int:
                    events.append("ResumeThread")
                    if fail_at == "resume":
                        return 0xFFFFFFFF
                    return 1

                def TerminateJobObject(self, handle: int, code: int) -> int:
                    events.append("TerminateJobObject")
                    return 1

                def CloseHandle(self, handle: int) -> int:
                    events.append(f"CloseHandle:{handle}")
                    open_handles.discard(handle)
                    return 1

            class _FakePipe:
                def __init__(self, name: str) -> None:
                    self.name = name

                def close(self) -> None:
                    proc_actions.append(f"close_{self.name}")

            class _FakeProc:
                def __init__(self, cmd: Any, **kwargs: Any) -> None:
                    events.append(f"Popen:flags={kwargs.get('creationflags', 0)}")
                    if not (kwargs.get("creationflags", 0) & BG._CREATE_SUSPENDED):
                        raise AssertionError("CREATE_SUSPENDED was NOT passed to Popen!")
                    if fail_at == "popen":
                        raise OSError("spawn failed")
                    self.pid = 4242
                    self._handle = 0x999
                    self._dead = False
                    self.stdin = _FakePipe("stdin")
                    self.stdout = _FakePipe("stdout")
                    self.stderr = _FakePipe("stderr")

                def poll(self) -> Optional[int]:
                    return 0 if self._dead else None

                def kill(self) -> None:
                    proc_actions.append("kill")
                    self._dead = True

                def wait(self, timeout: Optional[float] = None) -> int:
                    proc_actions.append("wait")
                    self._dead = True
                    return 0

            class _FakeTaskkillOk:
                returncode = 0
                stdout = b""
                stderr = b""

            proc, job = BG._spawn_windows_process_in_job(
                ["fake.exe", "--serve"],
                {"stdin": -1, "stdout": -1, "stderr": -1},
                kernel32=_FakeKernel32(),
                popen_fn=_FakeProc,
                _run_fn=lambda *a, **kw: _FakeTaskkillOk(),
            )
            # Close job cleanly at end of success case
            job.close()
            return events, open_handles, proc_actions

        events_ok, leaked_ok, _ = _run_spawn_scenario(fail_at=None)
        self.assertEqual(leaked_ok, set(), f"leaked handles on success: {leaked_ok}")
        # Verify AssignProcessToJobObject happens BEFORE ResumeThread!
        self.assertLess(events_ok.index("AssignProcessToJobObject"), events_ok.index("ResumeThread"))

        for fault_point in ("set_info", "popen", "assign", "snapshot", "open_thread", "resume"):
            with self.assertRaises(OSError, msg=f"fail_at={fault_point} must raise OSError"):
                _run_spawn_scenario(fail_at=fault_point)

        # Verify handle-leak check explicitly on failure paths using direct assertion wrapper:
        for fault_point in ("set_info", "assign", "open_thread", "resume"):
            leaked_tracker: set[int] = set()
            next_h2 = [0x200]

            class _TrackK32:
                def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                    h = next_h2[0]
                    next_h2[0] += 1
                    leaked_tracker.add(h)
                    return h

                def SetInformationJobObject(self, h: int, ic: int, p: Any, sz: int) -> int:
                    return 0 if fault_point == "set_info" else 1

                def AssignProcessToJobObject(self, h: int, ph: int) -> int:
                    return 0 if fault_point == "assign" else 1

                def CreateToolhelp32Snapshot(self, flags: int, pid: int) -> int:
                    h = next_h2[0]
                    next_h2[0] += 1
                    leaked_tracker.add(h)
                    return h

                def Thread32First(self, snap: int, entry_ptr: Any) -> int:
                    entry_ptr._obj.th32OwnerProcessID = 5555
                    entry_ptr._obj.th32ThreadID = 888
                    return 1

                def Thread32Next(self, snap: int, entry_ptr: Any) -> int:
                    return 0

                def OpenThread(self, access: int, inherit: bool, tid: int) -> int:
                    if fault_point == "open_thread":
                        return 0
                    h = next_h2[0]
                    next_h2[0] += 1
                    leaked_tracker.add(h)
                    return h

                def ResumeThread(self, h_thr: int) -> int:
                    return 0xFFFFFFFF if fault_point == "resume" else 1

                def TerminateJobObject(self, h: int, code: int) -> int:
                    return 1

                def CloseHandle(self, h: int) -> int:
                    leaked_tracker.discard(h)
                    return 1

            class _MiniProc:
                def __init__(self, cmd: Any, **kw: Any) -> None:
                    self.pid = 5555
                    self._handle = 0x777
                    self.stdin = None
                    self.stdout = None
                    self.stderr = None

                def poll(self) -> Optional[int]:
                    return 0

                def kill(self) -> None:
                    pass

                def wait(self, timeout: Optional[float] = None) -> int:
                    return 0

            class _MiniTaskkillOk:
                returncode = 0
                stdout = b""
                stderr = b""

            with self.assertRaises(OSError):
                BG._spawn_windows_process_in_job(
                    ["fake.exe"],
                    {},
                    kernel32=_TrackK32(),
                    popen_fn=_MiniProc,
                    _run_fn=lambda *a, **kw: _MiniTaskkillOk(),
                )
            self.assertEqual(leaked_tracker, set(), f"handle leak on {fault_point}: {leaked_tracker}")

        # 2. Windows fallback tree-termination failure MUST surface even if leader already exited (poll() == 0)!
        class _ExitedLeader:
            pid = 12345

            def poll(self) -> int:
                return 0

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

            def wait(self, timeout: Optional[float] = None) -> int:
                return 0

        class _FailedTaskkillResult:
            returncode = 128
            stderr = b"ERROR: Access is denied."
            stdout = b""

        with self.assertRaisesRegex(RuntimeError, "fallback tree-termination failed"):
            BG._terminate_process_tree(
                _ExitedLeader(),  # type: ignore[arg-type]
                win_job=None,
                _platform_name="nt",
                _run_fn=lambda *a, **kw: _FailedTaskkillResult(),
            )
        with self.assertRaisesRegex(RuntimeError, "fallback tree-termination failed"):
            BG._terminate_process_tree(
                _ExitedLeader(),  # type: ignore[arg-type]
                win_job=None,
                _platform_name="nt",
                _run_fn=lambda *a, **kw: (_ for _ in ()).throw(OSError("taskkill missing")),
            )

        # 3. _write_all_unbuffered loops short writes within ONE deadline and rejects zero progress!
        class _ShortWriteStream:
            def __init__(self, chunk_size: int = 3, zero_at: Optional[int] = None, delay_s: float = 0.0) -> None:
                self.buf = bytearray()
                self.chunk_size = chunk_size
                self.zero_at = zero_at
                self.delay_s = delay_s
                self.calls = 0
                self.flushed = False

            def write(self, data: memoryview) -> Optional[int]:
                self.calls += 1
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                if self.zero_at is not None and self.calls == self.zero_at:
                    return 0
                n = min(len(data), self.chunk_size)
                self.buf.extend(data[:n])
                return n

            def flush(self) -> None:
                self.flushed = True

        s_ok = _ShortWriteStream(chunk_size=3)
        BG._write_all_unbuffered(s_ok, b"GEN 1 10,11,12\n", time.monotonic() + 2.0)
        self.assertEqual(bytes(s_ok.buf), b"GEN 1 10,11,12\n")
        self.assertGreater(s_ok.calls, 1)
        self.assertTrue(s_ok.flushed)

        s_zero = _ShortWriteStream(chunk_size=3, zero_at=2)
        with self.assertRaisesRegex(OSError, "zero progress"):
            BG._write_all_unbuffered(s_zero, b"GEN 1 10,11,12\n", time.monotonic() + 2.0)

        s_slow = _ShortWriteStream(chunk_size=2, delay_s=0.05)
        with self.assertRaisesRegex(TimeoutError, "deadline expired"):
            BG._write_all_unbuffered(s_slow, b"0123456789ABCDEF", time.monotonic() + 0.08)

    def test_r5_p1_01_p1_02_p1_03_defaults_whitespace_mtp_priority_breakdown_implicit_kv_and_finiteness(self) -> None:
        # P1-01: Remove whitespace stripping on --spec-min-p and --kv-tail (strict from_chars / full-consumption)!
        for bad_ws in (
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--spec-min-p", " 0.5"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--spec-min-p", "0.5 "],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--kv", "q8", "--kv-tail", " 128"],
            ["maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--kv", "q8", "--kv-tail", "128 "],
        ):
            with self.assertRaises(ValueError, msg=f"whitespace arg must fail: {bad_ws!r}"):
                BG.validate_maya_core_serve_cmd(bad_ws)

        # P1-02: Engine MTP-first priority (--mtp > --dfly2 > --dspark)!
        cmd_mtp_vs_dfly2 = [
            "maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "0",
            "--mtp", "mtp.gguf", "--dfly2", "dfly2.gguf", "--dspark", "dspark.gguf",
        ]
        self.assertEqual(BG._infer_requested_drafting(cmd_mtp_vs_dfly2), ("mtp", True))
        cmd_dfly2_vs_dspark = [
            "maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "0",
            "--dfly2", "dfly2.gguf", "--dspark", "dspark.gguf",
        ]
        self.assertEqual(BG._infer_requested_drafting(cmd_dfly2_vs_dspark), ("dfly2", True))
        cmd_dspark_lookup = [
            "maya-core", "--serve", "--model", "m.gguf", "--backend", "cuda", "--gpus", "0",
            "--drafting", "lookup", "--dspark", "dspark.gguf",
        ]
        self.assertEqual(BG._infer_requested_drafting(cmd_dspark_lookup), ("dspark+lookup", True))

        # P1-02: Incomplete DP breakdown and contradictory startup INFO spec/mtp/lookup MUST FAIL!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r5p102-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            with self.assertRaisesRegex(RuntimeError, "incomplete DP draft source breakdown"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 2, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "incomplete_dp"},
                    cmd_prefix_len=len(mock_bin),
                )

            for bad_info_env in (
                {"MOCK_INFO_SPEC": "off", "MOCK_INFO_MTP": "1", "MOCK_INFO_LOOKUP": "0"},
                {"MOCK_INFO_SPEC": "mtp", "MOCK_INFO_MTP": "1", "MOCK_INFO_LOOKUP": "1"},
                {"MOCK_INFO_SPEC": "dspark", "MOCK_INFO_MTP": "0", "MOCK_INFO_LOOKUP": "0"},
            ):
                with self.assertRaisesRegex(RuntimeError, "contradictory startup INFO drafting"):
                    BG.run_6topo_ceiling_live(
                        binary=mock_bin,
                        model_path=fake_model,
                        model_id="qwen4moe",
                        topology_id="1x_rtx5060ti",
                        smoke_mode=True,
                        host_gpus=_mock_host_5060((0,)),
                        env=bad_info_env,
                    )

        # P1-03: Omitted implicit f16 KV mismatch, native tail suffix mismatch, missing session backing, and summed overflow!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_q8 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))

        # Omitted --kv defaults to implicit f16, which MUST fail against ceiling kv_format='q8'!
        cmd_no_kv = ["maya-core", "--serve", "--model", "q4.gguf", "--backend", "cuda", "--gpus", "0"]
        with self.assertRaisesRegex(ValueError, "cross-record KV mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_no_kv,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
            )

        # Native KVarN tail mismatch (--kv kvarn4 --kv-tail 256 vs ceiling kv_format='kvarn4' default tail 128)!
        c_k4 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="kvarn4")
        cmd_k4_t256 = [
            "maya-core", "--serve", "--model", "q4.gguf", "--backend", "cuda", "--gpus", "0",
            "--max-context", "2048", "--kv", "kvarn4", "--kv-tail", "256",
        ]
        with self.assertRaisesRegex(ValueError, "cross-record KV tail mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_k4_t256,
                delivered_p512_tps=c_k4.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_k4.tg128_ceiling_tps * 0.90,
                ceiling=c_k4,
                repeatable_parity=parity_ok,
            )

        # Live origin WITHOUT session_hardware_verification backing MUST be rejected!
        cmd_q8 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        with self.assertRaisesRegex(ValueError, "session_hardware_verification backing"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=None,
            )

        # Overflowed summed aggregates in TopologySpec (1e308 + 1e308 -> inf) MUST be rejected!
        huge_dev = BG.DeviceSpec(
            name="HugeGPU", arch="sm_120", vram_gb=1e308, vram_bw_gbps=1e308, fp16_tflops=1e308, pcie_bw_gbps=32.0,
            measured_d2d_bw_gbps=1e308,
        )
        huge_topo = BG.TopologySpec(
            topology_id="2x_huge", topology_group=3, label="2x Huge", devices=(huge_dev, huge_dev),
            default_gpus=(0, 1), interconnect="pcie", comm_efficiency=0.9,
        )
        with self.assertRaisesRegex(ValueError, "must be finite"):
            BG.compute_hardware_ceiling(huge_topo, BG.MODEL_CEILING_PROFILES["qwen4moe"])

        # Schema-1 build_gate_report summed aggregate finiteness guard (200 * 1e306 overflows fsum -> FAIL)!
        s1_ovf_cell = BG.CellGateResult(
            model="qwen4moe",
            cell_id="tg128_p1_draft_off",
            kind="tg",
            metric="decode_tps",
            parallel=1,
            draft="off",
            pattern="abba",
            run_order=("legacy", "core", "core", "legacy"),
            legacy_samples=(1.0, 1.0),
            core_samples=(1e306, 1e306),
            legacy_median_tps=1.0,
            core_median_tps=1e306,
            ratio=1e306,
            min_ratio=0.95,
            passed=True,
            tokens_match=True,
            failures=(),
        )
        rep_s1_ovf = BG.build_gate_report([s1_ovf_cell] * 200, require_all_models=False)
        self.assertFalse(rep_s1_ovf.passed)
        self.assertEqual(rep_s1_ovf.aggregate_mean_ratio, 0.0)

    def test_r6_p0_01_frozen_plan_mixed_form_dup_reuse_tamper_live_release_and_query_key_answer(self) -> None:
        # 1. Mixed-form duplicate prompt (probe 0 built without prompt_ids, probe 1 supplied WITH prompt_ids
        #    materializing the EXACT same prompt despite distinct index/pos/key/expected/query metadata) -> REJECTED!
        p0 = {
            "probe_index": 0,
            "context_tokens": 512,
            "needle_position": 470,
            "key_tokens": (220, 221),
            "expected_tokens": (300, 301),
            "query_tokens": (220, 221),
        }
        p0_prompt = BG.build_recall_2334_prompt(p0)
        p1_mixed = {
            "probe_index": 1,
            "context_tokens": 512,
            "needle_position": 471,
            "key_tokens": (221,),
            "expected_tokens": (300,),
            "query_tokens": (221,),
            "prompt_ids": list(p0_prompt),
        }
        # Confirm probe 1 passes individual prompt validation on its own, yet mixed-form dedup catches it!
        self.assertEqual(BG.validate_recall_2334_prompt(p1_mixed, p1_mixed["prompt_ids"]), p0_prompt)
        with self.assertRaisesRegex(ValueError, "indistinguishable planned probes: materialized prompt content"):
            BG.freeze_recall_2334_plan(
                [p0, p1_mixed],
                topology="1x_rtx5060ti",
                context_tokens=512,
                release_evidence=False,
                max_context=2048,
                model_id="qwen4moe",
                recall_origin="live_smoke",
            )

        # 2. query_tokens leaking answer OR unrelated to key_tokens MUST be rejected!
        bad_leak = dict(p0, query_tokens=(220, 221, 300))
        with self.assertRaisesRegex(ValueError, "answers must be excluded"):
            BG.build_recall_2334_prompt(bad_leak)
        bad_unrelated = dict(p0, query_tokens=(298, 299))
        with self.assertRaisesRegex(ValueError, "does not reference planted key_tokens"):
            BG.build_recall_2334_prompt(bad_unrelated)

        # 3. Post-dispatch caller mutation of input probes cannot alter frozen plan!
        probes_468k = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        mutable_probes = [dict(p) for p in probes_468k]
        fplan_dry, cases_dry = _make_frozen_recall_cases(
            mutable_probes,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
        )
        orig_digest = fplan_dry.plan_digest
        orig_p0_digest = fplan_dry.probes[0].prompt_digest
        mutable_probes[0]["expected_tokens"] = (999, 998, 997, 996)
        mutable_probes.clear()
        self.assertEqual(fplan_dry.plan_digest, orig_digest)
        self.assertEqual(fplan_dry.probes[0].prompt_digest, orig_p0_digest)

        # 4. Dry case reuse under another plan, another model, or another origin -> REJECTED!
        alt_probes = [dict(p) for p in probes_468k]
        alt_probes[0]["needle_position"] = alt_probes[0]["needle_position"] + 1
        with self.assertRaisesRegex(ValueError, "needle_position|sent_prompt_digest"):
            BG.evaluate_recall_2334(
                cases_dry,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                planned_probes=alt_probes,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="qwen4moe",
            )
        with self.assertRaisesRegex(ValueError, "model_id|model mismatch"):
            BG.evaluate_recall_2334(
                cases_dry,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="mla_fp4",
                planned_probes=probes_468k,
                release_evidence=True,
                recall_origin="dry_run",
                model_id="ds4",
            )
        with self.assertRaisesRegex(ValueError, "case_origin|origin"):
            BG.evaluate_recall_2334(
                cases_dry,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                planned_probes=probes_468k,
                release_evidence=True,
                recall_origin="live",
                model_id="qwen4moe",
            )

        # 5. Forged nonempty plan_digest & tampered matched/summary flags REJECTED at BOTH entry AND report!
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c2x = BG.compute_hardware_ceiling(t2x, prof, kv_format="q8")
        cmd_2x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468032, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        fplan_live, cases_live = _make_frozen_recall_cases(
            probes_468k,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="live",
            serve_cmd=cmd_2x,
        )
        v_live_ok = BG.evaluate_recall_2334(
            cases_live,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_live,
            release_evidence=True,
            recall_origin="live",
            model_id="qwen4moe",
            serve_cmd=cmd_2x,
        )
        v_forged_digest = BG.Recall2334Verdict(**{**v_live_ok.__dict__, "plan_digest": "a" * 64})
        hw_2x = _mock_live_session_hw(
            topology_id="2x_rtx5060ti", include_recall=True, recall_verdict=v_live_ok, serve_cmd=cmd_2x
        )
        with self.assertRaisesRegex(ValueError, "plan_digest does not match"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_2x,
                delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                ceiling=c2x,
                repeatable_parity=parity_ok,
                recall_2334=v_forged_digest,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_2x,
            )
        # Also rejected directly in build_ceiling_report even if entry was hand-constructed!
        e_valid = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_2x,
            delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
            ceiling=c2x,
            repeatable_parity=parity_ok,
            recall_2334=v_live_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=hw_2x,
        )
        e_forged = BG.CeilingBenchEntry(**{**e_valid.__dict__, "recall_2334": v_forged_digest})
        with self.assertRaisesRegex(ValueError, "plan_digest does not match"):
            BG.build_ceiling_report([e_forged], mode="live")

        # Tampered matched=True on a wrong-answer case MUST be rejected at entry AND report!
        bad_case0 = BG.Recall2334Case(
            **{
                **v_live_ok.cases[0].__dict__,
                "actual_tokens": tuple(t + 1 for t in v_live_ok.cases[0].expected_tokens),
                "matched": True,
            }
        )
        v_tampered_match = BG.Recall2334Verdict(
            **{**v_live_ok.__dict__, "cases": (bad_case0, *v_live_ok.cases[1:])}
        )
        with self.assertRaisesRegex(ValueError, "tampered matched"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_2x,
                delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                ceiling=c2x,
                repeatable_parity=parity_ok,
                recall_2334=v_tampered_match,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_2x,
            )
        e_tampered_match = BG.CeilingBenchEntry(**{**e_valid.__dict__, "recall_2334": v_tampered_match})
        with self.assertRaisesRegex(ValueError, "tampered matched"):
            BG.build_ceiling_report([e_tampered_match], mode="live")

        # 6. Prevent live release callers from passing release_evidence=False!
        with self.assertRaisesRegex(ValueError, "forbids release_evidence=False"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_2x,
                delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                ceiling=c2x,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                release_evidence=False,
                session_hardware_verification=_mock_live_session_hw(topology_id="2x_rtx5060ti"),
            )
        with self.assertRaisesRegex(ValueError, "forbids release_evidence=False"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_2x,
                delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                ceiling=c2x,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                smoke_mode=False,
                release_evidence=False,
                session_hardware_verification=_mock_live_session_hw(topology_id="2x_rtx5060ti"),
            )

    def test_r6_p0_02_shared_capacity_validation_omitted_max_context_520_cap_and_ready_context(self) -> None:
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c1 = BG.compute_hardware_ceiling(t5060, prof, kv_format="q8")
        c2x = BG.compute_hardware_ceiling(t2x, prof, kv_format="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))

        # 1. 520 cap rejected for p512 (needs 512 + 1 + 8 = 521) in BOTH entry AND report (speed workload)!
        cmd_520 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), max_context=520, kv="q8")
        e_520 = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_520,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.90,
            ceiling=c1,
            repeatable_parity=parity_ok,
        )
        self.assertFalse(e_520.passed)
        self.assertTrue(any("521" in f for f in e_520.failures))
        e_520_forged = BG.CeilingBenchEntry(**{**e_520.__dict__, "passed": True, "failures": ()})
        with self.assertRaisesRegex(ValueError, "521"):
            BG.build_ceiling_report([e_520_forged], mode="dry_run")

        # 2. Omitted --max-context caps effective context at <= 32,768 (q4_main.cpp:275,2405-2409):
        #    fails 468K recall in BOTH entry AND report, AND fails 40K speed prefill!
        cmd_no_ctx_2x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=None, kv="q8")
        self.assertNotIn("--max-context", cmd_no_ctx_2x)
        probes_468k = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)
        fplan_dry, cases_dry = _make_frozen_recall_cases(
            probes_468k,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="dry_run",
        )
        v_468k = BG.evaluate_recall_2334(
            cases_dry,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_dry,
            release_evidence=True,
            recall_origin="dry_run",
            model_id="qwen4moe",
        )
        e_no_ctx_rec = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_no_ctx_2x,
            delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
            ceiling=c2x,
            repeatable_parity=parity_ok,
            recall_2334=v_468k,
        )
        self.assertFalse(e_no_ctx_rec.passed)
        self.assertTrue(any("32768" in f for f in e_no_ctx_rec.failures))
        e_no_ctx_rec_forged = BG.CeilingBenchEntry(**{**e_no_ctx_rec.__dict__, "passed": True, "failures": ()})
        with self.assertRaisesRegex(ValueError, "32768"):
            BG.build_ceiling_report([e_no_ctx_rec_forged], mode="dry_run")

        # Omitted --max-context also fails 40K speed prefill workload (40009 > 32768)!
        c_40k = BG.compute_hardware_ceiling(t5060, prof, prompt_tokens=40000, decode_prompt_tokens=128, decode_gen_tokens=128, kv_format="q8")
        cmd_no_ctx_1x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), max_context=None, kv="q8")
        e_40k = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_no_ctx_1x,
            delivered_p512_tps=c_40k.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_40k.tg128_ceiling_tps * 0.90,
            ceiling=c_40k,
            repeatable_parity=parity_ok,
            smoke_mode=True,
            enforce_ceiling=False,
        )
        self.assertFalse(e_40k.passed)
        self.assertTrue(any("32768" in f and "40009" in f for f in e_40k.failures))

        # 3. Exported READY context capacity on live backing sessions verified and insufficient READY rejected!
        cmd_2048 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), max_context=2048, kv="q8")
        e_bad_ready = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_2048,
            delivered_p512_tps=c1.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c1.tg128_ceiling_tps * 0.90,
            ceiling=c1,
            repeatable_parity=parity_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=_mock_live_session_hw(ready_context=520),
        )
        self.assertFalse(e_bad_ready.passed)
        self.assertTrue(any("exported READY context (520) < required 521" in f for f in e_bad_ready.failures))
        e_bad_ready_forged = BG.CeilingBenchEntry(**{**e_bad_ready.__dict__, "passed": True, "failures": ()})
        with self.assertRaisesRegex(ValueError, "exported READY context"):
            BG.build_ceiling_report([e_bad_ready_forged], mode="live")

        # Live run_6topo_ceiling_live exports ready_context and fails closed when max_context=None on 468K recall!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p002-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            with self.assertRaisesRegex(ValueError, "32768|2048|46801"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    max_context=None,
                    run_recall_2334=True,
                    recall_context=468000,
                    smoke_mode=True,
                )
            rep_live = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                max_context=2048,
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
            )
            sess_j = rep_live.to_dict()["entries"][0]["hardware_verification"]["sessions"]
            self.assertEqual(sess_j["fast_speed"]["ready_context"], 2048)
            self.assertEqual(sess_j["repeatable_speed"]["ready_context"], 2048)

    def test_r6_p0_07_gguf_fail_closed_long_meta_engram_exl3_glm53_ds4_calibration_and_shipping_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p007-") as tmp:
            tmp_dir = Path(tmp)

            # 1. Fail closed on truncated/corrupt GGUF header (never silently return partial metadata!).
            trunc = tmp_dir / "truncated.gguf"
            trunc.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + b"\x05\x00\x00")
            with self.assertRaises(ValueError):
                BG.read_gguf_metadata_typed(trunc)

            # 2. Long metadata string (> 1 MiB) BEFORE split.no / split.count parses completely!
            d_long = tmp_dir / "long_meta"
            d_long.mkdir()
            s1_long = d_long / "bigmeta-00001-of-00002.gguf"
            s2_long = d_long / "bigmeta-00002-of-00002.gguf"
            big_template = "T" * (1_500_000)
            _write_minimal_gguf(
                s1_long,
                [
                    ("tokenizer.chat_template", "str", big_template),
                    ("general.architecture", "str", "qwen4exp"),
                    ("split.no", "u16", 0),
                    ("split.count", "u16", 2),
                ],
                pad_bytes=256,
            )
            _write_minimal_gguf(s2_long, [("split.no", "u16", 1), ("split.count", "u16", 2)], pad_bytes=256)
            resolved_long, first_long = BG.resolve_checkpoint_files(s1_long)
            self.assertEqual([p.name for p in resolved_long], [s1_long.name, s2_long.name])
            self.assertEqual(first_long, s1_long)

            # 3. Engram split sibling lookup (q4_gguf.cpp:678-711,879-885)!
            d_eng = tmp_dir / "engram_split"
            d_eng.mkdir()
            e1 = d_eng / "ds4-iq4-00001-of-00002.gguf"
            e2 = d_eng / "ds4-iq4-engram-00002-of-00002.gguf"
            _write_minimal_gguf(e1, [("general.architecture", "str", "deepseek41"), ("split.no", "u16", 0), ("split.count", "u16", 2)], pad_bytes=256)
            _write_minimal_gguf(e2, [("split.no", "u16", 1), ("split.count", "u16", 2)], pad_bytes=256)
            res_eng, _ = BG.resolve_checkpoint_files(e1)
            self.assertEqual([p.name for p in res_eng], [e1.name, e2.name])

            # 4. DS4 EXL3 4 MiB config.json limit (q4_exl3_load.cpp:70-77,629)!
            d_exl_big = tmp_dir / "exl3_oversize_cfg"
            d_exl_big.mkdir()
            pad_json = json.dumps({"model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3"}, "pad": "x" * (4 * 1024 * 1024 + 1024)})
            (d_exl_big / "config.json").write_text(pad_json, encoding="utf-8")
            (d_exl_big / "model.safetensors").write_bytes(b"S" * 1024)
            _write_minimal_gguf(d_exl_big / "fallback.gguf", [("general.architecture", "str", "qwen4exp")], pad_bytes=256)
            res_exl_big, fg_big = BG.resolve_checkpoint_files(d_exl_big)
            self.assertEqual([p.name for p in res_exl_big], ["fallback.gguf"])
            self.assertEqual(fg_big, d_exl_big / "fallback.gguf")

            # 5. Non-directory .gguf_file pointer does NOT follow pointer (inspect.cpp:179-184)!
            d_ptr = tmp_dir / "nondir_ptr"
            d_ptr.mkdir()
            real_g = d_ptr / "real.gguf"
            _write_minimal_gguf(real_g, [("general.architecture", "str", "qwen4exp")], pad_bytes=256)
            ptr_f = d_ptr / ".gguf_file"
            ptr_f.write_text("real.gguf\n", encoding="utf-8")
            # Directory follows pointer -> resolves real.gguf; direct file input does NOT follow pointer!
            res_dir, fg_dir = BG.resolve_checkpoint_files(d_ptr)
            self.assertEqual(fg_dir, real_g)
            self.assertEqual(res_dir, [real_g])
            res_file, fg_file = BG.resolve_checkpoint_files(ptr_f)
            self.assertIsNone(fg_file)
            self.assertEqual(res_file, [ptr_f])

            # 6. glm53: main row width stays kv_lora_rank even with rope.dimension_count=64,
            #    checks bound final NextN projection blk.<n_layer-1>.nextn.eh_proj.weight (models/glm53/src/tensor_map.h:304-312)
            #    before subtracting 1 trunk block (never blindly subtracting numeric nextn_predict_layers=3 on 48 blocks!).
            glm_nextn_bad48 = tmp_dir / "glm53-48l-nextn3.gguf"
            kv_heads_48 = [2 if (i % 4 == 3) else 0 for i in range(48)]
            _write_minimal_gguf(
                glm_nextn_bad48,
                [
                    ("general.architecture", "str", "glm5-next"),
                    ("glm5-next.block_count", "u32", 48),
                    ("glm5-next.nextn_predict_layers", "u32", 3),
                    ("glm5-next.embedding_length", "u32", 4096),
                    ("glm5-next.attention.kv_lora_rank", "u32", 512),
                    ("glm5-next.rope.dimension_count", "u32", 64),
                    ("glm5-next.attention.head_count_kv", "u32_arr", kv_heads_48),
                ],
                pad_bytes=4096,
            )
            with self.assertRaisesRegex(ValueError, "48 layers"):
                BG.derive_model_ceiling_profile_from_file("glm53", glm_nextn_bad48, kv_format="q8", release_evidence=True)

            # 46 blocks with nextn_predict_layers=1 AND bound blk.45.nextn.eh_proj.weight -> 45 trunk layers (11 attn layers)!
            glm_nextn = tmp_dir / "glm53-nextn-Q4_K_M.gguf"
            kv_heads_46 = [2 if (i % 4 == 3) else 0 for i in range(46)]
            self.assertEqual(sum(1 for h in kv_heads_46[:45] if h > 0), 11)
            _write_minimal_gguf(
                glm_nextn,
                [
                    ("general.architecture", "str", "glm5-next"),
                    ("glm5-next.block_count", "u32", 46),
                    ("glm5-next.nextn_predict_layers", "u32", 1),
                    ("glm5-next.embedding_length", "u32", 4096),
                    ("glm5-next.attention.kv_lora_rank", "u32", 512),
                    ("glm5-next.rope.dimension_count", "u32", 64),
                    ("glm5-next.attention.head_count_kv", "u32_arr", kv_heads_46),
                ],
                tensors=[("blk.45.nextn.eh_proj.weight", (8192, 4096), 1, 0)],
                pad_bytes=0,
            )
            with open(glm_nextn, "ab") as fh:
                fh.truncate(70 * 1024 * 1024)
            prof_glm = BG.derive_model_ceiling_profile_from_file("glm53", glm_nextn, kv_format="q8", release_evidence=True)
            self.assertEqual(prof_glm.n_executed_layers, 45)
            self.assertEqual(prof_glm.n_attn_layers, 11)
            self.assertEqual(prof_glm.kv_elems_per_tok, 512)
            self.assertAlmostEqual(prof_glm.kv_layer_bytes_per_tok("q8"), 1024.0, places=4)
            t5060 = BG.resolve_topology("1x_rtx5060ti")
            c_glm = BG.compute_hardware_ceiling(t5060, prof_glm, kv_format="q8")
            self.assertEqual(c_glm.info_kv_label, "q8")
            self.assertEqual(c_glm.effective_kv_storage, "f16")

            # 7. ds4: reads attention.key_length (NOT kv_lora_rank), models positive compress_ratios & F32 window store!
            ds4_r1 = tmp_dir / "ds4-r1-Q4_K_M.gguf"
            ds4_r4 = tmp_dir / "ds4-r4-Q4_K_M.gguf"
            ratios_r1 = [0, 0] + [1] * 38
            ratios_r4 = [0, 0] + [4] * 38
            for path_d, ratios in ((ds4_r1, ratios_r1), (ds4_r4, ratios_r4)):
                _write_minimal_gguf(
                    path_d,
                    [
                        ("general.architecture", "str", "deepseek41"),
                        ("deepseek41.block_count", "u32", 40),
                        ("deepseek41.embedding_length", "u32", 5120),
                        ("deepseek41.attention.key_length", "u32", 512),
                        ("deepseek41.attention.kv_lora_rank", "u32", 256),  # MUST NOT override key_length=512!
                        ("deepseek41.rope.dimension_count", "u32", 64),
                        ("deepseek41.attention.sliding_window", "u32", 128),
                        ("deepseek41.attention.kv_source_layers", "u32_arr", [2, 8, 14, 20]),
                        ("deepseek41.attention.compress_ratios", "u32_arr", ratios),
                    ],
                    pad_bytes=4096,
                )
            p_ds4_r1 = BG.derive_model_ceiling_profile_from_file("ds4", ds4_r1, kv_format="mla_fp4", release_evidence=True)
            p_ds4_r4 = BG.derive_model_ceiling_profile_from_file("ds4", ds4_r4, kv_format="mla_fp4", release_evidence=True)
            self.assertEqual(p_ds4_r1.kv_elems_per_tok, 512)
            self.assertEqual(p_ds4_r1.n_swa_layers, 40)
            self.assertEqual(p_ds4_r1.swa_window, 128)
            self.assertEqual(p_ds4_r1.swa_kv_format_override, "f32")
            # At 1024 context, r=4 compressed store reads strictly less KV than r=1, AND both include F32 rolling window!
            kv_r1_1k = p_ds4_r1.kv_bytes_for_range(1024, 1151, "mla_fp4")
            kv_r4_1k = p_ds4_r4.kv_bytes_for_range(1024, 1151, "mla_fp4")
            f32_win_only = 40.0 * (512.0 * 4.0) * 128.0
            self.assertGreater(kv_r4_1k, f32_win_only)
            self.assertGreater(kv_r1_1k, kv_r4_1k)

        # 8. Cross-check measured ceiling against uncalibrated topology's own calibration flags at entry & report!
        uncal_dev = BG.DeviceSpec(
            name="UncalGPU", arch="sm_120", vram_gb=16.0, vram_bw_gbps=448.0, fp16_tflops=95.0, pcie_bw_gbps=32.0,
            measured_d2d_bw_gbps=0.0,
        )
        uncal_topo = BG.TopologySpec(
            topology_id="1x_uncal", topology_group=2, label="1x Uncal", devices=(uncal_dev,),
            default_gpus=(0,), interconnect="single_gpu", comm_efficiency=1.0,
        )
        prof_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_uncal_spec = BG.compute_hardware_ceiling(uncal_topo, prof_q4, kv_format="q8", bw_basis="spec_sheet")
        c_forged_meas = BG.HardwareCeiling(
            **{
                **c_uncal_spec.__dict__,
                "bw_basis": "measured_calibration",
                "measured_calibration_available": True,
                "measured_vram_bw_gbps": 448.0,
                "measured_p512_ceiling_tps": c_uncal_spec.p512_ceiling_tps,
                "measured_tg128_ceiling_tps": c_uncal_spec.tg128_ceiling_tps,
            }
        )
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        with self.assertRaisesRegex(ValueError, "conflicts with graded topology"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                uncal_topo,
                cmd_q4,
                delivered_p512_tps=c_forged_meas.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_forged_meas.tg128_ceiling_tps * 0.90,
                ceiling=c_forged_meas,
                repeatable_parity=parity_ok,
            )

        # 9. Shipping parity alternative verdict:
        #    (a) Bare shipping_parity_verified=True without independent evidence MUST FAIL!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_meas = BG.compute_hardware_ceiling(t5060, prof_q4, kv_format="q8", bw_basis="measured_calibration")
        with self.assertRaisesRegex(ValueError, "independent workload-matched shipping_parity_evidence"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q4,
                delivered_p512_tps=c_meas.p512_ceiling_tps * 0.65,
                delivered_tg128_tps=c_meas.tg128_ceiling_tps * 0.65,
                ceiling=c_meas,
                repeatable_parity=parity_ok,
                shipping_parity_verified=True,
                shipping_parity_ratio=1.05,
            )
        #    (b) Valid independent workload-matched shipping parity >= 1.0x SATISFIES cutover EVEN BELOW 80% of ceiling!
        low_p512 = c_meas.p512_ceiling_tps * 0.65
        low_tg128 = c_meas.tg128_ceiling_tps * 0.65
        ship_ev = _make_shipping_parity_evidence(
            model_id="qwen4moe",
            topology_id=t5060.topology_id,
            ceiling=c_meas,
            delivered_p512_tps=low_p512,
            delivered_tg128_tps=low_tg128,
            ratio=1.05,
            serve_cmd=cmd_q4,
        )
        e_ship_sub80 = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=low_p512,
            delivered_tg128_tps=low_tg128,
            ceiling=c_meas,
            repeatable_parity=parity_ok,
            shipping_parity_verified=True,
            shipping_parity_ratio=1.05,
            shipping_parity_evidence=ship_ev,
        )
        self.assertLess(e_ship_sub80.p512_ceiling_pct, 80.0)
        self.assertLess(e_ship_sub80.tg128_ceiling_pct, 80.0)
        self.assertTrue(e_ship_sub80.passed, f"expected >= 1.0x shipping parity to pass cutover: {e_ship_sub80.failures}")
        rep_ship_sub80 = BG.build_ceiling_report([e_ship_sub80], mode="dry_run")
        self.assertTrue(rep_ship_sub80.passed)

        #    (c) Mismatched shipping workload (p256 vs p512) MUST FAIL!
        bad_ship_ev = BG.ShippingParityEvidence(**{**ship_ev.__dict__, "prefill_prompt_tokens": 256})
        with self.assertRaisesRegex(ValueError, "shipping parity workload mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q4,
                delivered_p512_tps=low_p512,
                delivered_tg128_tps=low_tg128,
                ceiling=c_meas,
                repeatable_parity=parity_ok,
                shipping_parity_verified=True,
                shipping_parity_evidence=bad_ship_ev,
            )

    def test_r6_p0_08_common_id_corroboration_name_conflict_info_aliases_all_families_and_slot_existence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p008-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)

            # 1. Nameless native VRAM row WITHOUT common PCI/UUID (pci=-) MUST NOT corroborate by ordinal alone!
            rep_no_pci = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
                env={"MOCK_VRAM_PCI": "-"},
            )
            self.assertFalse(rep_no_pci.entries[0].vram_verified)
            self.assertEqual(rep_no_pci.entries[0].vram_source, "serve_vram_uncorroborated")

            # 2. Native VRAM name contradicting host probe name MUST FAIL BEFORE overwriting!
            host_3090ti = [
                {
                    "runtime_index": 0,
                    "pci": "0000:01:00.0",
                    "total_bytes": 24 * (1 << 30),
                    "name": "NVIDIA GeForce RTX 3090 Ti",
                    "backend": "cuda",
                }
            ]
            with self.assertRaisesRegex(RuntimeError, "native vs host card name mismatch"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx3090",
                    smoke_mode=True,
                    host_gpus=host_3090ti,
                    env={"MOCK_VRAM_NAME": "RTX_3090", "MOCK_VRAM_TOTALS": str(24 * (1 << 30))},
                )

            # 3. Contradictory dimension aliases on same/repeated INFO rows MUST FAIL!
            for bad_extra in (
                "layers=40 block_count=24",
                "hidden=2048 embedding_length=4096",
                "layers=40 layers=24",
            ):
                with self.assertRaisesRegex(RuntimeError, "contradictory"):
                    BG.run_6topo_ceiling_live(
                        binary=mock_bin,
                        model_path=fake_model,
                        model_id="qwen4moe",
                        topology_id="1x_rtx5060ti",
                        smoke_mode=True,
                        host_gpus=_mock_host_5060((0,)),
                        env={"MOCK_INFO_EXTRA": bad_extra},
                    )

            # 4. Release dimensions required to match launch manifest for EVERY family (e.g. ds4 40L/5120d)!
            ds4_bad_dims = tmp_dir / "ds4-32l.gguf"
            _write_minimal_gguf(
                ds4_bad_dims,
                [
                    ("general.architecture", "str", "deepseek41"),
                    ("deepseek41.block_count", "u32", 32),
                    ("deepseek41.embedding_length", "u32", 4096),
                ],
                pad_bytes=4096,
            )
            with self.assertRaisesRegex(ValueError, "40 layers / 5120 hidden width"):
                BG.derive_model_ceiling_profile_from_file("ds4", ds4_bad_dims, release_evidence=True)
            # qwen4moe tiny 4L/512d passes smoke, fails release_evidence=True!
            q4_tiny = tmp_dir / "q4-4l.gguf"
            _write_minimal_gguf(
                q4_tiny,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("qwen4exp.block_count", "u32", 4),
                    ("qwen4exp.embedding_length", "u32", 512),
                ],
                pad_bytes=4096,
            )
            with self.assertRaisesRegex(ValueError, "40 layers / 2048 hidden width"):
                BG.derive_model_ceiling_profile_from_file("qwen4moe", q4_tiny, release_evidence=True)

            # 5. Missing device slot in multi-card topology MUST FAIL in both hardware validator and backing check!
            with self.assertRaisesRegex(RuntimeError, r"device slot\(s\) \[1\] missing"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="2x_rtx5060ti",
                    gpus="0,1",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),  # slot 1 missing!
                )

            t2x = BG.resolve_topology("2x_rtx5060ti")
            c2x = BG.compute_hardware_ceiling(t2x, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
            cmd_2x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=2048, kv="q8")
            parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
            hw_missing_slot = _mock_live_session_hw(topology_id="2x_rtx5060ti")
            hw_missing_slot["fast_speed"]["mapped_devices"] = hw_missing_slot["fast_speed"]["mapped_devices"][:1]
            with self.assertRaisesRegex(ValueError, "mapped_devices count"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe",
                    t2x,
                    cmd_2x,
                    delivered_p512_tps=c2x.p512_ceiling_tps * 0.90,
                    delivered_tg128_tps=c2x.tg128_ceiling_tps * 0.90,
                    ceiling=c2x,
                    repeatable_parity=parity_ok,
                    vram_verified=True,
                    vram_source="serve_vram+host_probe",
                    entry_origin="live",
                    session_hardware_verification=hw_missing_slot,
                )

    def test_r6_p0_09_phase_ready_to_gen_retired_rid_reader_error_eof_deadline_and_native_draft_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p009-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            # 1. Token emitted between READY and GEN dispatch MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, "unsolicited|idle"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_POST_READY_BEFORE_GEN_LINE": "T 999"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 2. Token emitted between req 0 DONE and req 1 GEN MUST be rejected!
            with self.assertRaisesRegex(RuntimeError, "unsolicited|idle"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [
                        {"max_new": 1, "prompt_ids": [10, 11, 12]},
                        {"max_new": 1, "prompt_ids": [10, 11, 12]},
                    ],
                    env={"MOCK_POST_DONE_BEFORE_NEXT_GEN_LINE": "T 999"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 3. Retired request ID reused in multi=True parsing MUST be rejected!
            retired_transcript = [
                "INFO engine=0.1.0-test engine_kind=qwen4moe arch=qwen4exp context=2048 kv=q8 backend=cuda eos=558\n",
                "READY 2048 stop pause multi=2\n",
                "T 1 42\n",
                "DONE 1 1 3 10.0 5.0 length 0 0 0 0 0\n",
                "T 1 43\n",
                "DONE 1 1 3 10.0 5.0 length 0 0 0 0 0\n",
            ]
            with self.assertRaisesRegex(ValueError, "already-completed/retired rid=1"):
                BG.parse_serve_transcript(retired_transcript, multi=True)

            # 4. Stdout reader error distinguished from clean EOF!
            class _ErrStdout:
                def __iter__(self) -> "_ErrStdout":
                    return self

                def __next__(self) -> bytes:
                    raise OSError("simulated stdout pipe I/O error")

                def close(self) -> None:
                    pass

            class _FakeReaderErrProc:
                pid = 999998

                def __init__(self) -> None:
                    self.stdin = io.BytesIO()
                    self.stdout = _ErrStdout()
                    self.stderr = io.BytesIO(b"")

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: Optional[float] = None) -> int:
                    return 0

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

            orig_popen = BG.subprocess.Popen
            orig_run = BG.subprocess.run
            orig_win_spawn = BG._spawn_windows_process_in_job
            orig_killpg = getattr(BG.os, "killpg", None)
            orig_kill = getattr(BG.os, "kill", None)
            orig_getpgid = getattr(BG.os, "getpgid", None)
            intercepted_kills: List[tuple[str, int, int]] = []
            taskkill_calls: List[Any] = []
            try:
                BG.subprocess.Popen = lambda *a, **kw: _FakeReaderErrProc()  # type: ignore[assignment]
                BG.subprocess.run = lambda *a, **kw: (taskkill_calls.append(a), type("_R", (), {"returncode": 0, "stdout": b"", "stderr": b""})())[1]  # type: ignore[assignment]
                if os.name == "nt":
                    BG._spawn_windows_process_in_job = lambda c, kw, **ex: (_FakeReaderErrProc(), None)  # type: ignore[assignment]
                # P1-06 safety: isolate POSIX/Windows cleanup so fake PID 999998 can NEVER reach real os.killpg/taskkill!
                if orig_killpg is not None:
                    BG.os.killpg = lambda pg, sig: intercepted_kills.append(("killpg", pg, int(sig)))  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = lambda p, sig: intercepted_kills.append(("kill", p, int(sig)))  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = lambda p: p  # type: ignore[assignment]
                with self.assertRaisesRegex(RuntimeError, "stdout reader error"):
                    BG.run_maya_core_serve_session(
                        cmd,
                        [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                        cmd_prefix_len=len(mock_bin),
                    )
                if orig_killpg is not None:
                    self.assertTrue(
                        any(op == "killpg" and pg == 999998 for op, pg, _ in intercepted_kills),
                        f"expected intercepted killpg on fake PID 999998, got {intercepted_kills!r}",
                    )
            finally:
                BG.subprocess.Popen = orig_popen  # type: ignore[assignment]
                BG.subprocess.run = orig_run  # type: ignore[assignment]
                BG._spawn_windows_process_in_job = orig_win_spawn  # type: ignore[assignment]
                if orig_killpg is not None:
                    BG.os.killpg = orig_killpg  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = orig_kill  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = orig_getpgid  # type: ignore[assignment]

            # 5. Missing EOF within shutdown_deadline (child holds stdout open after parent exits 0) -> TimeoutError!
            if os.name == "posix":
                with self.assertRaisesRegex(TimeoutError, "waiting for stdout EOF"):
                    BG.run_maya_core_serve_session(
                        cmd,
                        [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                        env={"MOCK_HOLD_STDOUT_AFTER_QUIT_S": "10.0"},
                        shutdown_timeout_s=0.4,
                        cmd_prefix_len=len(mock_bin),
                    )

            # 6. Distinguish actual drafting path (NOT rounds==0!) & reject 5 native accepts with 10-token budget!
            #    6a. Non-dspark (spec=mtp) with rounds=0 and 4 accepts on 2 tokens MUST BE REJECTED!
            with self.assertRaisesRegex(RuntimeError, "impossible draft counts"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 10, "prompt_ids": [10, 11, 12]}],
                    env={
                        "MOCK_FAULT": "native_midblock_stop",
                        "MOCK_INFO_SPEC": "mtp",
                        "MOCK_INFO_MTP": "1",
                        "MOCK_INFO_LOOKUP": "0",
                    },
                    cmd_prefix_len=len(mock_bin),
                )
            #    6b. Native dspark with 5 accepts on 2 generated tokens with 10-token budget MUST BE REJECTED!
            with self.assertRaisesRegex(RuntimeError, "impossible draft counts"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 10, "prompt_ids": [10, 11, 12]}],
                    env={
                        "MOCK_FAULT": "native_midblock_impossible",
                        "MOCK_INFO_SPEC": "dspark",
                        "MOCK_INFO_MTP": "1",
                        "MOCK_INFO_LOOKUP": "0",
                    },
                    cmd_prefix_len=len(mock_bin),
                )
            #    6c. Native dspark with 4 accepts on 2 generated tokens with 10-token budget (finish='stop') PASSES!
            res_ok4 = BG.run_maya_core_serve_session(
                cmd,
                [{"max_new": 10, "prompt_ids": [10, 11, 12]}],
                env={
                    "MOCK_FAULT": "native_midblock_stop",
                    "MOCK_INFO_SPEC": "dspark",
                    "MOCK_INFO_MTP": "1",
                    "MOCK_INFO_LOOKUP": "0",
                },
                cmd_prefix_len=len(mock_bin),
            )
            self.assertEqual(res_ok4[0].drafts_accepted, 4)

    def test_r6_p0_10_windows_ownership_checked_tree_cleanup_closehandle_and_started_threads(self) -> None:
        import ctypes

        # 1. Failed kill/wait/close/survivor/pipe on suspended Windows child preserves BOTH original & cleanup errors!
        class _FailClosePipe:
            def close(self) -> None:
                raise OSError("pipe close boom")

        class _UnkillableSuspendedProc:
            pid = 424242
            _handle = 0x7777

            def __init__(self) -> None:
                self.stdin = _FailClosePipe()
                self.stdout = _FailClosePipe()
                self.stderr = _FailClosePipe()

            def poll(self) -> None:
                return None

            def terminate(self) -> None:
                raise OSError("terminate boom")

            def kill(self) -> None:
                raise OSError("kill boom")

            def wait(self, timeout: Optional[float] = None) -> int:
                raise BG.subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0.05)

        class _AssignFailCloseFailK32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                return 0x101

            def SetInformationJobObject(self, handle: int, cls: int, ptr: Any, sz: int) -> int:
                return 1

            def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                return 0  # original assign failure

            def CloseHandle(self, handle: int) -> int:
                return 0  # CloseHandle failure too!

        class _FakeRunFail:
            returncode = 1
            stderr = b"taskkill denied"
            stdout = b""

        with self.assertRaises(OSError) as ctx_assign:
            BG._spawn_windows_process_in_job(
                ["maya-core"],
                {},
                kernel32=_AssignFailCloseFailK32(),
                popen_fn=lambda *a, **kw: _UnkillableSuspendedProc(),
                _run_fn=lambda *a, **kw: _FakeRunFail(),
            )
        msg_assign = str(ctx_assign.exception)
        self.assertIn("AssignProcessToJobObject failed", msg_assign)
        self.assertIn("CloseHandle failed", msg_assign)
        self.assertIn("kill boom", msg_assign)
        self.assertIn("survivor pid=424242", msg_assign)
        self.assertIn("pipe close boom", msg_assign)

        # 2. ResumeThread failure + TerminateJobObject/CloseHandle/fallback failure preserves ALL errors!
        class _ResumeFailTermFailK32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                return 0x201

            def SetInformationJobObject(self, handle: int, cls: int, ptr: Any, sz: int) -> int:
                return 1

            def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                return 1

            def CreateToolhelp32Snapshot(self, flags: int, pid: int) -> int:
                return 0x202

            def Thread32First(self, snap: int, entry_ptr: Any) -> int:
                e = ctypes.cast(entry_ptr, ctypes.POINTER(ctypes.c_uint32 * 4)).contents
                e[2] = 7001
                e[3] = 424242
                return 1

            def Thread32Next(self, snap: int, entry_ptr: Any) -> int:
                return 0

            def OpenThread(self, access: int, inherit: bool, tid: int) -> int:
                return 0x203

            def ResumeThread(self, h_thr: int) -> int:
                return 0xFFFFFFFF  # original resume failure

            def TerminateJobObject(self, handle: int, code: int) -> int:
                return 0  # job terminate failure

            def CloseHandle(self, handle: int) -> int:
                return 0  # CloseHandle failure on thread, snapshot, and job!

        with self.assertRaises(OSError) as ctx_res:
            BG._spawn_windows_process_in_job(
                ["maya-core"],
                {},
                kernel32=_ResumeFailTermFailK32(),
                popen_fn=lambda *a, **kw: _UnkillableSuspendedProc(),
                _run_fn=lambda *a, **kw: _FakeRunFail(),
            )
        msg_res = str(ctx_res.exception)
        self.assertIn("ResumeThread failed", msg_res)
        self.assertIn("TerminateJobObject failed", msg_res)
        self.assertIn("CloseHandle failed", msg_res)
        self.assertIn("taskkill", msg_res)

        # 3. CloseHandle returning 0 in _WindowsJobObject.close() raises OSError!
        j_bad = BG._WindowsJobObject(kernel32=_AssignFailCloseFailK32())
        j_bad.create_and_configure()
        with self.assertRaisesRegex(OSError, "CloseHandle failed"):
            j_bad.close()

        # 4. Thread.start() failure joins ONLY started threads (NEVER raises 'cannot join thread before it is started')!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p010-thr-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            orig_start = BG.threading.Thread.start
            for fail_on_call in (1, 2):
                call_n = [0]

                def _flaky_start(thr_self: Any) -> None:
                    call_n[0] += 1
                    if call_n[0] == fail_on_call:
                        raise RuntimeError("can't start new thread")
                    orig_start(thr_self)

                try:
                    BG.threading.Thread.start = _flaky_start  # type: ignore[method-assign]
                    with self.assertRaises(RuntimeError) as ctx_thr:
                        BG.run_maya_core_serve_session(
                            cmd,
                            [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                            cmd_prefix_len=len(mock_bin),
                        )
                    self.assertIn("can't start new thread", str(ctx_thr.exception))
                    self.assertNotIn("cannot join thread before it is started", str(ctx_thr.exception))
                finally:
                    BG.threading.Thread.start = orig_start  # type: ignore[method-assign]

    def test_r6_p1_02_p1_03_drafting_on_require_mtp_typed_bools_effective_kv_and_exported_finiteness(self) -> None:
        # P1-02: --drafting on with spec=off mtp=0 lookup=0 (and lookup-only offers) MUST FAIL!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r6p1-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)

            # (a) --drafting on with spec=off mtp=0 lookup=0 and 0 offers fails startup drafting validation!
            with self.assertRaisesRegex(RuntimeError, "contradicts --drafting on"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    drafting="on",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={
                        "MOCK_INFO_SPEC": "off",
                        "MOCK_INFO_MTP": "0",
                        "MOCK_INFO_LOOKUP": "0",
                        "MOCK_ZERO_DRAFT_OFFERS": "1",
                    },
                )
            # (b) --drafting on with spec=off mtp=0 lookup=0 AND lookup-only offers fails protocol validation!
            with self.assertRaisesRegex(RuntimeError, "contradictory draft report"):
                BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    drafting="on",
                    smoke_mode=True,
                    host_gpus=_mock_host_5060((0,)),
                    env={
                        "MOCK_INFO_SPEC": "off",
                        "MOCK_INFO_MTP": "0",
                        "MOCK_INFO_LOOKUP": "0",
                        "MOCK_LOOKUP_ONLY_DRAFT": "1",
                    },
                )

            # --require-mtp + --dspark validates selected drafter and rejects lookup-only / mismatched family!
            cmd_req_dspark = BG.build_maya_core_serve_cmd(
                mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8",
                require_mtp=True, dspark="dspark.gguf",
            )
            with self.assertRaisesRegex(RuntimeError, "contradicts --require-mtp"):
                BG._validate_startup_drafting_info(
                    {"spec": "lookup", "mtp": 0, "lookup": 1},
                    serve_cmd=cmd_req_dspark,
                    cmd_prefix_len=len(mock_bin),
                    model_id="ds4",
                )
            with self.assertRaisesRegex(RuntimeError, "conflicts with selected drafter 'dspark'"):
                BG._validate_startup_drafting_info(
                    {"spec": "dfly2", "mtp": 1, "lookup": 0},
                    serve_cmd=cmd_req_dspark,
                    cmd_prefix_len=len(mock_bin),
                    model_id="ds4",
                )
            # Valid dspark startup with --require-mtp --dspark passes!
            BG._validate_startup_drafting_info(
                {"spec": "dspark", "mtp": 1, "lookup": 0},
                serve_cmd=cmd_req_dspark,
                cmd_prefix_len=len(mock_bin),
                model_id="ds4",
            )

        # Evaluate --drafting on with spec=off and lookup-only offers directly in evaluate_ceiling_entry -> FAIL!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_q8 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        cmd_on = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8", drafting="on")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        e_on_off = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_on,
            delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
            ceiling=c_q8,
            repeatable_parity=parity_ok,
            draft_enabled=True,
            draft_mode="off",
            draft_configured="off",
            drafts_accepted=8,
            drafts_offered=10,
            draft_source_offers={"ds_offered": 0, "lk_offered": 10},
        )
        self.assertFalse(e_on_off.passed)
        self.assertTrue(any("configured as 'off'" in f for f in e_on_off.failures))

        # P1-03: Typed booleans ("false" / 1), mismatched effective_kv, and non-finite exported fields REJECTED!
        cmd_q8 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        hw_str_bool = _mock_live_session_hw()
        hw_str_bool["fast_speed"]["vram_verified"] = "false"
        with self.assertRaisesRegex(ValueError, "vram_verified must be a bool"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_str_bool,
            )

        hw_bad_kv = _mock_live_session_hw(kv="f16")
        with self.assertRaisesRegex(ValueError, "effective_kv"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_bad_kv,
            )

        hw_nan = _mock_live_session_hw()
        hw_nan["fast_speed"]["extra_metric"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite numeric value"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_nan,
            )

        c_nan_field = BG.HardwareCeiling(**{**c_q8.__dict__, "informational_ring_decode_tps": float("inf")})
        with self.assertRaisesRegex(ValueError, "informational_ring_decode_tps must be finite"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_nan_field,
                repeatable_parity=parity_ok,
            )

    def test_r7_p0_01_recall_kv_tail_ckpt_cmd_ready_and_paired_token_digest_binding(self) -> None:
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_q8 = BG.compute_hardware_ceiling(t2x, prof, kv_format="q8")
        cmd_q8 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468032, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        probes = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)

        fplan_q8, cases_q8 = _make_frozen_recall_cases(
            probes,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="live",
            kv_format="q8",
            serve_cmd=cmd_q8,
        )

        # 1. Q8 cases MUST NEVER be accepted into evaluate_recall_2334 as kv_format="f16"!
        with self.assertRaisesRegex(ValueError, "KV mismatch"):
            BG.evaluate_recall_2334(
                cases_q8,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="f16",
                planned_probes=probes,
                release_evidence=True,
                recall_origin="live",
                model_id="qwen4moe",
                serve_cmd=cmd_q8,
            )

        # 1b. Native q8:tail128 cases MUST NEVER be scored as kv_format="q8" (tail=0)!
        cmd_tail = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468032, kv="q8:tail128")
        _, cases_tail = _make_frozen_recall_cases(
            probes,
            model_id="qwen4moe",
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            recall_origin="live",
            kv_format="q8:tail128",
            serve_cmd=cmd_tail,
        )
        with self.assertRaisesRegex(ValueError, "KV mismatch"):
            BG.evaluate_recall_2334(
                cases_tail,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                planned_probes=probes,
                release_evidence=True,
                recall_origin="live",
                model_id="qwen4moe",
                serve_cmd=cmd_q8,
            )

        # 2. Editing actual_tokens OR repeatable_tokens before scoring (keeping stale response_id) MUST FAIL!
        edited_fast_cases = list(cases_q8)
        c0 = cases_q8[0]
        edited_fast_cases[0] = BG.Recall2334Case(
            **{
                **c0.__dict__,
                "actual_tokens": tuple(t + 7 for t in c0.actual_tokens),
                "matched": False,
            }
        )
        with self.assertRaisesRegex(ValueError, "token digest mismatch|stale"):
            BG.evaluate_recall_2334(
                edited_fast_cases,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                frozen_plan=fplan_q8,
                release_evidence=True,
                recall_origin="live",
                model_id="qwen4moe",
                serve_cmd=cmd_q8,
            )

        edited_rep_cases = list(cases_q8)
        edited_rep_cases[0] = BG.Recall2334Case(
            **{
                **c0.__dict__,
                "repeatable_tokens": tuple(t + 9 for t in (c0.repeatable_tokens or ())),
                "repeatable_matched": False,
                "matched": False,
            }
        )
        with self.assertRaisesRegex(ValueError, "token digest mismatch|stale"):
            BG.evaluate_recall_2334(
                edited_rep_cases,
                topology_id="2x_rtx5060ti",
                context_tokens=468000,
                kv_format="q8",
                frozen_plan=fplan_q8,
                release_evidence=True,
                recall_origin="live",
                model_id="qwen4moe",
                serve_cmd=cmd_q8,
            )

        # 3. Valid verdict passes entry & report; mutating recall_2334.kv_format, checkpoint_id, command_digest,
        #    or READY after creation MUST be caught at BOTH evaluate_ceiling_entry AND build_ceiling_report!
        v_ok = BG.evaluate_recall_2334(
            cases_q8,
            topology_id="2x_rtx5060ti",
            context_tokens=468000,
            kv_format="q8",
            frozen_plan=fplan_q8,
            release_evidence=True,
            recall_origin="live",
            model_id="qwen4moe",
            serve_cmd=cmd_q8,
        )
        hw_2x = _mock_live_session_hw(
            topology_id="2x_rtx5060ti",
            include_recall=True,
            ready_context=468032,
            checkpoint_id=v_ok.checkpoint_id,
            recall_verdict=v_ok,
        )
        e_ok = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t2x,
            cmd_q8,
            delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
            ceiling=c_q8,
            repeatable_parity=parity_ok,
            recall_2334=v_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=hw_2x,
        )
        self.assertTrue(e_ok.passed)
        self.assertTrue(BG.build_ceiling_report([e_ok], mode="live").passed)

        # 3a. Mutate recall_2334.kv_format after creation -> caught at BOTH entry AND build_ceiling_report!
        v_mut_kv = BG.Recall2334Verdict(**{**v_ok.__dict__, "kv_format": "f16"})
        with self.assertRaisesRegex(ValueError, "recall KV mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t2x,
                cmd_q8,
                delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                ceiling=c_q8,
                repeatable_parity=parity_ok,
                recall_2334=v_mut_kv,
                vram_verified=True,
                vram_source="serve_vram+host_probe",
                entry_origin="live",
                session_hardware_verification=hw_2x,
            )
        e_mut_kv = BG.CeilingBenchEntry(**{**e_ok.__dict__, "recall_2334": v_mut_kv})
        with self.assertRaisesRegex(ValueError, "recall KV mismatch"):
            BG.build_ceiling_report([e_mut_kv], mode="live")

        # 3b. Even if ceiling & serve_cmd were also switched to f16, plan/case KV binding catches Q8 cases at aggregation!
        c_f16 = BG.compute_hardware_ceiling(t2x, prof, kv_format="f16")
        cmd_f16 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0, 1), max_context=468032, kv="f16")
        hw_f16 = _mock_live_session_hw(
            topology_id="2x_rtx5060ti",
            kv="f16",
            include_recall=True,
            ready_context=468032,
            checkpoint_id=v_ok.checkpoint_id,
            recall_verdict=v_ok,
        )
        e_f16_reused = BG.CeilingBenchEntry(
            **{
                **e_ok.__dict__,
                "serve_cmd": tuple(cmd_f16),
                "ceiling": c_f16,
                "delivered_p512_tps": c_f16.p512_ceiling_tps * 0.90,
                "delivered_tg128_tps": c_f16.tg128_ceiling_tps * 0.90,
                "p512_ceiling_pct": 90.0,
                "tg128_ceiling_pct": 90.0,
                "recall_2334": v_mut_kv,
                "session_hardware_verification": hw_f16,
            }
        )
        with self.assertRaisesRegex(ValueError, "KV mismatch|command_digest"):
            BG.build_ceiling_report([e_f16_reused], mode="live")

        # 3c. Checkpoint / command / READY tamper caught at aggregation!
        v_bad_ckpt = BG.Recall2334Verdict(**{**v_ok.__dict__, "checkpoint_id": "other.gguf"})
        with self.assertRaisesRegex(ValueError, "checkpoint_id"):
            BG.build_ceiling_report([BG.CeilingBenchEntry(**{**e_ok.__dict__, "recall_2334": v_bad_ckpt})], mode="live")

        v_bad_cmd = BG.Recall2334Verdict(**{**v_ok.__dict__, "command_digest": "f" * 64})
        with self.assertRaisesRegex(ValueError, "command_digest"):
            BG.build_ceiling_report([BG.CeilingBenchEntry(**{**e_ok.__dict__, "recall_2334": v_bad_cmd})], mode="live")

        hw_bad_ready = _mock_live_session_hw(
            topology_id="2x_rtx5060ti",
            include_recall=True,
            ready_context=468100,
            checkpoint_id=v_ok.checkpoint_id,
            recall_verdict=v_ok,
        )
        with self.assertRaisesRegex(ValueError, "fast_ready_context"):
            BG.build_ceiling_report(
                [BG.CeilingBenchEntry(**{**e_ok.__dict__, "session_hardware_verification": hw_bad_ready})],
                mode="live",
            )

        # 3d. Editing actual_tokens inside an already-built verdict (leaving stale fast_response_id) caught at aggregation!
        v_stale_tok = BG.Recall2334Verdict(**{**v_ok.__dict__, "cases": tuple(edited_fast_cases)})
        with self.assertRaisesRegex(ValueError, "token digest mismatch|stale"):
            BG.build_ceiling_report([BG.CeilingBenchEntry(**{**e_ok.__dict__, "recall_2334": v_stale_tok})], mode="live")

    def test_r7_p0_07_gguf_dup_nested_oversize_glm53_nextn_ds4_no_default_shipping_and_divisors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r7p007-") as tmp:
            tmp_dir = Path(tmp)

            # 1a. Duplicate GGUF metadata keys (both wanted and unwanted) MUST be rejected (q4_gguf.cpp:582-584)!
            g_dup_wanted = tmp_dir / "dup_wanted.gguf"
            _write_minimal_gguf(
                g_dup_wanted,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("general.architecture", "str", "qwen4exp"),
                ],
                pad_bytes=256,
            )
            with self.assertRaisesRegex(ValueError, "duplicate GGUF metadata key"):
                BG.read_gguf_metadata(g_dup_wanted)

            g_dup_unwanted = tmp_dir / "dup_unwanted.gguf"
            _write_minimal_gguf(
                g_dup_unwanted,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("custom.unwanted.key", "u32", 1),
                    ("custom.unwanted.key", "u32", 2),
                ],
                pad_bytes=256,
            )
            with self.assertRaisesRegex(ValueError, "duplicate GGUF metadata key"):
                BG.read_gguf_metadata(g_dup_unwanted)

            # 1b. Nested GGUF arrays (elem_type=9) MUST be rejected (q4_gguf.cpp:562-563)!
            g_nested = tmp_dir / "nested_arr.gguf"
            _write_minimal_gguf(
                g_nested,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("custom.nested", "nested_arr", 42),
                ],
                pad_bytes=256,
            )
            with self.assertRaisesRegex(ValueError, "nested GGUF array"):
                BG.read_gguf_metadata(g_nested)

            # 1c. Wanted numeric array exceeding 65,536 elements MUST fail explicitly (NOT silently drop)!
            g_big_arr = tmp_dir / "oversize_arr.gguf"
            _write_minimal_gguf(
                g_big_arr,
                [
                    ("general.architecture", "str", "qwen4exp"),
                    ("qwen4exp.attention.head_count_kv", "u32_arr", [2] * 65537),
                ],
                pad_bytes=256,
            )
            with self.assertRaisesRegex(ValueError, "exceeds 65536"):
                BG.read_gguf_metadata(g_big_arr)

            # 2. glm53: 46/1 WITHOUT bound blk.45.nextn.eh_proj.weight REJECTED;
            #    46/1 WITH bound blk.45.nextn.eh_proj.weight in shard 2 ACCEPTED (45 trunk, 11 attn)!
            kv_heads_46 = [2 if (i % 4 == 3) else 0 for i in range(46)]
            glm_unbound = tmp_dir / "glm53-46-unbound.gguf"
            _write_minimal_gguf(
                glm_unbound,
                [
                    ("general.architecture", "str", "glm5-next"),
                    ("glm5-next.block_count", "u32", 46),
                    ("glm5-next.nextn_predict_layers", "u32", 1),
                    ("glm5-next.embedding_length", "u32", 4096),
                    ("glm5-next.attention.kv_lora_rank", "u32", 512),
                    ("glm5-next.attention.head_count_kv", "u32_arr", kv_heads_46),
                ],
                tensors=[("blk.45.attn_norm.weight", (4096,), 0, 0)],
                pad_bytes=1024,
            )
            with self.assertRaisesRegex(ValueError, "bound_final_nextn=False"):
                BG.derive_model_ceiling_profile_from_file("glm53", glm_unbound, kv_format="q8", release_evidence=True)

            d_glm_split = tmp_dir / "glm53_split"
            d_glm_split.mkdir()
            gs1 = d_glm_split / "glm53-00001-of-00002.gguf"
            gs2 = d_glm_split / "glm53-00002-of-00002.gguf"
            _write_minimal_gguf(
                gs1,
                [
                    ("general.architecture", "str", "glm5-next"),
                    ("split.no", "u16", 0),
                    ("split.count", "u16", 2),
                    ("glm5-next.block_count", "u32", 46),
                    ("glm5-next.nextn_predict_layers", "u32", 1),
                    ("glm5-next.embedding_length", "u32", 4096),
                    ("glm5-next.attention.kv_lora_rank", "u32", 512),
                    ("glm5-next.attention.head_count_kv", "u32_arr", kv_heads_46),
                ],
                tensors=[("blk.0.attn_norm.weight", (4096,), 0, 0)],
                pad_bytes=1024,
            )
            _write_minimal_gguf(
                gs2,
                [
                    ("split.no", "u16", 1),
                    ("split.count", "u16", 2),
                ],
                tensors=[("blk.45.nextn.eh_proj.weight", (8192, 4096), 1, 0)],
                pad_bytes=0,
            )
            # Extend sparsely past data_start + 8192*4096*2 (64 MiB) so EOF check genuinely passes!
            with open(gs2, "ab") as fh:
                fh.truncate(70 * 1024 * 1024)
            p_glm_split = BG.derive_model_ceiling_profile_from_file("glm53", gs1, kv_format="q8", release_evidence=True)
            self.assertEqual(p_glm_split.n_executed_layers, 45)
            self.assertEqual(p_glm_split.n_attn_layers, 11)

            # 3. ds4: on a >= 512 MiB GGUF when NEITHER kv_source_layers NOR compress_ratios is present,
            #    do NOT invent 4 default sources (models/ds4/src/tensor_map.h:207-248 -> n_srcs == 0)!
            ds4_big = tmp_dir / "ds4-large-no-srcs-Q4_K_M.gguf"
            _write_minimal_gguf(
                ds4_big,
                [
                    ("general.architecture", "str", "deepseek41"),
                    ("deepseek41.block_count", "u32", 40),
                    ("deepseek41.embedding_length", "u32", 5120),
                    ("deepseek41.attention.key_length", "u32", 512),
                    ("deepseek41.rope.dimension_count", "u32", 64),
                ],
                pad_bytes=0,
            )
            # Extend sparsely to 520 MiB without writing 520 MiB of disk blocks.
            with open(ds4_big, "ab") as fh:
                fh.truncate(520 * 1024 * 1024)
            p_ds4_nosrc = BG.derive_model_ceiling_profile_from_file("ds4", ds4_big, kv_format="mla_fp4", release_evidence=True)
            self.assertEqual(p_ds4_nosrc.n_attn_layers, 0)
            self.assertEqual(p_ds4_nosrc.compressed_src_ratios, ())
            self.assertEqual(p_ds4_nosrc.compressed_layer_ratios, ())

        # 4. ShippingParityEvidence binding to build, devices, model/checkpoint, KV, backend, command, measurement_id!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        prof_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_meas = BG.compute_hardware_ceiling(t5060, prof_q4, kv_format="q8", bw_basis="measured_calibration")
        cmd_q4 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        low_p = c_meas.p512_ceiling_tps * 0.70
        low_d = c_meas.tg128_ceiling_tps * 0.70
        good_ship = _make_shipping_parity_evidence(
            model_id="qwen4moe",
            topology_id=t5060.topology_id,
            ceiling=c_meas,
            delivered_p512_tps=low_p,
            delivered_tg128_tps=low_d,
            ratio=1.05,
            serve_cmd=cmd_q4,
        )
        e_ship_ok = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=low_p,
            delivered_tg128_tps=low_d,
            ceiling=c_meas,
            repeatable_parity=parity_ok,
            shipping_parity_verified=True,
            shipping_parity_evidence=good_ship,
        )
        self.assertTrue(e_ship_ok.passed)
        self.assertTrue(BG.build_ceiling_report([e_ship_ok], mode="dry_run").passed)

        def _rehash(ev: BG.ShippingParityEvidence) -> BG.ShippingParityEvidence:
            return BG.ShippingParityEvidence(**{**ev.__dict__, "measurement_id": BG.compute_shipping_parity_measurement_id(ev)})

        bad_ship_cases = [
            ("empty baseline_build", _rehash(BG.ShippingParityEvidence(**{**good_ship.__dict__, "baseline_build": ""}))),
            ("wrong device", _rehash(BG.ShippingParityEvidence(**{**good_ship.__dict__, "devices": ("NVIDIA GeForce RTX 3090",)}))),
            ("wrong checkpoint", _rehash(BG.ShippingParityEvidence(**{**good_ship.__dict__, "checkpoint_path": "other.gguf"}))),
            ("wrong backend", _rehash(BG.ShippingParityEvidence(**{**good_ship.__dict__, "backend": "vulkan"}))),
            ("wrong baseline_command --gpus", _rehash(BG.ShippingParityEvidence(
                **{**good_ship.__dict__, "baseline_command": ("maya-core-v1.2.43", "--serve", "--model", "q4.gguf", "--backend", "cuda", "--gpus", "1", "--kv", "q8")}
            ))),
            ("forged measurement_id", BG.ShippingParityEvidence(**{**good_ship.__dict__, "measurement_id": "ship_v1:" + "0" * 32})),
        ]
        for label, bad_ev in bad_ship_cases:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {label}"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe",
                    t5060,
                    cmd_q4,
                    delivered_p512_tps=low_p,
                    delivered_tg128_tps=low_d,
                    ceiling=c_meas,
                    repeatable_parity=parity_ok,
                    shipping_parity_verified=True,
                    shipping_parity_evidence=bad_ev,
                )
            e_bad_ship = BG.CeilingBenchEntry(**{**e_ship_ok.__dict__, "shipping_parity_evidence": bad_ev})
            with self.assertRaises(ValueError, msg=f"expected report ValueError for {label}"):
                BG.build_ceiling_report([e_bad_ship], mode="dry_run")

        # 5. Derived ceiling divisors and recomputed percentages at entry & aggregation!
        c_tampered_div = BG.HardwareCeiling(**{**c_meas.__dict__, "tg128_ceiling_tps": c_meas.tg128_ceiling_tps * 0.5})
        with self.assertRaisesRegex(ValueError, "derived decode divisor"):
            BG.evaluate_ceiling_entry(
                "qwen4moe",
                t5060,
                cmd_q4,
                delivered_p512_tps=c_meas.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_meas.tg128_ceiling_tps * 0.45,
                ceiling=c_tampered_div,
                repeatable_parity=parity_ok,
            )

        e_valid = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q4,
            delivered_p512_tps=c_meas.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_meas.tg128_ceiling_tps * 0.90,
            ceiling=c_meas,
            repeatable_parity=parity_ok,
        )
        e_tampered_pct = BG.CeilingBenchEntry(**{**e_valid.__dict__, "tg128_ceiling_pct": 95.0})
        with self.assertRaisesRegex(ValueError, "tampered tg128_ceiling_pct"):
            BG.build_ceiling_report([e_tampered_pct], mode="dry_run")
        e_tampered_p_pct = BG.CeilingBenchEntry(**{**e_valid.__dict__, "p512_ceiling_pct": 99.0})
        with self.assertRaisesRegex(ValueError, "tampered p512_ceiling_pct"):
            BG.build_ceiling_report([e_tampered_p_pct], mode="dry_run")

    def test_r7_p0_08_placeholder_uuids_matched_id_kind_and_backing_session_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r7p008-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)

            # 1. Placeholder UUID strings MUST NOT corroborate nameless native OR module slots!
            for bad_uuid in (
                "unknown",
                "0",
                "00000000-0000-0000-0000-000000000000",
                "gpu-00000000-0000-0000-0000-000000000000",
                "n/a",
                "none",
                "",
                "not-a-hex-uuid",
            ):
                self.assertEqual(BG._normalize_gpu_uuid(bad_uuid), "", f"placeholder UUID {bad_uuid!r} must normalize empty")
                host_ph = [
                    {
                        "runtime_index": 0,
                        "pci": "",
                        "uuid": bad_uuid,
                        "total_bytes": 16682713088,
                        "name": "NVIDIA GeForce RTX 5060 Ti",
                        "backend": "cuda",
                    }
                ]
                rep_ph = BG.run_6topo_ceiling_live(
                    binary=mock_bin,
                    model_path=fake_model,
                    model_id="qwen4moe",
                    topology_id="1x_rtx5060ti",
                    smoke_mode=True,
                    host_gpus=host_ph,
                    env={"MOCK_VRAM_PCI": "-", "MOCK_VRAM_UUID": bad_uuid or "-"},
                )
                self.assertFalse(rep_ph.entries[0].vram_verified, f"placeholder UUID {bad_uuid!r} must not verify VRAM")
                mdev = rep_ph.entries[0].session_hardware_verification["fast_speed"]["mapped_devices"][0]
                self.assertIsNone(mdev["matched_id_kind"])
                self.assertIsNone(mdev["matched_id_value"])

            # 2a. Valid PCI corroboration preserves matched_id_kind="pci" & matched_id_value!
            rep_pci = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
            )
            self.assertTrue(rep_pci.entries[0].vram_verified)
            m_pci = rep_pci.entries[0].session_hardware_verification["fast_speed"]["mapped_devices"][0]
            self.assertEqual(m_pci["matched_id_kind"], "pci")
            self.assertEqual(m_pci["matched_id_value"], "0000:01:00.0")

            # 2b. Valid UUID corroboration (when PCI is "-") preserves matched_id_kind="uuid" & normalized value!
            valid_uuid = "GPU-12345678-90ab-cdef-1234-567890abcdef"
            host_uuid = [
                {
                    "runtime_index": 0,
                    "pci": "",
                    "uuid": valid_uuid,
                    "total_bytes": 16682713088,
                    "name": "NVIDIA GeForce RTX 5060 Ti",
                    "backend": "cuda",
                }
            ]
            rep_uuid = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                smoke_mode=True,
                host_gpus=host_uuid,
                env={"MOCK_VRAM_PCI": "-", "MOCK_VRAM_UUID": valid_uuid},
            )
            self.assertTrue(rep_uuid.entries[0].vram_verified)
            m_uuid = rep_uuid.entries[0].session_hardware_verification["fast_speed"]["mapped_devices"][0]
            self.assertEqual(m_uuid["matched_id_kind"], "uuid")
            self.assertEqual(m_uuid["matched_id_value"], valid_uuid.lower())

        # 3. Backing session validation catches wrong ordinal, card name, capacity, backend, source allowlist at entry & report!
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_q8 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        cmd_q8 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), max_context=2048, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        hw_good = _mock_live_session_hw()
        e_good = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q8,
            delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
            ceiling=c_q8,
            repeatable_parity=parity_ok,
            vram_verified=True,
            vram_source="serve_vram+host_probe",
            entry_origin="live",
            session_hardware_verification=hw_good,
        )
        self.assertTrue(e_good.passed)

        def _mut_hw(fn: Any) -> Dict[str, Any]:
            copy_hw = json.loads(json.dumps(hw_good))
            fn(copy_hw)
            return copy_hw

        bad_backing_cases = [
            ("wrong requested_gpu", _mut_hw(lambda h: h["fast_speed"]["mapped_devices"][0].__setitem__("requested_gpu", 3))),
            ("wrong card name", _mut_hw(lambda h: h["fast_speed"]["mapped_devices"][0].__setitem__("name", "NVIDIA GeForce RTX 3090"))),
            ("wrong VRAM capacity", _mut_hw(lambda h: h["fast_speed"]["mapped_devices"][0].__setitem__("total_bytes", 24 * (1 << 30)))),
            ("wrong backend", _mut_hw(lambda h: h["fast_speed"].__setitem__("backend", "vulkan"))),
            ("non-allowlisted vram_source", _mut_hw(lambda h: h["fast_speed"].__setitem__("vram_source", "custom_magic"))),
            ("non-allowlisted variant_source", _mut_hw(lambda h: h["fast_speed"].__setitem__("variant_source", "guessed"))),
            ("placeholder matched UUID", _mut_hw(lambda h: h["fast_speed"]["mapped_devices"][0].update({"uuid": "unknown", "matched_id_kind": "uuid", "matched_id_value": "unknown"}))),
        ]
        for label, bad_hw in bad_backing_cases:
            with self.assertRaises(ValueError, msg=f"entry must reject {label}"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe",
                    t5060,
                    cmd_q8,
                    delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                    delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                    ceiling=c_q8,
                    repeatable_parity=parity_ok,
                    vram_verified=True,
                    vram_source="serve_vram+host_probe",
                    entry_origin="live",
                    session_hardware_verification=bad_hw,
                )
            with self.assertRaises(ValueError, msg=f"report must reject {label}"):
                BG.build_ceiling_report(
                    [BG.CeilingBenchEntry(**{**e_good.__dict__, "session_hardware_verification": bad_hw})],
                    mode="live",
                )

    def test_r7_p0_09_pre_write_window_and_joint_draft_feasibility(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v2-r7p009-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            cmd = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")

            # 1. Premature pre-write output emitted while writing GEN body BEFORE terminating newline MUST be rejected!
            r_fd, w_fd = os.pipe()
            try:
                out_reader = os.fdopen(r_fd, "rb", buffering=0)
                out_writer = os.fdopen(w_fd, "wb", buffering=0)
            except BaseException:
                os.close(r_fd)
                os.close(w_fd)
                raise

            class _PrematureEmitStdin:
                def __init__(self) -> None:
                    self._wrote_body = False

                def write(self, data: Any) -> int:
                    raw = bytes(data)
                    if not self._wrote_body and raw.startswith(b"GEN "):
                        self._wrote_body = True
                        # Simulate premature stdout arriving BEFORE the terminating '\n' write completes!
                        out_writer.write(b"T 999\n")
                        out_writer.flush()
                        time.sleep(0.05)
                    return len(raw)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    pass

            class _FakePreWriteProc:
                pid = 999997

                def __init__(self) -> None:
                    self.stdin = _PrematureEmitStdin()
                    self.stdout = out_reader
                    self.stderr = io.BytesIO(b"")

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: Optional[float] = None) -> int:
                    return 0

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

            out_writer.write(
                b"INFO engine=0.1.0-mock engine_kind=qwen4moe arch=qwen4exp context=2048 kv=q8 backend=cuda eos=558\n"
                b"INFO experts=16 expert_slots=16 ram_slots=0 vision=none spec=off mtp=0 lookup=0 gpus=1\n"
                b"READY 2048 stop pause\n"
            )
            out_writer.flush()

            orig_popen = BG.subprocess.Popen
            orig_run = BG.subprocess.run
            orig_win_spawn = BG._spawn_windows_process_in_job
            orig_killpg = getattr(BG.os, "killpg", None)
            orig_kill = getattr(BG.os, "kill", None)
            orig_getpgid = getattr(BG.os, "getpgid", None)
            try:
                BG.subprocess.Popen = lambda *a, **kw: _FakePreWriteProc()  # type: ignore[assignment]
                BG.subprocess.run = lambda *a, **kw: type("_R", (), {"returncode": 0, "stdout": b"", "stderr": b""})()  # type: ignore[assignment]
                if os.name == "nt":
                    BG._spawn_windows_process_in_job = lambda c, kw, **ex: (_FakePreWriteProc(), None)  # type: ignore[assignment]
                if orig_killpg is not None:
                    BG.os.killpg = lambda pg, sig: None  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = lambda p, sig: None  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = lambda p: p  # type: ignore[assignment]
                with self.assertRaisesRegex(RuntimeError, "unsolicited|pre-dispatch|idle|pre_write"):
                    BG.run_maya_core_serve_session(
                        cmd,
                        [{"max_new": 1, "prompt_ids": [10, 11, 12]}],
                        cmd_prefix_len=len(mock_bin),
                    )
            finally:
                BG.subprocess.Popen = orig_popen  # type: ignore[assignment]
                BG.subprocess.run = orig_run  # type: ignore[assignment]
                BG._spawn_windows_process_in_job = orig_win_spawn  # type: ignore[assignment]
                if orig_killpg is not None:
                    BG.os.killpg = orig_killpg  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = orig_kill  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = orig_getpgid  # type: ignore[assignment]
                try:
                    out_writer.close()
                except OSError:
                    pass
                try:
                    out_reader.close()
                except OSError:
                    pass

            # 2. Ordinary MTP with max_new=2 and 1 offer / 1 accept MUST be rejected (room = 2 - 1 - 1 = 0)!
            with self.assertRaisesRegex(RuntimeError, "impossible draft counts"):
                BG.run_maya_core_serve_session(
                    cmd,
                    [{"max_new": 2, "prompt_ids": [10, 11, 12]}],
                    env={"MOCK_FAULT": "mtp_max2_1_1", "MOCK_INFO_SPEC": "mtp", "MOCK_INFO_MTP": "1", "MOCK_INFO_LOOKUP": "0"},
                    cmd_prefix_len=len(mock_bin),
                )

            # 3. Native DSpark with max_new=6 and 5 offers / 4 accepts MUST be rejected (both length and stop)!
            for dspark_bad in ("dspark_max6_5_4_len", "dspark_max6_5_4_stop"):
                with self.assertRaisesRegex(RuntimeError, "impossible draft counts", msg=dspark_bad):
                    BG.run_maya_core_serve_session(
                        cmd,
                        [{"max_new": 6, "prompt_ids": [10, 11, 12]}],
                        env={"MOCK_FAULT": dspark_bad, "MOCK_INFO_SPEC": "dspark", "MOCK_INFO_MTP": "1", "MOCK_INFO_LOOKUP": "0"},
                        cmd_prefix_len=len(mock_bin),
                    )

            # 4. Native DSpark with max_new=6 and 4 offers / 4 accepts (1 step at g=1: p=4, a=4 -> 1+5=6 tokens) PASSES!
            res_ds44 = BG.run_maya_core_serve_session(
                cmd,
                [{"max_new": 6, "prompt_ids": [10, 11, 12]}],
                env={"MOCK_FAULT": "dspark_max6_4_4_len", "MOCK_INFO_SPEC": "dspark", "MOCK_INFO_MTP": "1", "MOCK_INFO_LOOKUP": "0"},
                cmd_prefix_len=len(mock_bin),
            )
            self.assertEqual((res_ds44[0].drafts_offered, res_ds44[0].drafts_accepted), (4, 4))

        # 5. Exhaustive DP equivalence check of adaptive _is_native_dspark_draft_feasible & _is_spec_decoder_draft_feasible!
        for max_new in range(1, 9):
            # 5a. Adaptive native DSpark state machine: (g, mode, off, acc)
            ds_states: set[tuple[int, int, int, int]] = {(1, 0, 0, 0)}
            ds_frontier: list[tuple[int, int, int, int]] = [(1, 0, 0, 0)]
            while ds_frontier:
                g, mode, off, acc = ds_frontier.pop()
                if g >= max_new:
                    continue
                rem = max_new - g
                room = (rem - 1) if rem >= 2 else 0
                mcap = BG._DSPARK_MODE_CAP[mode]
                cap = min(mcap, room) if mcap > 0 and room > 0 else 0
                if mode in (3, 4, 5):
                    st = (g + 1, mode + 1, off, acc)
                    if st not in ds_states:
                        ds_states.add(st)
                        ds_frontier.append(st)
                elif room <= 0:
                    st = (g + 1, mode, off, acc)
                    if st not in ds_states:
                        ds_states.add(st)
                        ds_frontier.append(st)
                else:
                    # p = 0 (mid-sync prune): auto_drafts=1, miss_streak unchanged
                    st0 = (g + 1, 6 if mode == 0 else mode, off, acc)
                    if st0 not in ds_states:
                        ds_states.add(st0)
                        ds_frontier.append(st0)
                    for p in range(1, cap + 1):
                        # a = 0 -> adaptive miss cap
                        nm_miss = 1 if mode in (0, 6) else (2 if mode == 1 else 3)
                        stm = (g + 1, nm_miss, off + p, acc)
                        if stm not in ds_states:
                            ds_states.add(stm)
                            ds_frontier.append(stm)
                        for a in range(1, p + 1):
                            ng = g + a + 1
                            if ng <= max_new:
                                sth = (ng, 0, off + p, acc + a)
                                if sth not in ds_states:
                                    ds_states.add(sth)
                                    ds_frontier.append(sth)
            ds_len_reach = {(g, off, acc) for g, _m, off, acc in ds_states}
            ds_stop_reach = set(ds_len_reach)
            for g, mode, off, acc in list(ds_states):
                if g >= max_new:
                    continue
                rem = max_new - g
                room = (rem - 1) if rem >= 2 else 0
                mcap = BG._DSPARK_MODE_CAP[mode]
                cap = min(mcap, room) if mcap > 0 and room > 0 else 0
                for p in range(0, cap + 1):
                    for a in range(0, p + 1):
                        for u in range(1, min(a + 1, rem) + 1):
                            ds_stop_reach.add((g + u, off + p, acc + a))
            ds_max_off = max((s[1] for s in ds_stop_reach), default=0) + 2
            for gen in range(1, max_new + 1):
                for off in range(0, ds_max_off + 1):
                    for acc in range(0, off + 1):
                        self.assertEqual(
                            BG._is_native_dspark_draft_feasible(gen, max_new, "length", off, acc),
                            (gen, off, acc) in ds_len_reach,
                            f"dspark length mismatch max_new={max_new} gen={gen} off={off} acc={acc}",
                        )
                        self.assertEqual(
                            BG._is_native_dspark_draft_feasible(gen, max_new, "stop", off, acc),
                            (gen, off, acc) in ds_stop_reach,
                            f"dspark stop mismatch max_new={max_new} gen={gen} off={off} acc={acc}",
                        )

            # 5b. spec_decoder exact DP equivalence across k_max in (1, 3, 15)
            for k_max in (1, 3, 15):
                reachable: set[tuple[int, int, int]] = {(1, 0, 0)}
                frontier: list[tuple[int, int, int]] = [(1, 0, 0)]
                while frontier:
                    g, off, acc = frontier.pop()
                    if g >= max_new:
                        continue
                    cap = min(k_max, max_new - 1 - g) if (max_new - g) >= 2 else 0
                    for p in range(0, cap + 1):
                        for a in range(0, p + 1):
                            ng = g + a + 1
                            if ng <= max_new:
                                st = (ng, off + p, acc + a)
                                if st not in reachable:
                                    reachable.add(st)
                                    frontier.append(st)
                stop_reach: set[tuple[int, int, int]] = set(reachable)
                for g, off, acc in list(reachable):
                    if g >= max_new:
                        continue
                    cap = min(k_max, max_new - 1 - g) if (max_new - g) >= 2 else 0
                    for p in range(0, cap + 1):
                        for a in range(0, p + 1):
                            if a >= 1 and g + a <= max_new:
                                stop_reach.add((g + a, off + p, acc + a))
                            if g + a + 1 <= max_new:
                                stop_reach.add((g + a + 1, off + p, acc + a))
                max_off_lim = max((s[1] for s in stop_reach), default=0) + 2
                for gen in range(1, max_new + 1):
                    for off in range(0, max_off_lim + 1):
                        for acc in range(0, off + 1):
                            self.assertEqual(
                                BG._is_spec_decoder_draft_feasible(gen, max_new, "length", off, acc, k_max=k_max),
                                (gen, off, acc) in reachable,
                                f"spec length mismatch k={k_max} max_new={max_new} gen={gen} off={off} acc={acc}",
                            )
                            self.assertEqual(
                                BG._is_spec_decoder_draft_feasible(gen, max_new, "stop", off, acc, k_max=k_max),
                                (gen, off, acc) in stop_reach,
                                f"spec stop mismatch k={k_max} max_new={max_new} gen={gen} off={off} acc={acc}",
                            )

    def test_r7_p0_10_poll_oserror_cleanup_and_closehandle_preserves_handle(self) -> None:
        # 1. proc.poll() raising OSError during cleanup on unassigned suspended Windows child MUST NOT skip
        #    Job close, proc.kill(), proc.wait(), taskkill fallback, or survivor reporting!
        events: List[str] = []

        class _PollErrProc:
            pid = 515151
            _handle = 0x5555

            def poll(self) -> Any:
                events.append("poll")
                raise OSError("poll access denied")

            def terminate(self) -> None:
                events.append("terminate")

            def kill(self) -> None:
                events.append("kill")

            def wait(self, timeout: Optional[float] = None) -> int:
                events.append("wait")
                raise BG.subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0.05)

        class _PollErrK32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                return 0x601

            def SetInformationJobObject(self, handle: int, cls: int, ptr: Any, sz: int) -> int:
                return 1

            def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                return 0  # fail assignment while child is suspended

            def CloseHandle(self, handle: int) -> int:
                events.append(f"CloseHandle:{handle:#x}")
                return 1

        class _FakeTaskkill:
            returncode = 1
            stderr = b"taskkill err"
            stdout = b""

        def _fake_run(*a: Any, **kw: Any) -> _FakeTaskkill:
            events.append("taskkill")
            return _FakeTaskkill()

        with self.assertRaises(OSError) as ctx_win:
            BG._spawn_windows_process_in_job(
                ["maya-core"],
                {},
                kernel32=_PollErrK32(),
                popen_fn=lambda *a, **kw: _PollErrProc(),
                _run_fn=_fake_run,
            )
        msg_win = str(ctx_win.exception)
        self.assertIn("AssignProcessToJobObject failed", msg_win)
        self.assertIn("poll access denied", msg_win)
        self.assertIn("survivor pid=515151", msg_win)
        self.assertIn("kill", events)
        self.assertIn("wait", events)
        self.assertIn("taskkill", events)
        self.assertIn("CloseHandle:0x601", events)

        # 2. POSIX _terminate_process_tree with poll() raising OSError (with isolated os.killpg/os.kill/os.getpgid!)
        posix_events: List[str] = []

        class _PosixPollErrProc:
            pid = 999996

            def poll(self) -> Any:
                posix_events.append("poll")
                raise OSError("posix poll error")

            def terminate(self) -> None:
                posix_events.append("terminate")

            def kill(self) -> None:
                posix_events.append("kill")

            def wait(self, timeout: Optional[float] = None) -> int:
                posix_events.append("wait")
                raise BG.subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0.05)

        orig_killpg = getattr(BG.os, "killpg", None)
        orig_kill = getattr(BG.os, "kill", None)
        orig_getpgid = getattr(BG.os, "getpgid", None)
        try:
            if orig_killpg is not None:
                BG.os.killpg = lambda pg, sig: posix_events.append(f"killpg:{pg}:{int(sig)}")  # type: ignore[assignment]
            if orig_kill is not None:
                BG.os.kill = lambda p, sig: posix_events.append(f"kill:{p}:{int(sig)}")  # type: ignore[assignment]
            if orig_getpgid is not None:
                BG.os.getpgid = lambda p: p  # type: ignore[assignment]
            with self.assertRaisesRegex(TimeoutError, "posix poll error"):
                BG._terminate_process_tree(
                    _PosixPollErrProc(),  # type: ignore[arg-type]
                    pgid=999996,
                    grace_s=0.05,
                    _platform_name="posix",
                )
            self.assertIn("kill", posix_events)
            self.assertIn("wait", posix_events)
        finally:
            if orig_killpg is not None:
                BG.os.killpg = orig_killpg  # type: ignore[assignment]
            if orig_kill is not None:
                BG.os.kill = orig_kill  # type: ignore[assignment]
            if orig_getpgid is not None:
                BG.os.getpgid = orig_getpgid  # type: ignore[assignment]

        # 3. _WindowsJobObject.close() MUST NOT clear self._handle before CloseHandle succeeds!
        close_attempts = [0]

        class _FlakyCloseK32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                return 0x707

            def SetInformationJobObject(self, handle: int, cls: int, ptr: Any, sz: int) -> int:
                return 1

            def CloseHandle(self, handle: int) -> int:
                close_attempts[0] += 1
                return 0 if close_attempts[0] == 1 else 1

        job = BG._WindowsJobObject(kernel32=_FlakyCloseK32())
        job.create_and_configure()
        self.assertEqual(job._handle, 0x707)
        with self.assertRaisesRegex(OSError, "CloseHandle failed"):
            job.close()
        # Handle MUST still be preserved after failed CloseHandle!
        self.assertEqual(job._handle, 0x707)
        # Retry succeeds and clears _handle to None!
        job.close()
        self.assertIsNone(job._handle)

    def test_r7_p1_02_p1_03_p1_06_drafting_parity_tail_and_posix_safety(self) -> None:
        # P1-02 (a): Reject spec=mtp+lookup on module --drafting on (without lookup flag),
        #            handle native DFlash2 default lookup cleanly, and reject unknown INFO spec= strings!
        cmd_mod_on = BG.build_maya_core_serve_cmd("maya-core", "glm53.gguf", gpus=(0,), kv="q8", drafting="on")
        with self.assertRaisesRegex(RuntimeError, "contradicts --drafting on"):
            BG._validate_startup_drafting_info(
                {"spec": "mtp+lookup", "mtp": 1, "lookup": 1},
                serve_cmd=cmd_mod_on,
                model_id="glm53",
            )
        # Also caught when model_id is omitted and inferred from INFO engine_kind!
        with self.assertRaisesRegex(RuntimeError, "contradicts --drafting on"):
            BG._validate_startup_drafting_info(
                {"engine_kind": "ds4", "spec": "mtp+lookup", "mtp": 1, "lookup": 1},
                serve_cmd=cmd_mod_on,
            )

        # Native qwen4moe DFlash2 default lookup (q4_main.cpp:2896: so.draft.lookup = (a.drafting != "off"))!
        cmd_nat_dflash = BG.build_maya_core_serve_cmd(
            "maya-core", "q4.gguf", gpus=(0,), kv="q8", draft_dflash2_model="dflash.gguf"
        )
        BG._validate_startup_drafting_info(
            {"spec": "dflash2+lookup", "mtp": 0, "lookup": 1},
            serve_cmd=cmd_nat_dflash,
            model_id="qwen4moe",
        )
        cmd_nat_dflash_off = BG.build_maya_core_serve_cmd(
            "maya-core", "q4.gguf", gpus=(0,), kv="q8", draft_dflash2_model="dflash.gguf", drafting="off"
        )
        BG._validate_startup_drafting_info(
            {"spec": "dflash2", "mtp": 0, "lookup": 0},
            serve_cmd=cmd_nat_dflash_off,
            model_id="qwen4moe",
        )
        # Module glm53 DFlash2 default has lookup=0; explicit --drafting lookup has lookup=1!
        cmd_mod_dflash = BG.build_maya_core_serve_cmd(
            "maya-core", "glm53.gguf", gpus=(0,), kv="q8", draft_dflash2_model="dflash.gguf"
        )
        BG._validate_startup_drafting_info(
            {"spec": "dflash2", "mtp": 0, "lookup": 0},
            serve_cmd=cmd_mod_dflash,
            model_id="glm53",
        )
        cmd_mod_dflash_lk = BG.build_maya_core_serve_cmd(
            "maya-core", "glm53.gguf", gpus=(0,), kv="q8", draft_dflash2_model="dflash.gguf", drafting="lookup"
        )
        BG._validate_startup_drafting_info(
            {"spec": "dflash2+lookup", "mtp": 0, "lookup": 1},
            serve_cmd=cmd_mod_dflash_lk,
            model_id="glm53",
        )

        # Unknown INFO spec= string rejected at startup AND protocol validation AND evaluate_ceiling_entry!
        with self.assertRaisesRegex(RuntimeError, "unknown or malformed startup INFO spec"):
            BG._validate_startup_drafting_info({"spec": "mystery_spec", "mtp": 0, "lookup": 0})

        t5060 = BG.resolve_topology("1x_rtx5060ti")
        c_glm = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["glm53"], kv_format="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        e_mod_lk = BG.evaluate_ceiling_entry(
            "glm53",
            t5060,
            cmd_mod_on,
            delivered_p512_tps=c_glm.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_glm.tg128_ceiling_tps * 0.90,
            ceiling=c_glm,
            repeatable_parity=parity_ok,
            draft_enabled=True,
            draft_mode="mtp+lookup",
            draft_configured="mtp+lookup",
            drafts_accepted=8,
            drafts_offered=10,
            draft_source_offers={"ds_offered": 8, "lk_offered": 2},
        )
        self.assertFalse(e_mod_lk.passed)
        self.assertTrue(any("forbids lookup" in f for f in e_mod_lk.failures))

        e_unk_spec = BG.evaluate_ceiling_entry(
            "glm53",
            t5060,
            cmd_mod_on,
            delivered_p512_tps=c_glm.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_glm.tg128_ceiling_tps * 0.90,
            ceiling=c_glm,
            repeatable_parity=parity_ok,
            draft_enabled=True,
            draft_mode="bogus_spec",
            draft_configured="bogus_spec",
            drafts_accepted=8,
            drafts_offered=10,
            draft_source_offers={"ds_offered": 10, "lk_offered": 0},
        )
        self.assertFalse(e_unk_spec.passed)
        self.assertTrue(any("unknown configured drafting spec" in f for f in e_unk_spec.failures))

        # P1-03 (a): Validate ALL exported RepeatableParityVerdict fields & strict bool on draft_observed!
        c_q8 = BG.compute_hardware_ceiling(t5060, BG.MODEL_CEILING_PROFILES["qwen4moe"], kv_format="q8")
        cmd_q8 = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", gpus=(0,), kv="q8")
        e_base = BG.evaluate_ceiling_entry(
            "qwen4moe",
            t5060,
            cmd_q8,
            delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
            ceiling=c_q8,
            repeatable_parity=parity_ok,
        )
        bad_parities = [
            BG.RepeatableParityVerdict(expected_tokens=128, exact=True, matched_tokens=float("nan"), total_tokens=128, first_mismatch_index=None, status="128/128 EXACT"),  # type: ignore[arg-type]
            BG.RepeatableParityVerdict(expected_tokens=128, exact=True, matched_tokens=float("inf"), total_tokens=128, first_mismatch_index=None, status="128/128 EXACT"),  # type: ignore[arg-type]
            BG.RepeatableParityVerdict(expected_tokens=128, exact=True, matched_tokens=True, total_tokens=128, first_mismatch_index=None, status="128/128 EXACT"),  # type: ignore[arg-type]
            BG.RepeatableParityVerdict(expected_tokens=128, exact=True, matched_tokens=127, total_tokens=128, first_mismatch_index=None, status="128/128 EXACT"),
            BG.RepeatableParityVerdict(expected_tokens=128, exact=False, matched_tokens=50, total_tokens=128, first_mismatch_index=10, status="MISMATCH"),
        ]
        for bp in bad_parities:
            with self.assertRaises(ValueError, msg=f"entry must reject {bp!r}"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe",
                    t5060,
                    cmd_q8,
                    delivered_p512_tps=c_q8.p512_ceiling_tps * 0.90,
                    delivered_tg128_tps=c_q8.tg128_ceiling_tps * 0.90,
                    ceiling=c_q8,
                    repeatable_parity=bp,
                )
            with self.assertRaises(ValueError, msg=f"report must reject {bp!r}"):
                BG.build_ceiling_report([BG.CeilingBenchEntry(**{**e_base.__dict__, "repeatable_parity": bp})], mode="dry_run")

        # Non-bool draft_observed rejected at build_ceiling_report!
        for bad_obs in (1, "true", "false"):
            e_bad_obs = BG.CeilingBenchEntry(**{**e_base.__dict__, "draft_observed": bad_obs})  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "draft_observed must be a bool"):
                BG.build_ceiling_report([e_bad_obs], mode="dry_run")

        # P1-03 (b): Preserve native q8:tail128 tail end-to-end in exported ServeHardwareValidation.effective_kv!
        with tempfile.TemporaryDirectory(prefix="maya-v2-r7tail-") as tmp:
            tmp_dir = Path(tmp)
            mock_bin = _make_mock_engine_cmd(tmp_dir)
            fake_model = tmp_dir / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            rep_tail = BG.run_6topo_ceiling_live(
                binary=mock_bin,
                model_path=fake_model,
                model_id="qwen4moe",
                topology_id="1x_rtx5060ti",
                kv="q8:tail128",
                smoke_mode=True,
                host_gpus=_mock_host_5060((0,)),
            )
            self.assertTrue(rep_tail.passed)
            e_tail = rep_tail.entries[0]
            self.assertEqual(e_tail.ceiling.kv_format, "q8:tail128")
            self.assertEqual(e_tail.session_hardware_verification["fast_speed"]["effective_kv"], "q8:tail128")
            self.assertEqual(e_tail.session_hardware_verification["repeatable_speed"]["effective_kv"], "q8:tail128")
            self.assertIn("--kv-tail", e_tail.serve_cmd)
            self.assertIn("128", e_tail.serve_cmd)

    def test_r8_all_round7_review_blockers_closed(self) -> None:
        """Regression suite closing ALL 5 P0 + 3 P1 blockers from Round 7 review (Comment 204)."""
        t5060 = BG.resolve_topology("1x_rtx5060ti")
        t2x = BG.resolve_topology("2x_rtx5060ti")
        prof_q4 = BG.MODEL_CEILING_PROFILES["qwen4moe"]
        c_1x = BG.compute_hardware_ceiling(t5060, prof_q4, kv_format="q8")
        c_2x = BG.compute_hardware_ceiling(t2x, prof_q4, kv_format="q8")
        cmd_1x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", backend="cuda", gpus=(0,), max_context=2048, kv="q8")
        cmd_2x = BG.build_maya_core_serve_cmd("maya-core", "q4.gguf", backend="cuda", gpus=(0, 1), max_context=468032, kv="q8")
        parity_ok = BG.evaluate_repeatable_parity(list(range(128)), list(range(128)))
        probes = BG.build_recall_2334_probes(context_tokens=468000, num_probes=10)

        # --- P0-01 (a): Mixing cases from two different recall runs/sessions into one 10/10 verdict MUST FAIL! ---
        fplan_a, cases_run_a = _make_frozen_recall_cases(
            probes, model_id="qwen4moe", topology_id="2x_rtx5060ti", context_tokens=468000,
            recall_origin="live", kv_format="q8", serve_cmd=cmd_2x,
            fast_session_id="live:fast_recall:runA", repeatable_session_id="live:repeatable_recall:runA",
        )
        _, cases_run_b = _make_frozen_recall_cases(
            probes, model_id="qwen4moe", topology_id="2x_rtx5060ti", context_tokens=468000,
            recall_origin="live", kv_format="q8", serve_cmd=cmd_2x,
            fast_session_id="live:fast_recall:runB", repeatable_session_id="live:repeatable_recall:runB",
        )
        cherry_picked = list(cases_run_a[:9]) + [cases_run_b[9]]
        with self.assertRaisesRegex(ValueError, "session_id"):
            BG.evaluate_recall_2334(
                cherry_picked, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="q8",
                frozen_plan=fplan_a, release_evidence=True, recall_origin="live", model_id="qwen4moe", serve_cmd=cmd_2x,
            )

        # --- P0-01 (b): Cross-session checkpoint_id mismatch (fast_speed != fast_recall or != serve_cmd) MUST FAIL! ---
        v_ok = BG.evaluate_recall_2334(
            cases_run_a, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="q8",
            frozen_plan=fplan_a, release_evidence=True, recall_origin="live", model_id="qwen4moe", serve_cmd=cmd_2x,
        )
        hw_bad_speed_ckpt = _mock_live_session_hw(
            topology_id="2x_rtx5060ti", include_recall=True, recall_verdict=v_ok, serve_cmd=cmd_2x
        )
        hw_bad_speed_ckpt["fast_speed"]["checkpoint_id"] = "model:different.gguf"
        with self.assertRaisesRegex(ValueError, "checkpoint_id"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t2x, cmd_2x,
                delivered_p512_tps=c_2x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_2x.tg128_ceiling_tps * 0.90,
                ceiling=c_2x, repeatable_parity=parity_ok, recall_2334=v_ok,
                vram_verified=True, vram_source="serve_vram+host_probe", entry_origin="live",
                session_hardware_verification=hw_bad_speed_ckpt,
            )

        # --- P0-01 (c): Conflicting case kv_format tail string vs kv_tail_tokens MUST FAIL before normalization! ---
        bad_tail_cases = list(cases_run_a)
        bad_tail_cases[0] = BG.Recall2334Case(
            **{**bad_tail_cases[0].__dict__, "kv_format": "q8:tail256", "kv_tail_tokens": 128}
        )
        with self.assertRaisesRegex(ValueError, "conflicting KV tail"):
            BG.evaluate_recall_2334(
                bad_tail_cases, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="q8:tail128",
                frozen_plan=fplan_a, release_evidence=True, recall_origin="live", model_id="qwen4moe", serve_cmd=cmd_2x,
            )
        bad_tail_zero = list(cases_run_a)
        bad_tail_zero[0] = BG.Recall2334Case(
            **{**bad_tail_zero[0].__dict__, "kv_format": "q8:tail0", "kv_tail_tokens": 128}
        )
        with self.assertRaisesRegex(ValueError, "conflicting KV tail"):
            BG.evaluate_recall_2334(
                bad_tail_zero, topology_id="2x_rtx5060ti", context_tokens=468000, kv_format="q8:tail128",
                frozen_plan=fplan_a, release_evidence=True, recall_origin="live", model_id="qwen4moe", serve_cmd=cmd_2x,
            )

        # --- P0-07 (a): GLM NextN eh_proj wrong shape, invalid type, or truncated EOF MUST NOT count as bound! ---
        with tempfile.TemporaryDirectory(prefix="maya-v2-r8p007-") as tmp:
            td = Path(tmp)
            glm_meta = [
                ("general.architecture", "str", "glm5"),
                ("glm5.block_count", "u32", 46),
                ("glm5.embedding_length", "u32", 4096),
                ("glm5.nextn_predict_layers", "u32", 1),
            ]
            # Wrong shape (4096, 4096) instead of (8192, 4096) -> not bound -> 46L rejected as out-of-scope!
            g_shape = td / "glm-bad-shape.gguf"
            _write_minimal_gguf(g_shape, glm_meta, tensors=[("blk.45.nextn.eh_proj.weight", (4096, 4096), 1, 0)], pad_bytes=0)
            with open(g_shape, "ab") as fh:
                fh.truncate(70 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "bound_final_nextn=False"):
                BG.derive_model_ceiling_profile_from_file("glm53", g_shape, kv_format="q8", release_evidence=True)
            # Invalid GGUF type 999 -> not bound!
            g_type = td / "glm-bad-type.gguf"
            _write_minimal_gguf(g_type, glm_meta, tensors=[("blk.45.nextn.eh_proj.weight", (8192, 4096), 999, 0)], pad_bytes=0)
            with open(g_type, "ab") as fh:
                fh.truncate(70 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "bound_final_nextn=False"):
                BG.derive_model_ceiling_profile_from_file("glm53", g_type, kv_format="q8", release_evidence=True)
            # Truncated payload past EOF (only 1024 bytes instead of 64 MiB) -> not bound!
            g_eof = td / "glm-trunc-eof.gguf"
            _write_minimal_gguf(g_eof, glm_meta, tensors=[("blk.45.nextn.eh_proj.weight", (8192, 4096), 1, 0)], pad_bytes=1024)
            with self.assertRaisesRegex(ValueError, "bound_final_nextn=False"):
                BG.derive_model_ceiling_profile_from_file("glm53", g_eof, kv_format="q8", release_evidence=True)

        # --- P0-07 (b): ShippingParityEvidence designated version/build, -m/--gguf alias, and JSON round-trip! ---
        low_p = c_1x.p512_ceiling_tps * 0.70
        low_d = c_1x.tg128_ceiling_tps * 0.70
        good_ship = _make_shipping_parity_evidence(
            model_id="qwen4moe", topology_id=t5060.topology_id, ceiling=c_1x,
            delivered_p512_tps=low_p, delivered_tg128_tps=low_d, ratio=1.05, serve_cmd=cmd_1x,
        )
        # JSON round-trip MUST preserve exact measurement_id!
        rt_ship = BG._coerce_shipping_parity_evidence(json.loads(json.dumps(good_ship.to_dict())))
        assert rt_ship is not None
        self.assertEqual(BG.compute_shipping_parity_measurement_id(rt_ship), good_ship.measurement_id)
        # -m alias in baseline_command accepted and normalized!
        alias_bcmd = ("maya-core-v1.2.48", "--serve", "-m", "q4.gguf", "--backend", "cuda", "--gpus", "0", "--kv", "q8")
        ev_alias0 = BG.ShippingParityEvidence(
            **{**good_ship.__dict__, "baseline_version": "v1.2.48", "baseline_build": "v1.2.48-cuda-shipping", "baseline_command": alias_bcmd}
        )
        ev_alias = BG.ShippingParityEvidence(**{**ev_alias0.__dict__, "measurement_id": BG.compute_shipping_parity_measurement_id(ev_alias0)})
        e_alias = BG.evaluate_ceiling_entry(
            "qwen4moe", t5060, cmd_1x, delivered_p512_tps=low_p, delivered_tg128_tps=low_d,
            ceiling=c_1x, repeatable_parity=parity_ok, shipping_parity_verified=True, shipping_parity_evidence=ev_alias,
        )
        self.assertTrue(e_alias.passed)
        # Arbitrary/unpinned baseline_version or unpinned baseline_build MUST BE REJECTED!
        for bad_ver, bad_bld in (("v0.1.0", "v0.1.0-custom"), ("v1.2.48", "v1.2.48-dev-dirty"), ("v1.2.48", "v1.2.43-cuda")):
            ev_b0 = BG.ShippingParityEvidence(**{**good_ship.__dict__, "baseline_version": bad_ver, "baseline_build": bad_bld})
            ev_b = BG.ShippingParityEvidence(**{**ev_b0.__dict__, "measurement_id": BG.compute_shipping_parity_measurement_id(ev_b0)})
            with self.assertRaisesRegex(ValueError, "baseline_version|baseline_build"):
                BG.evaluate_ceiling_entry(
                    "qwen4moe", t5060, cmd_1x, delivered_p512_tps=low_p, delivered_tg128_tps=low_d,
                    ceiling=c_1x, repeatable_parity=parity_ok, shipping_parity_verified=True, shipping_parity_evidence=ev_b,
                )

        # --- P0-07 (c): active_params=0 MUST NEVER allow halving p512_ceiling_tps! ---
        c_zero_ap = BG.HardwareCeiling(
            **{
                **c_1x.__dict__,
                "active_params": 0.0,
                "p512_ceiling_tps": c_1x.p512_ceiling_tps * 0.5,
                "measured_p512_ceiling_tps": c_1x.measured_p512_ceiling_tps * 0.5,
            }
        )
        with self.assertRaisesRegex(ValueError, "active_params"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, cmd_1x,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.45,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_zero_ap, repeatable_parity=parity_ok,
            )

        # --- P0-08 (a): Equivalent UUID spellings canonicalize identically & catch duplicates! ---
        u1 = BG._normalize_gpu_uuid("GPU-11111111-2222-3333-4444-555555555555")
        u2 = BG._normalize_gpu_uuid("11111111-2222-3333-4444-555555555555")
        u3 = BG._normalize_gpu_uuid("11111111222233334444555555555555")
        self.assertEqual(u1, "gpu-11111111-2222-3333-4444-555555555555")
        self.assertEqual(u1, u2)
        self.assertEqual(u1, u3)

        # --- P0-08 (b): Cross-session physical device swap (fast_speed != repeatable_speed PCI) MUST FAIL! ---
        hw_swap_gpu = _mock_live_session_hw(topology_id="1x_rtx5060ti", serve_cmd=cmd_1x)
        hw_swap_gpu["repeatable_speed"]["mapped_devices"][0]["pci"] = "0000:09:00.0"
        hw_swap_gpu["repeatable_speed"]["mapped_devices"][0]["matched_id_value"] = "0000:09:00.0"
        with self.assertRaisesRegex(ValueError, "cross-session physical GPU PCI mismatch"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, cmd_1x,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_1x, repeatable_parity=parity_ok,
                vram_verified=True, vram_source="serve_vram+host_probe", entry_origin="live",
                session_hardware_verification=hw_swap_gpu,
            )

        # --- P0-08 (c): Plain Q8 command omitting BOTH --backend and --gpus MUST resolve to CPU & fail GPU topology! ---
        plain_cpu_cmd = ("maya-core", "--serve", "--model", "q4.gguf", "--kv", "q8")
        self.assertEqual(BG._resolve_cmd_backend_and_gpus(plain_cpu_cmd), ("cpu", ()))
        with self.assertRaisesRegex(ValueError, "resolved backend 'cpu'"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, plain_cpu_cmd,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_1x, repeatable_parity=parity_ok,
            )

        # --- P0-09 (a): Buffered partial token before GEN ('READY ...\nT 7' then '\nDONE ...') MUST FAIL! ---
        with tempfile.TemporaryDirectory(prefix="maya-v2-r8p009-") as tmp:
            td = Path(tmp)
            mock_bin = _make_mock_engine_cmd(td)
            fake_model = td / "tiny.gguf"
            _write_minimal_gguf(fake_model, [("general.architecture", "str", "qwen4exp")], pad_bytes=4096)
            cmd_m = BG.build_maya_core_serve_cmd(mock_bin, fake_model, backend="cuda", gpus=(0,), max_context=2048, kv="q8")
            r_fd, w_fd = os.pipe()
            out_reader = os.fdopen(r_fd, "rb", buffering=0)
            out_writer = os.fdopen(w_fd, "wb", buffering=0)

            class _FakePartialStdin:
                def write(self, data: Any) -> int:
                    if b"\n" in bytes(data):
                        out_writer.write(b"\nDONE 1 1 3 0 0 0 0 0 1.0 1.0 length\n")
                        out_writer.flush()
                    return len(data)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    pass

            class _FakePartialProc:
                def __init__(self) -> None:
                    self.pid = 999995
                    self.stdin = _FakePartialStdin()
                    self.stdout = out_reader
                    self.stderr = io.BytesIO(b"")

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: Optional[float] = None) -> int:
                    return 0

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

            # Chunk 1 contains READY plus a partial 'T 7' line WITHOUT newline BEFORE GEN is sent!
            out_writer.write(
                b"INFO engine=0.1.0-mock engine_kind=qwen4moe arch=qwen4exp context=2048 kv=q8 backend=cuda eos=558\n"
                b"INFO experts=16 expert_slots=16 ram_slots=0 vision=none spec=off mtp=0 lookup=0 gpus=1\n"
                b"READY 2048 stop pause\nT 7"
            )
            out_writer.flush()
            orig_popen = BG.subprocess.Popen
            orig_run = BG.subprocess.run
            orig_win_spawn = BG._spawn_windows_process_in_job
            orig_killpg = getattr(BG.os, "killpg", None)
            orig_kill = getattr(BG.os, "kill", None)
            orig_getpgid = getattr(BG.os, "getpgid", None)
            try:
                BG.subprocess.Popen = lambda *a, **kw: _FakePartialProc()  # type: ignore[assignment]
                BG.subprocess.run = lambda *a, **kw: type("_R", (), {"returncode": 0, "stdout": b"", "stderr": b""})()  # type: ignore[assignment]
                if os.name == "nt":
                    BG._spawn_windows_process_in_job = lambda c, kw, **ex: (_FakePartialProc(), None)  # type: ignore[assignment]
                if orig_killpg is not None:
                    BG.os.killpg = lambda pg, sig: None  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = lambda p, sig: None  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = lambda p: p  # type: ignore[assignment]
                with self.assertRaisesRegex(RuntimeError, "unsolicited|partial|idle|pre_write"):
                    BG.run_maya_core_serve_session(
                        cmd_m, [{"max_new": 1, "prompt_ids": [10, 11, 12]}], cmd_prefix_len=len(mock_bin)
                    )
            finally:
                BG.subprocess.Popen = orig_popen  # type: ignore[assignment]
                BG.subprocess.run = orig_run  # type: ignore[assignment]
                BG._spawn_windows_process_in_job = orig_win_spawn  # type: ignore[assignment]
                if orig_killpg is not None:
                    BG.os.killpg = orig_killpg  # type: ignore[assignment]
                if orig_kill is not None:
                    BG.os.kill = orig_kill  # type: ignore[assignment]
                if orig_getpgid is not None:
                    BG.os.getpgid = orig_getpgid  # type: ignore[assignment]
                for fh in (out_writer, out_reader):
                    try:
                        fh.close()
                    except OSError:
                        pass

        # --- P0-09 (b): Adaptive DSpark miss cap rejects max_new=6, 10/0 (max is 4+1+1+0+0=6)! ---
        self.assertFalse(BG._is_native_dspark_draft_feasible(6, 6, "length", 10, 0))
        self.assertFalse(BG._is_native_dspark_draft_feasible(6, 6, "length", 7, 0))
        self.assertTrue(BG._is_native_dspark_draft_feasible(6, 6, "length", 6, 0))

        # --- P0-09 (c): --spec 2 caps k_max=1 -> rejects max_new=4, 2/2! ---
        self.assertEqual(BG._effective_spec_decoder_k_max("mtp+lookup", 2), 1)
        self.assertFalse(BG._is_spec_decoder_draft_feasible(4, 4, "length", 2, 2, k_max=1))
        self.assertTrue(BG._is_spec_decoder_draft_feasible(4, 4, "length", 1, 1, k_max=1))
        res_spec2 = BG.ServeProtocolResult(
            ready_context=2048,
            info={"spec": "mtp", "mtp": 1, "lookup": 0, "eos": "558"},
            vram_lines=(),
            tokens=(10, 11, 12, 13),
            prompt_tokens=3,
            reused=0,
            generated=4,
            drafts_accepted=2,
            drafts_offered=2,
            cache_hits=0,
            cache_lookups=0,
            prompt_ms=1.0,
            decode_ms=1.0,
            finish="length",
            prefill_tps=3000.0,
            decode_tps=4000.0,
            draft_acceptance_rate=1.0,
            dp_fields={"kept": 2, "offered": 2, "ds_kept": 2, "ds_offered": 2, "lk_kept": 0, "lk_offered": 0, "rounds": 0},
        )
        with self.assertRaisesRegex(RuntimeError, "impossible draft counts"):
            BG.validate_serve_protocol_result(
                res_spec2, expected_prompt_tokens=3, expected_max_new=4, expected_spec_window=2
            )

        # --- P0-10: Unconditional post-terminate WinJob close retry & retention on persistent failure! ---
        BG._drain_retained_windows_jobs()
        close_calls = [0]

        class _AlwaysFailCloseK32:
            def CreateJobObjectW(self, sa: Any, name: Any) -> int:
                return 0x808

            def SetInformationJobObject(self, handle: int, cls: int, ptr: Any, sz: int) -> int:
                return 1

            def AssignProcessToJobObject(self, handle: int, proc_h: int) -> int:
                return 0

            def CloseHandle(self, handle: int) -> int:
                close_calls[0] += 1
                return 0

        class _DeadMiniProc:
            pid = 88888
            _handle = 0x999
            stdin = None
            stdout = None
            stderr = None

            def poll(self) -> int:
                return 0

            def kill(self) -> None:
                pass

            def wait(self, timeout: Optional[float] = None) -> int:
                return 0

        with self.assertRaises(OSError) as ctx_ret:
            BG._spawn_windows_process_in_job(
                ["fake.exe"],
                {},
                kernel32=_AlwaysFailCloseK32(),
                popen_fn=lambda *a, **kw: _DeadMiniProc(),
                _run_fn=lambda *a, **kw: type("_R", (), {"returncode": 0, "stdout": b"", "stderr": b""})(),
            )
        self.assertGreaterEqual(close_calls[0], 2, "expected post-terminate Job close retry")
        retained_job = getattr(ctx_ret.exception, "retained_win_job", None)
        self.assertIsNotNone(retained_job)
        self.assertEqual(retained_job._handle, 0x808)
        drained = BG._drain_retained_windows_jobs()
        self.assertIn(retained_job, drained)

        # --- P1-02: Incomplete startup tuple, contradictory draft_requested, & drafting checks at aggregation! ---
        with self.assertRaisesRegex(RuntimeError, "incomplete startup INFO drafting tuple"):
            BG._validate_startup_drafting_info({"spec": "mtp", "mtp": 1})
        with self.assertRaisesRegex(ValueError, "contradicts serve_cmd inferred drafting"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, cmd_1x,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_1x, repeatable_parity=parity_ok,
                draft_requested="mtp",
            )
        e_valid_1x = BG.evaluate_ceiling_entry(
            "qwen4moe", t5060, cmd_1x,
            delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
            delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
            ceiling=c_1x, repeatable_parity=parity_ok,
        )
        # Tampered draft_source_offers with NaN or bool caught at aggregation!
        e_bad_dso = BG.CeilingBenchEntry(**{**e_valid_1x.__dict__, "draft_source_offers": {"ds_offered": True, "lk_offered": 0}})  # type: ignore[dict-item]
        with self.assertRaisesRegex(ValueError, "invalid draft_source_offers"):
            BG.build_ceiling_report([e_bad_dso], mode="dry_run")

        # --- P1-03: Disabled recall record NaN/bool AND physical_kv_storage / effective_kv_storage reconciliation! ---
        bad_disabled_recall = BG.Recall2334Verdict(
            **{**e_valid_1x.recall_2334.__dict__, "recall_ratio": float("nan")}
        )
        e_bad_dis_rec = BG.CeilingBenchEntry(**{**e_valid_1x.__dict__, "recall_2334": bad_disabled_recall})
        with self.assertRaisesRegex(ValueError, "disabled recall_ratio"):
            BG.build_ceiling_report([e_bad_dis_rec], mode="dry_run")

        hw_bad_phys = _mock_live_session_hw(topology_id="1x_rtx5060ti", serve_cmd=cmd_1x)
        hw_bad_phys["fast_speed"]["physical_kv_storage"] = "f16"
        with self.assertRaisesRegex(ValueError, "physical_kv_storage"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, cmd_1x,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_1x, repeatable_parity=parity_ok,
                vram_verified=True, vram_source="serve_vram+host_probe", entry_origin="live",
                session_hardware_verification=hw_bad_phys,
            )
        c_bad_eff_storage = BG.HardwareCeiling(**{**c_1x.__dict__, "effective_kv_storage": "f16"})
        with self.assertRaisesRegex(ValueError, "effective_kv_storage"):
            BG.evaluate_ceiling_entry(
                "qwen4moe", t5060, cmd_1x,
                delivered_p512_tps=c_1x.p512_ceiling_tps * 0.90,
                delivered_tg128_tps=c_1x.tg128_ceiling_tps * 0.90,
                ceiling=c_bad_eff_storage, repeatable_parity=parity_ok,
            )

    def test_backward_compatibility_with_legacy_cutover_bench_gate_cli(self) -> None:
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            self.assertEqual(BG.main(["--selftest"]), 0)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            self.assertEqual(BG.main(["--dry-run", "--require-all-models", "--json"]), 0)
        parsed = json.loads(buf2.getvalue())
        self.assertEqual(parsed["schema"], 1)
        self.assertEqual(parsed["gate"], "cutover_bench_parity")
        self.assertTrue(parsed["passed"])


# ---------------------------------------------------------------------------
# Live GPU CLI entry point (--live)
# ---------------------------------------------------------------------------


def _build_live_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run live v2 6-topology ceiling benchmark, 128/128 repeatable parity, and #2334 recall."
    )
    ap.add_argument("--live", action="store_true", help="Enable live GPU execution against a real maya-core binary")
    ap.add_argument("--binary", type=str, required=True, help="Path to compiled maya-core binary (preserves ./relative)")
    ap.add_argument("--model", type=Path, required=True, help="Path to model GGUF/FITQ/safetensors checkpoint")
    ap.add_argument("--model-id", default="qwen4moe", help="Canonical model id (qwen4moe, ik2, nemochonk, glm53, ds4, hy4)")
    ap.add_argument("--topology", default="1x_rtx5060ti", help="NVIDIA topology id (default: 1x_rtx5060ti)")
    ap.add_argument("--backend", default="cuda", help="maya-core --backend (default: cuda)")
    ap.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated visible GPU ids for --gpus (default: selected topology's device list)",
    )
    ap.add_argument("--max-context", type=int, default=2048, help="maya-core --max-context (default: 2048)")
    ap.add_argument("--kv", default="q8", help="maya-core --kv format (default: q8)")
    ap.add_argument("--profile", type=Path, help="Optional maya-core --profile path")
    ap.add_argument("--drafting", default="", help="Optional maya-core --drafting mode")
    ap.add_argument("--dfly2", type=Path, help="Optional --dfly2 drafter GGUF")
    ap.add_argument("--dspark", type=Path, help="Optional --dspark drafter path")
    ap.add_argument("--p512-len", type=int, default=512, help="Prefill prompt token count (default: 512)")
    ap.add_argument("--n-predict", type=int, default=128, help="Decode token count for repeatable parity (default: 128)")
    ap.add_argument("--target-ceiling-pct", type=float, default=80.0, help="Target hardware ceiling pct (default: 80.0)")
    ap.add_argument(
        "--bw-basis",
        choices=["measured_calibration", "spec_sheet"],
        default="measured_calibration",
        help="Bandwidth basis for ceiling grading (default: measured_calibration)",
    )
    ap.add_argument("--smoke", action="store_true", help="Smoke mode for tiny fixtures (verifies protocol, ceiling pct, 128/128 parity)")
    ap.add_argument("--recall-2334", action="store_true", help="Run #2334 10-probe end-of-list recall verification")
    ap.add_argument("--recall-context", type=int, default=BG.DEFAULT_RECALL_2334_CONTEXT, help="#2334 recall context length")
    ap.add_argument("--timeout-s", type=float, default=600.0, help="Default session/long-request timeout in seconds (default: 600)")
    ap.add_argument("--request-timeout-s", type=float, default=None, help="Per-request timeout in seconds for long prompts / 468K recall")
    ap.add_argument("--startup-timeout-s", type=float, default=None, help="Engine startup timeout in seconds waiting for READY")
    ap.add_argument("--require-all-models", action="store_true", help="Fail unless all 6 launch models are present")
    ap.add_argument("--json-out", type=Path, help="Optional path to write JSON report")
    ap.add_argument("--md-out", type=Path, help="Optional path to write Markdown report")
    return ap


def _run_live_cli(argv: Sequence[str]) -> int:
    ns = _build_live_parser().parse_args(list(argv))

    report = BG.run_6topo_ceiling_live(
        binary=ns.binary,
        model_path=ns.model,
        model_id=ns.model_id,
        topology_id=ns.topology,
        backend=ns.backend,
        gpus=ns.gpus,
        max_context=ns.max_context,
        kv=ns.kv,
        profile_path=ns.profile,
        drafting=ns.drafting or None,
        dfly2=ns.dfly2,
        dspark=ns.dspark,
        p512_tokens=ns.p512_len,
        tg128_gen_tokens=ns.n_predict,
        target_ceiling_pct=ns.target_ceiling_pct,
        bw_basis=ns.bw_basis,
        smoke_mode=ns.smoke,
        run_recall_2334=ns.recall_2334,
        recall_context=ns.recall_context,
        require_all_models=ns.require_all_models,
        timeout_s=ns.timeout_s,
        startup_timeout_s=ns.startup_timeout_s,
        per_request_timeout_s=ns.request_timeout_s,
    )

    json_text = BG.format_ceiling_json_report(report)
    md_text = BG.format_ceiling_markdown_report(report)
    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(json_text, encoding="utf-8")
    if ns.md_out is not None:
        ns.md_out.parent.mkdir(parents=True, exist_ok=True)
        ns.md_out.write_text(md_text, encoding="utf-8")
    print(json_text, end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    if "--live" in sys.argv[1:]:
        raise SystemExit(_run_live_cli(sys.argv[1:]))
    unittest.main()
