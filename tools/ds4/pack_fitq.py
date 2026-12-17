#!/usr/bin/env python3
"""tools/ds4/pack_fitq.py - Build a zero-copy maya-ds4 pack from a FITQ 1.0 DeepSeek-V4.1-Flash folder.

Supports:
  - Self-contained model.fitq (e.g. AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)
  - --table omit model.fitq paired with --engram <base-dir-with-shards-47-48> or --engram <engram_4bpw.fitq>
  - Both fused gate_up + down routed experts and separate w1/w3/w2 routed experts
  - Both exact-F32/BF16 and packed FITQ MTP (DSpark) layers

Writes <out> (default <model>/maya-ds4):
  ds4.txt, tensors.txt, fitq.txt, engram.bin, vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack as P  # reuse write_engram, write_tokenizer
import st as ST

CODE_W = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
CODE_ID = {"plain8": -1, "t2": 0, "t2p5": 1, "t3": 2, "t3p5": 3, "t4": 4, "t5": 5, "t6": 6}
CODE_CENTRE256 = {"plain8": 32768, "t2": 32347, "t2p5": 32347, "t3": 32347,
                  "t3p5": 5376, "t4": 7296, "t5": 29312, "t6": 28800}


def read_fitq_header(path: pathlib.Path) -> tuple[dict, int]:
    """Read FITQ 1.0 binary header -> (json_dict, payload_off)."""
    with path.open("rb") as f:
        prefix = f.read(16)
        if len(prefix) < 16 or prefix[:8] != b"FITQ\x01\x00\x00\x00":
            raise SystemExit(f"{path}: not a FITQ 1.0 file (bad magic)")
        hdr_len = struct.unpack("<Q", prefix[8:16])[0]
        raw = f.read(hdr_len)
        if len(raw) != hdr_len:
            raise SystemExit(f"{path}: truncated FITQ header")
    j = json.loads(raw.rstrip(b" ").decode("utf-8"))
    if j.get("format") != "FITQ" or j.get("version") != 1:
        raise SystemExit(f"{path}: unsupported FITQ format/version")
    return j, 16 + hdr_len


def strip_bytes(code: str, K: int) -> int:
    if code == "plain8":
        return K * 16
    return (K // 16) * CODE_W[code] * 4


def emit_fitq_line(name: str, code: str, fi: int, N: int, K: int, rot_in: int, rot_out: int,
                   unit: float, centre256: int, off_st: int, nb_st: int, off_sr: int, nb_sr: int,
                   off_os: int, nb_os: int, off_is: int, nb_is: int, in_bo: int = 0, out_bo: int = 0) -> str:
    return (f"f {name} {CODE_ID[code]} {fi} {N} {K} {rot_in} {rot_out} {unit:.17g} {centre256} "
            f"{off_st} {nb_st} {off_sr} {nb_sr} {off_os} {nb_os} {off_is} {nb_is} {in_bo} {out_bo}")


def pack_fitq(model_dir: pathlib.Path, out_dir: pathlib.Path, engram_path: pathlib.Path | None = None,
              skip_tokenizer: bool = False) -> None:
    fitq_files = sorted(model_dir.glob("*.fitq"))
    if len(fitq_files) != 1:
        raise SystemExit(f"{model_dir}: expected exactly one .fitq file, found {len(fitq_files)}")
    fitq_file = fitq_files[0]
    hdr, payload_off = read_fitq_header(fitq_file)
    tens = hdr["tensors"]
    meta = hdr.get("meta", {})

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = meta.get("model", {}).get("config")
        if not cfg:
            raise SystemExit(f"{model_dir}: missing config.json and meta.model.config")

    tc = cfg.get("text_config", cfg)
    o_groups = int(tc.get("o_groups", 8))
    o_lora = int(tc.get("o_lora_rank", 1024))
    ff = int(tc.get("moe_intermediate_size", 2304))

    files: list[str] = [fitq_file.name]
    tensor_lines: list[str] = []
    fitq_lines: list[str] = []
    extra_kv: dict[str, str] = {}

    # Collect sign tensor absolute offsets
    signs_map: dict[str, tuple[int, int]] = {}
    for name, rec in tens.items():
        if rec.get("kind") == "signs":
            off, nb = rec["parts"]["bits"]
            signs_map[name] = (payload_off + off, nb)

    def sign_info(rec: dict) -> tuple[int, int]:
        sn = rec.get("sign_in")
        if not sn:
            return (0, 0)
        if sn not in signs_map:
            raise SystemExit(f"missing sign tensor '{sn}' referenced by {rec}")
        return signs_map[sn]

    def add_exact_tensor(out_name: str, dtype: str, fi: int, abs_off: int, nb: int, shape: list[int]):
        dims = " ".join(str(x) for x in shape)
        tensor_lines.append(f"t {out_name} {dtype} {fi} {abs_off} {nb} {dims}".rstrip())

    def add_fitq_matrix(out_name: str, rec: dict, fi: int, row_start: int = 0, row_count: int | None = None):
        kind = rec["kind"]
        code = "plain8" if kind == "plain8" else rec["code"]
        N, K = int(rec["shape"][0]), int(rec["shape"][1])
        rn = N if row_count is None else row_count
        rot_in = int(rec.get("rot_in") or 1)
        rot_out = int(rec.get("rot_out") or 1)
        unit = 1.0 if code == "plain8" else float(rec.get("unit", 1.0))
        c256 = CODE_CENTRE256[code]
        parts = rec["parts"]
        st_key = "u8" if code == "plain8" else "streams"
        st_off0, st_nb0 = parts[st_key]
        sr_off0, sr_nb0 = parts["s_row"]
        sstr = strip_bytes(code, K)
        off_st = payload_off + st_off0 + (row_start // 16) * sstr
        nb_st = (rn // 16) * sstr if code != "plain8" else rn * K
        off_sr = payload_off + sr_off0 + row_start * 2
        nb_sr = rn * 2
        if "out_signs" in parts and rot_out > 1:
            os_off0, os_nb0 = parts["out_signs"]
            off_os = payload_off + os_off0 + (row_start // 32) * 4
            nb_os = ((rn + 31) // 32) * 4
            out_bo = row_start & 31
        else:
            off_os, nb_os, out_bo = 0, 0, 0
        off_is, nb_is = sign_info(rec)
        fitq_lines.append(emit_fitq_line(
            out_name, code, fi, rn, K, rot_in, rot_out, unit, c256,
            off_st, nb_st, off_sr, nb_sr, off_os, nb_os, off_is, nb_is, 0, out_bo
        ))

    engram_found: set[int] = set()

    for name, rec in sorted(tens.items()):
        kind = rec.get("kind")
        if kind == "signs":
            continue

        # 1. Token embedding (int8row)
        if name == "embed.weight" and kind == "int8row":
            u_off, u_nb = rec["parts"]["u8"]
            s_off, s_nb = rec["parts"]["scale"]
            add_exact_tensor("embed.weight", "FITQ_INT8ROW", 0, payload_off + u_off, u_nb, rec["shape"])
            add_exact_tensor("embed.weight.scale", "F16", 0, payload_off + s_off, s_nb, [rec["shape"][0]])
            continue

        # 2. Engram tables (int8row or packedrow)
        if ".engram.embed.weight" in name:
            lid = int(name.split(".")[1])
            engram_found.add(lid)
            if kind == "int8row":
                u_off, u_nb = rec["parts"]["u8"]
                s_off, s_nb = rec["parts"]["scale"]
                add_exact_tensor(name, "FITQ_INT8ROW", 0, payload_off + u_off, u_nb, rec["shape"])
                add_exact_tensor(name + ".scale", "F16", 0, payload_off + s_off, s_nb, [rec["shape"][0]])
            elif kind == "packedrow":
                st_off, st_nb = rec["parts"]["streams"]
                s_off, s_nb = rec["parts"]["scale"]
                code = rec["code"].upper()
                add_exact_tensor(name, f"FITQ_PACKEDROW_{code}", 0, payload_off + st_off, st_nb, rec["shape"])
                add_exact_tensor(name + ".scale", "F16", 0, payload_off + s_off, s_nb, [rec["shape"][0]])
                extra_kv[f"engram_unit_{lid}"] = f"{float(rec.get('unit', 1.0)):.17g}"
            elif kind == "exact":
                d_off, d_nb = rec["parts"]["data"]
                add_exact_tensor(name, rec["dtype"], 0, payload_off + d_off, d_nb, rec["shape"])
            continue

        # 3. Head (plain8 or packed)
        if name == "head.weight" and kind in ("plain8", "packed"):
            add_fitq_matrix("head", rec, 0)
            continue

        # 4. Routed experts: fused gate_up -> w1 + w3; down -> w2
        if ".ffn.experts." in name and kind in ("packed", "plain8"):
            if name.endswith(".gate_up"):
                base = name[:-len(".gate_up")]
                N_tot = int(rec["shape"][0])
                half = N_tot // 2
                add_fitq_matrix(base + ".w1", rec, 0, 0, half)
                add_fitq_matrix(base + ".w3", rec, 0, half, half)
                continue
            if name.endswith(".down"):
                base = name[:-len(".down")]
                add_fitq_matrix(base + ".w2", rec, 0)
                continue
            if name.endswith(".weight"):
                add_fitq_matrix(name[:-len(".weight")], rec, 0)
                continue

        # 5. Attention wo_a.weight [o_groups*o_lora, K] -> wo_a.slice.0..(o_groups-1)
        if name.endswith(".attn.wo_a.weight"):
            prefix = name[:-len(".weight")]
            if kind in ("packed", "plain8"):
                for gi in range(o_groups):
                    add_fitq_matrix(f"{prefix}.slice.{gi}", rec, 0, gi * o_lora, o_lora)
                continue
            elif kind == "exact":
                d_off, d_nb = rec["parts"]["data"]
                dt = rec["dtype"]
                N_tot, K_in = int(rec["shape"][0]), int(rec["shape"][1])
                elem_b = 4 if dt == "F32" else 2
                slice_nb = o_lora * K_in * elem_b
                for gi in range(o_groups):
                    add_exact_tensor(f"{prefix}.slice.{gi}.weight", dt, 0,
                                     payload_off + d_off + gi * slice_nb, slice_nb, [o_lora, K_in])
                continue

        # 6. General packed/plain8 dense matrices (wq_b, wo_b, indexer.wk, etc.)
        if kind in ("packed", "plain8"):
            out_n = name[:-len(".weight")] if name.endswith(".weight") else name
            add_fitq_matrix(out_n, rec, 0)
            continue

        # 7. Exact tensors (norms, biases, hc_*, router, shared_experts, wq_a, wkv, engram.wkv, mtp.*, vision.*)
        if kind == "exact":
            d_off, d_nb = rec["parts"]["data"]
            add_exact_tensor(name, rec["dtype"], 0, payload_off + d_off, d_nb, rec["shape"])
            continue

        # 8. Vision int8row weights (kept for future vision support)
        if kind == "int8row":
            u_off, u_nb = rec["parts"]["u8"]
            s_off, s_nb = rec["parts"]["scale"]
            add_exact_tensor(name, "FITQ_INT8ROW", 0, payload_off + u_off, u_nb, rec["shape"])
            add_exact_tensor(name + ".scale", "F16", 0, payload_off + s_off, s_nb, [rec["shape"][0]])

    # Optional external Engram source (--engram <dir or .fitq>) when model.fitq used --table omit
    need_eg = set(int(x) for x in tc.get("engram_layer_ids", []))
    missing_eg = need_eg - engram_found
    if missing_eg and engram_path is not None:
        if engram_path.is_file() and engram_path.suffix == ".fitq":
            eg_hdr, eg_poff = read_fitq_header(engram_path)
            fi = len(files)
            files.append(os.path.relpath(engram_path.resolve(), model_dir.resolve()))
            for ename, erec in sorted(eg_hdr["tensors"].items()):
                if ".engram.embed.weight" not in ename:
                    continue
                lid = int(ename.split(".")[1])
                engram_found.add(lid)
                if erec["kind"] == "packedrow":
                    st_off, st_nb = erec["parts"]["streams"]
                    s_off, s_nb = erec["parts"]["scale"]
                    code = erec["code"].upper()
                    add_exact_tensor(ename, f"FITQ_PACKEDROW_{code}", fi, eg_poff + st_off, st_nb, erec["shape"])
                    add_exact_tensor(ename + ".scale", "F16", fi, eg_poff + s_off, s_nb, [erec["shape"][0]])
                    extra_kv[f"engram_unit_{lid}"] = f"{float(erec.get('unit', 1.0)):.17g}"
                elif erec["kind"] == "int8row":
                    u_off, u_nb = erec["parts"]["u8"]
                    s_off, s_nb = erec["parts"]["scale"]
                    add_exact_tensor(ename, "FITQ_INT8ROW", fi, eg_poff + u_off, u_nb, erec["shape"])
                    add_exact_tensor(ename + ".scale", "F16", fi, eg_poff + s_off, s_nb, [erec["shape"][0]])
        elif engram_path.is_dir():
            ext_st = ST.SafeTensors(engram_path)
            rel_base = os.path.relpath(engram_path.resolve(), model_dir.resolve())
            file_map: dict[int, int] = {}
            for lid in sorted(missing_eg):
                for suf in (f"layers.{lid}.engram.embed.weight", f"layers.{lid}.engram.embed.weight_scale_inv"):
                    if suf in ext_st.t:
                        ef, dt, sh, off, nb = ext_st.t[suf]
                        if ef not in file_map:
                            file_map[ef] = len(files)
                            files.append(os.path.join(rel_base, ext_st.files[ef]))
                        add_exact_tensor(suf, dt, file_map[ef], off, nb, list(sh))
                        engram_found.add(lid)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Write ds4.txt
    kv_lines: list[str] = ["format fitq"]
    def put(k: str, v):
        if isinstance(v, bool):
            kv_lines.append(f"{k} {1 if v else 0}")
        elif isinstance(v, list):
            kv_lines.append(f"{k} " + ",".join(str(x) for x in v))
        elif v is not None:
            kv_lines.append(f"{k} {v}")

    for k in ("vocab_size", "hidden_size", "moe_intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "head_dim", "qk_rope_head_dim",
              "q_lora_rank", "o_lora_rank", "o_groups", "swiglu_limit", "rms_norm_eps",
              "attention_bias", "attention_dropout", "initializer_range", "use_cache",
              "tie_word_embeddings", "max_position_embeddings", "rope_theta",
              "n_routed_experts", "n_shared_experts", "num_experts_per_tok", "norm_topk_prob",
              "routed_scaling_factor", "sliding_window", "compress_ratios", "compress_rope_theta",
              "kv_source_layer_ids", "index_source_layer_ids", "index_n_heads", "index_head_dim",
              "index_topk", "candidate_source_layer_id", "candidate_topk_blocks", "candidate_block_size",
              "hc_mult", "hc_sinkhorn_iters", "hc_eps", "engram_layer_ids", "engram_num_embeddings",
              "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_head_dim",
              "engram_pad_token_id", "engram_compressed_vocab_size", "num_nextn_predict_layers",
              "dspark_block_size", "dspark_noise_token_id", "dspark_target_layer_ids",
              "dspark_markov_rank", "dspark_n_routed_experts", "dspark_num_experts_per_tok"):
        if k in tc:
            put(k, tc[k])
    rs = tc.get("rope_scaling") or {}
    for rk in ("factor", "beta_fast", "beta_slow", "original_max_position_embeddings"):
        if rk in rs:
            put(f"rope_scaling.{rk}", rs[rk])
    for vk, vv in (cfg.get("vision_config") or {}).items():
        if isinstance(vv, (int, float, bool)):
            put(f"vision.{vk}", vv)
    if isinstance(cfg.get("image_token_id"), int):
        put("image_token_id", cfg["image_token_id"])
    for k, v in extra_kv.items():
        kv_lines.append(f"{k} {v}")
    kv_lines.append(f"model_dir {model_dir.resolve()}")
    (out_dir / "ds4.txt").write_text("\n".join(kv_lines) + "\n", encoding="utf-8")

    # Write tensors.txt
    t_out = [f"file {i} {fn}" for i, fn in enumerate(files)] + tensor_lines
    (out_dir / "tensors.txt").write_text("\n".join(t_out) + "\n", encoding="utf-8")

    # Write fitq.txt
    (out_dir / "fitq.txt").write_text("\n".join(fitq_lines) + "\n", encoding="utf-8")

    if not skip_tokenizer and (model_dir / "tokenizer.json").exists():
        P.write_tokenizer(out_dir / "tokenizer", model_dir)
        P.write_engram(out_dir / "engram.bin", model_dir, tc)

    print(f"pack_fitq: wrote {out_dir} ({len(tensor_lines)} exact/table tensors, "
          f"{len(fitq_lines)} FITQ matrices, {len(files)} file(s), engram layers={sorted(engram_found)})")


def main():
    ap = argparse.ArgumentParser(description="Build a maya-ds4 pack from a FITQ 1.0 DeepSeek-V4.1-Flash checkpoint")
    ap.add_argument("--model", required=True, help="Directory containing model.fitq + config.json + tokenizer.json")
    ap.add_argument("--out", default=None, help="Output pack directory (default: <model>/maya-ds4)")
    ap.add_argument("--engram", default=None, help="Optional external Engram dir (shards 47-48) or engram_4bpw.fitq")
    ap.add_argument("--skip-tokenizer", action="store_true", help="Skip tokenizer/engram.bin generation (tests)")
    args = ap.parse_args()
    m = pathlib.Path(args.model)
    out = pathlib.Path(args.out) if args.out else (m / "maya-ds4")
    eg = pathlib.Path(args.engram) if args.engram else None
    pack_fitq(m, out, eg, skip_tokenizer=args.skip_tokenizer)


if __name__ == "__main__":
    main()
