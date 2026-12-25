"""The Engine settings page is one universal page for every model and every engine: the same sections and the same
rows in the same order (models.js SHEET_SCHEMA, server-side models.py UNIVERSAL_ROWS), with the rows an engine does
not have yet kept in place, greyed out ("Not available for this engine yet") with the engine's reason (not_yet_of).

These tests lock that contract on both sides: the server's not_yet_of for every family, and the page models.js builds
for every family from the same capability map."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import models as M  # noqa: E402

# (a minimal config per family, as maya_quants.family_of reads it, and its settings/choices/not_yet from the server)
FAMS = {
    "minimax": {"exe": "maya-mm3", "args": ["--pack", "/m"], "gpu": [0]},
    "deepseek": {"exe": "maya-ds4", "args": ["--pack", "/m"], "gpu": [0]},
    "qwen": {"exe": "maya", "args": ["--ple-gguf", "/p"], "gpu": [0]},
    "hy4": {"exe": "maya-hy4", "args": ["--pack", "/m"], "gpu": [0]},
    "ik2": {"exe": "maya-ik2", "args": ["--model", "/m"], "gpu": [0]},
    "ling": {"exe": "maya-ling", "args": ["--gguf", "/m"], "gpu": [0]},
    "qwen4moe": {"exe": "maya-qwen4moe", "args": ["--model", "/m"], "gpu": [0]},
    "nemochonk": {"exe": "maya-nemochonk", "args": ["--model", "/m"], "gpu": [0]},
    "glm": {"exe": "maya", "args": ["--glm-pack", "/p"], "gpu": [0]},
}
SECTIONS = ["Model", "GPUs and memory", "Prompts and cache", "Speed"]
ROWS = {
    "Model": ["Context size", "Drafting", "Images", "Answers at once", "Refusal ablation"],
    "GPUs and memory": ["GPUs", "Tensor parallel", "VRAM kept free", "Expert cache", "Experts VRAM does not hold",
                        "Experts in RAM", "Expert cache per GPU"],
    "Prompts and cache": ["KV cache", "KV streaming", "Prompt chunk", "Prompt lookup", "Fast prompt reading"],
    "Speed": ["CPU threads", "Draft confidence"],
}
PAGE_JS = r"""
import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.sessionStorage = globalThis.localStorage;
globalThis.document = {documentElement: el, body: el, head: el, addEventListener: noop, querySelector: () => null,
                       createElement: () => el};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
const web = process.argv[2];
fs.appendFileSync(path.join(web, "models.js"), "\nexport {fieldsOf};\n");
const md = await import(pathToFileURL(path.join(web, "models.js")).href);
md.MS.data = {gpus: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}]};
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
for (const [fam, c] of Object.entries(cases)) {
  const m = {file: "maya-" + fam + ".json", family: fam, model: "x", quant: "Q", running: false,
             backend: c.backend || "cuda", context_range: {min: 4096, max: 262144, tested: 32768},
             settings: c.settings, choices: c.choices, not_yet: c.not_yet, command: c.command};
  out[fam] = md.fieldsOf(m, m.settings).map((t) => ({
    label: t.label,
    rows: t.rows.map((r) => ({label: r.props.label, k: r.props.k || null, off: !!r.props.off,
                              hint: typeof r.props.hint === "string" ? r.props.hint : ""})),
  }));
}
console.log(JSON.stringify(out));
"""


def case(fam: str) -> dict:
    cfg = dict(FAMS[fam], model_name="x")
    return {"settings": M.shown_settings(cfg), "choices": M.choices(cfg), "not_yet": M.not_yet_of(cfg),
            "command": M.command(cfg), "backend": "cuda"}


class ServerCapabilities(unittest.TestCase):
    def test_not_yet_names_what_each_engine_lacks(self):
        ny = {f: M.not_yet_of(dict(c, model_name="x")) for f, c in FAMS.items()}
        self.assertEqual(sorted(ny["deepseek"]),
                         ["cache_gb", "expert_cache", "kv", "kv_streaming", "ram_gb"])
        self.assertEqual(sorted(ny["glm"]),
                         ["cache_gb", "cpu_threads", "dspark_conf", "fast_prefill", "kv", "mmap", "prompt_lookup",
                          "ram_gb", "tp"])
        self.assertEqual(sorted(ny["qwen"]), ["cache_gb", "cpu_threads", "dspark_conf", "fast_prefill", "kv_streaming",
                                              "mmap", "parallel", "prompt_lookup", "tp"])
        self.assertEqual(sorted(ny["nemochonk"]), ["cache_gb", "dspark_conf", "fast_prefill", "kv_streaming", "mmap",
                                                   "prompt_lookup", "ram_gb", "tp"])
        # (a family's own wording is the reason where it has one)
        self.assertIn("turns it on by itself", ny["hy4"]["kv_streaming"])       # (HY4_NOT_YET)
        self.assertIn("one request at a time", ny["ling"]["parallel"])          # (LING_NOT_YET)
        self.assertIn("text only", ny["ling"]["images"])                       # (FAMILY_GREY)
        # (every reason is plain words, no label prefix, and the table covers every universal row)
        for fam, d in ny.items():
            for rid, why in d.items():
                self.assertIn(rid, M.UNIVERSAL_ROWS, (fam, rid))
                self.assertTrue(why and ":" not in why[:24], (fam, rid, why))
        grey = {"ling": {"images"}}                                  # (a key it takes but does not offer: FAMILY_GREY)
        for fam, c in FAMS.items():
            keys = set(M.family_keys(dict(c)))
            for rid, names in M.UNIVERSAL_ROWS.items():
                if rid in grey.get(fam, ()):
                    continue
                self.assertEqual(bool(keys & set(names)), rid not in ny[fam], (fam, rid))
        # (a row's config keys can differ by engine; the table names both spellings)
        self.assertEqual(M.UNIVERSAL_ROWS["kv"], ("kv", "kv_cache"))
        self.assertEqual(M.UNIVERSAL_ROWS["prefill"], ("prefill", "prefill_chunk"))
        self.assertIn("kv_cache", M.MM3_KEYS)
        self.assertNotIn("images", ny["qwen4moe"])                              # (its switch follows the pack's mmproj)


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class UniversalPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {f: case(f) for f in FAMS}
        with tempfile.TemporaryDirectory() as d:
            web = Path(d) / "web"
            shutil.copytree(ROOT / "serve" / "web", web)
            (Path(d) / "t.mjs").write_text(PAGE_JS, encoding="utf-8")
            cp = Path(d) / "cases.json"
            cp.write_text(json.dumps(cls.cases), encoding="utf-8")
            r = subprocess.run(["node", str(Path(d) / "t.mjs"), str(web), str(cp)], capture_output=True,
                               encoding="utf-8", timeout=120)
        if r.returncode != 0:
            raise AssertionError(r.stderr[-2000:])
        cls.got = json.loads(r.stdout.strip().splitlines()[-1])

    def test_one_page_for_every_family(self):
        for fam, tabs in self.got.items():
            self.assertEqual([t["label"] for t in tabs], SECTIONS, fam)
            for t in tabs:
                self.assertEqual([r["label"] for r in t["rows"] if r["label"] != "Fit"], ROWS[t["label"]], fam)
                for r in t["rows"]:
                    if r["label"] == "Fit":
                        continue
                    self.assertTrue(r["k"], (fam, r["label"]))     # (every setting row is a schema row)
        # (the Qwen4 fit readout is the one non-setting row, right under Context size)
        q4 = self.got["qwen4moe"][0]["rows"]
        self.assertEqual([r["label"] for r in q4[:3]], ["Context size", "Fit", "Drafting"])
        self.assertIsNone(q4[1]["k"])

    def test_greyed_rows_say_not_available_and_why(self):
        for fam, tabs in self.got.items():
            ny = self.cases[fam]["not_yet"]
            rows = [r for t in tabs for r in t["rows"]]
            for r in rows:
                if r["k"] in ny:
                    self.assertTrue(r["off"], (fam, r["k"]))       # (kept on the page, greyed out)
                    want = "Not available for this engine yet: " + ny[r["k"]]
                    self.assertTrue(r["hint"].startswith(want), (fam, r["k"], r["hint"], want))
                elif r["hint"].startswith("Not available for this engine yet"):
                    self.fail(f"{fam}: {r['label']} greyed out although the engine takes it: {r['hint']}")
            # (every setting the engine lacks has its greyed row on the page)
            for rid in ny:
                hit = [r for r in rows if r["k"] == rid]
                self.assertEqual(len(hit), 1, (fam, rid))

    def test_supported_rows_are_usable(self):
        for fam, tabs in self.got.items():
            ny = self.cases[fam]["not_yet"]
            for t in tabs:
                for r in t["rows"]:
                    if r["k"] and r["k"] not in ny and r["k"] not in ("dspark_conf", "cache_gb", "ablate"):
                        self.assertFalse(r["off"], (fam, r["k"]))   # (the two conditional rows may be off by value)


if __name__ == "__main__":
    unittest.main()

GPU_JS = r"""
import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.sessionStorage = globalThis.localStorage;
globalThis.document = {documentElement: el, body: el, head: el, addEventListener: noop, querySelector: () => null,
                       createElement: () => el};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
const web = process.argv[2];
fs.appendFileSync(path.join(web, "models.js"), "\nexport {fieldsOf};\n");
const md = await import(pathToFileURL(path.join(web, "models.js")).href);
const m = (backend) => ({file: "maya-x.json", family: "nemochonk", backend, running: false, model: "x", quant: "Q",
  settings: {context: 32768, draft: "auto", images: false, gpus: [0], kv: "auto", parallel: 1, reserve_gb: null,
             prefill_chunk: null, cpu_threads: null, expert_cache: null, env: {}, ablate: false},
  choices: {draft: ["auto", "mtp", "none"], images: false, kv: ["auto", "f16", "q8"]},
  command: {exe: "maya-nemochonk", args: ["--serve", "--backend", backend]}, not_yet: {}});
md.MS.data = {gpus: [{index: 0, name: "Intel Arc Pro B70", vram_gb: 32}],
              gpus_by_backend: {cuda: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}],
                                intel: [{index: 0, name: "Intel Arc Pro B70", vram_gb: 32},
                                        {index: 1, name: "NVIDIA GeForce RTX 3090 (experts helper)", vram_gb: 24}],
                                hip: [{index: 0, name: "AMD Radeon RX 7900 XTX", vram_gb: 24}]},
              gpus_all: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24, backend: "cuda"},
                         {index: 0, name: "Intel Arc Pro B70", vram_gb: 32, backend: "intel"},
                         {index: 0, name: "AMD Radeon RX 7900 XTX", vram_gb: 24, backend: "hip"}]};
const out = {cuda: md.gpusFor(m("cuda")).map((g) => g.name), intel: md.gpusFor(m("intel")).map((g) => g.name),
             hip: md.gpusFor(m("hip")).map((g) => g.name),
             otherCuda: md.otherGpus(m("cuda")).map((g) => g.backend + ":" + g.name),
             otherIntel: md.otherGpus(m("intel")).map((g) => g.backend + ":" + g.name)};
// the GPUs row of a CUDA model shows the other engines' cards greyed out and unclickable (class mdl-gpu is-off)
const walk = (v, off) => {
  if (!v || typeof v !== "object") return;
  if (Array.isArray(v)) { v.forEach((x) => walk(x, off)); return; }
  if (v.props && /mdl-gpu is-off/.test(String(v.props.class || ""))) off.push(v);
  if (v.props) { walk(v.props.children, off); walk(v.props.below, off); }
};
const off = [];
walk(md.fieldsOf(m("cuda"), m("cuda").settings).flatMap((t) => t.rows), off);
out.offChips = off.length;
out.offText = JSON.stringify(off.map((v) => v.props.title || ""));
// the per-GPU VRAM guide (mdl-gpuuse__in): placeholder auto when --reserve-gb is unset; size less reserve otherwise
const useIn = [];
const walkUse = (v) => {
  if (!v || typeof v !== "object") return;
  if (Array.isArray(v)) { v.forEach(walkUse); return; }
  if (v.props && /mdl-gpuuse__in/.test(String(v.props.class || ""))) useIn.push({ph: v.props.placeholder, val: v.props.value});
  if (v.props) { walkUse(v.props.children); walkUse(v.props.below); }
};
const rowsOf = (mm, ss) => md.fieldsOf(mm, ss).flatMap((t) => t.rows);
walkUse(rowsOf(m("cuda"), m("cuda").settings));
out.useAuto = useIn.slice();
useIn.length = 0;
walkUse(rowsOf(m("cuda"), {...m("cuda").settings, reserve_gb: "14"}));
out.useSet = useIn.slice();
// (an older server has no gpus_by_backend: the running backend's list, as before)
md.MS.data = {gpus: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}]};
out.old = md.gpusFor(m("cuda")).map((g) => g.name);
out.oldOther = md.otherGpus(m("cuda")).length;
// two configs of one pack are engine plans of one model even when one's quant label fell back to its file name
// (hand-made Qwen4 Intel config beside its CUDA one): the GPUs row offers both engine plans
const q4set = {context: 32768, gpus: [0], env: {}, images: false, parallel: 1, kv: "q8", draft: "auto",
               reserve_gb: null, prefill_chunk: null, cpu_threads: null, ablate: false};
const q4c = {family: "qwen4moe", model: "qwen4-35b-a3b", quant: "qwen4", file: "maya-qwen4.json", ok: true,
             pack: "P", settings: q4set, command: {args: ["--backend", "cuda"]}};
const q4i = {...q4c, quant: "qwen4-intel", file: "maya-qwen4-intel.json", pack: "P",
             command: {args: ["--backend", "sycl"]}};
md.MS.data = {gpus: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}], models: [q4c, q4i]};
const qm = {...q4c, backend: "cuda", choices: {draft: ["auto", "none"], images: false, kv: ["q8", "f16"]},
            context_range: {min: 4096, max: 262144, tested: 32768}};
const planChips = [];
const walkP = (v) => {
  if (!v || typeof v !== "object") return;
  if (Array.isArray(v)) { v.forEach(walkP); return; }
  if (v.props && v.props.class === "mdl-gpu" && v.props.role === "checkbox") planChips.push(v.props.title || "chip");
  if (v.props) { walkP(v.props.children); walkP(v.props.below); }
};
walkP(md.fieldsOf(qm, qm.settings).flatMap((t) => t.rows));
out.q4plans = planChips.length;
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class PerBackendGpus(unittest.TestCase):
    """A config's GPUs row lists the cards of ITS backend (a CUDA config the NVIDIA ones, an Intel one the Arc
    ones), from the server's gpus_by_backend - not the running model's backend list."""

    def test_gpus_for_the_models_own_backend(self):
        with tempfile.TemporaryDirectory() as d:
            web = Path(d) / "web"
            shutil.copytree(ROOT / "serve" / "web", web)
            (Path(d) / "t.mjs").write_text(GPU_JS, encoding="utf-8")
            r = subprocess.run(["node", str(Path(d) / "t.mjs"), str(web)], capture_output=True, encoding="utf-8",
                               timeout=120)
        if r.returncode != 0:
            raise AssertionError(r.stderr[-2000:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(got["cuda"], ["NVIDIA GeForce RTX 3090"])
        self.assertEqual(got["intel"], ["Intel Arc Pro B70", "NVIDIA GeForce RTX 3090 (experts helper)"])
        self.assertEqual(got["hip"], ["AMD Radeon RX 7900 XTX"])
        self.assertEqual(got["otherCuda"], ["intel:Intel Arc Pro B70", "hip:AMD Radeon RX 7900 XTX"])
        # (the 3090 the Intel list names as the experts helper is not offered again as a greyed CUDA card)
        self.assertEqual(got["otherIntel"], ["hip:AMD Radeon RX 7900 XTX"])
        self.assertEqual(got["offChips"], 2)                        # (the other engines' cards: shown, not pickable)
        self.assertIn("not supported by this engine yet", got["offText"])
        # (the per-GPU VRAM guide: Auto by default; with --reserve-gb 14 on a 24 GB card it shows 10 GB used)
        self.assertEqual(got["useAuto"], [{"ph": "auto", "val": ""}])
        self.assertEqual(got["useSet"], [{"ph": "auto", "val": "10"}])
        self.assertEqual(got["old"], ["NVIDIA GeForce RTX 3090"])
        self.assertEqual(got["oldOther"], 0)
        self.assertEqual(got["q4plans"], 2)                          # (both engine plans of one pack on one card row)
