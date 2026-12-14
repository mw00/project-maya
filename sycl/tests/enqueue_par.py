#!/usr/bin/env python3
"""GLM on a split of two cards: the known-answer patterns with `MAYA_GLM_SPEC_ENQUEUE_PAR` off and on, one engine.

The setting hands the lead card's next speculative pass to its card from a thread of its own while the main thread
hands the tail's pass (`decode_spec`, `src/core/glm_fast_path.cu`); nothing is computed elsewhere, so every answer
must be the same word for word. A server is started from the configuration given, once with the setting out of its
environment and once with it `1` - the two configurations differ in that variable and in their engine logs - and each
is asked the patterns of `known_patterns.py` (its reference is the run with the setting off, its port the run with it
on). The run passes when no answer text differs and no pattern that passes with the setting off fails with it on.

    python3 sycl/tests/enqueue_par.py --config <a server configuration of a split of two cards>.json \
        --pack ~/models/Maya-M/pack --out <dir> [--port 8097]

The verdict is <dir>/enqueue-par.json; the two configurations and the engines' answers are beside it. Exit code 0 when
the texts are the same, 1 when one differs or a pattern is lost, 2 when a server did not come up, a request failed or
an engine left no answers.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import subprocess
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from sycl.tests import known_patterns as kp  # noqa: E402

SETTING = "MAYA_GLM_SPEC_ENQUEUE_PAR"


def with_setting(config: dict[str, Any], value: str | None, log: pathlib.Path) -> dict[str, Any]:
    """A copy of a server configuration with the setting at `value` (none: taken out of its environment) and its
    engine's log at `log`; the configuration given is left as it is."""
    cfg = copy.deepcopy(config)
    env = cfg.setdefault("env", {})
    if value is None:
        env.pop(SETTING, None)
    else:
        env[SETTING] = value
    cfg["log"] = str(log)
    return cfg


def differences(off: dict[str, dict[str, Any]], on: dict[str, dict[str, Any]]) -> list[str]:
    """The ids of the patterns whose answer text the two runs do not share, an answer one of them lacks counted."""
    return sorted(pid for pid in off.keys() | on.keys() if off.get(pid, {}).get("text") != on.get(pid, {}).get("text"))


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--config", type=pathlib.Path, required=True,
                    help="the server configuration of a split of two cards: its engine runs twice")
    ap.add_argument("--pack", type=pathlib.Path, required=True, help="the model's pack directory (its tokenizer)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--patterns", type=pathlib.Path, default=kp.PATTERNS)
    a = ap.parse_args()
    base = json.loads(a.config.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    configs = {"reference": with_setting(base, None, a.out / "enqueue-par-off.engine.log"),
               "sycl": with_setting(base, "1", a.out / "enqueue-par-on.engine.log")}
    # the patterns' runner does not start an engine whose answers are already there: an earlier run's are removed
    for stale in ("reference.json", "sycl.json"):
        (a.out / stale).unlink(missing_ok=True)
    argv = [sys.executable, kp.__file__, "--pack", str(a.pack), "--out", str(a.out), "--port", str(a.port),
            "--patterns", str(a.patterns)]
    for name, cfg in configs.items():
        path = a.out / f"enqueue-par-{name}.json"
        path.write_text(json.dumps(cfg, indent=1) + "\n")
        argv += ["--engine", f"{name}={path}"]
    ran = subprocess.run(argv).returncode
    try:
        answers = {name: json.loads((a.out / f"{name}.json").read_text())["answers"] for name in configs}
    except (OSError, KeyError, ValueError) as e:
        print(f"enqueue par: an engine left no answers to compare ({e}); the patterns' runner exited {ran}", flush=True)
        return 2
    off, on = answers["reference"], answers["sycl"]
    differ = differences(off, on)
    rule = kp.verdict(answers)
    report = {"pass": not differ and rule["pass"], "identical_texts": len(off) - len(differ), "patterns": len(off),
              "differ": differ, "lost": rule["lost"], "off_passed": sum(r["pass"] for r in off.values()),
              "on_passed": sum(r["pass"] for r in on.values())}
    (a.out / "enqueue-par.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"enqueue par: {'pass' if report['pass'] else 'FAIL'} - the answer texts identical in "
          f"{report['identical_texts']} of {report['patterns']} patterns, {len(off) - len(on)} unanswered with the "
          f"setting on; passed with it off {report['off_passed']}, with it on {report['on_passed']}; lost {rule['lost']}",
          flush=True)
    for pid in differ:
        print(f"--- {pid}: off {off.get(pid, {}).get('text', '')[:160]!r}\n    on  {on.get(pid, {}).get('text', '')[:160]!r}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
