#!/usr/bin/env python3
"""GLM-5.3-Flash on the real pack: this port's engine against maya's HIP build, teacher-forced.

Four real requests of at least 512 tokens and four short ones are rendered through the pack's chat template and
tokenized with maya's tokenizer (tools/strata_tokenizer.py), as the server does it. Each engine then runs with the
arguments maya.py hands it, one engine at a time (each pins most of the machine's memory):
  - a long prompt from its start: maya's own switch MAYA_GLM_KL_DUMP=<file>,<n> feeds all but the last n tokens
    through the prompt path and those n one at a time through the decode path, and writes the logits after each of
    them (n x n_vocab float32; row i predicts token len - n + i + 1). n is --whole-positions (600): the whole prompt
    but its first tokens, the same path on both builds, and the 599 rows whose next token is in the file are the
    positions the verdict is about;
  - the same prompt's tail: n is --decode-positions (128), so the prompt path reads all before them. These rows say
    how close the port's prompt read leaves the state to the reference's (the reference reads a prompt with its chunked
    prefill kernels, the port token by token); they are reported and do not decide. --prefill is the engines' own
    setting for the prompt path as both get it (maya.py's auto, a number of tokens, or 0, which reads every prompt
    token by token), and --decode-positions 0 makes no tail run. For a reference whose prompt path cannot run (ROCm
    10.1's rocBLAS ships no kernel for gfx906, which maya's HIP prompt path needs): --prefill 0 --decode-positions 0
    --whole-positions <at least the longest prompt>, and the verdict is over every position of each prompt, read one
    at a time on both builds;
  - a short prompt, greedily for 64 new tokens: --stream-token prints "T <id>" a token.
(The generator's --dump-logits is no option here: maya's GLM pack path does not write it.)
Per position the two builds' logits give: whether the argmax is the same token, the mean over the vocabulary of
|log softmax(port) - log softmax(reference)|, the same at the reference's argmax, KL(reference || port), and each
build's loss on the true next token where the prompt has one, and the port's loss minus the reference's with its
paired standard error.

Those measures are reported, not demanded. The engine requantises activations to 8-bit blocks between its matmuls
and routes the top 10 of each layer's experts, so one rounding step grows in discrete jumps from layer to layer: on
the real pack two builds agree to 1e-7 in the layers where their input is the same, and by the logits each differs
from itself as much as from the other (maya's own note on MAYA_GLM_SAME_ANSWERS: an expert moved between the card
and the processor lane gives "other bits for the same expert"). --floor measures what a build can hold instead, and
the exit code follows it:
  - each build reads every long prompt once more, with the processor lane at maya's default (its calibration decides
    the share) and MAYA_GLM_CPU_LANE_CHECK=1, maya's own check of one real expert of the pack through the device's
    kernels, the processor lane and a double-precision reference. A prompt passes when, for KL(reference || port), the
    mean difference and the share of positions with another argmax, the distance between the two builds stays within
    each build's distance from itself (the lane on against off) plus two paired standard errors of that excess, and
    the port's mean loss is within two paired standard errors of the reference's;
  - the port's device must be within one part in ten of the reference build's against the double reference;
  - both builds read the first two tokens of the first prompt with maya's seam dump (GLM_CB_DIR: every named
    intermediate of the last position), and the seams of layers 0 and 1 must agree to a relative L2 of 1e-6: the
    input is the same there, and this is the one measure that sees rounding.

Both engines run with the processor lane fixed, MAYA_GLM_CPU_LANE=0 unless --cpu-lane says otherwise. With maya's own
calibration the lane's share of the routed experts depends on timing, and the same card does not repeat its tokens
from one run to the next, so two runs would differ before any kernel is compared. With --reference naming the port's
own binary the reference run is the port again, on the same card: the verdict then says whether the port repeats
itself. An engine that prints its stall line ("token N waiting > 10 s") is ended at once. With --restarts N and
--probe <build>/sycl_probe the run is then made again, at most N times and only once the card has its memory back
(within 128 MiB of its free memory at the first start); each stalled run's log is kept as <log>.stalled-<n>, and
compare.json counts the restarts. Without them the run counts as failed, as one that stalls N + 1 times.

The reference, when it is not the port, runs with a small library loaded before it (hip_heap_align.c, built into
<dir>): ROCm 10.1's runtime stores into the structure of a stream with 32-byte aligned instructions although it holds
that structure in a block that the C library's allocator may place on a 16-byte boundary, and maya's HIP build then
dies at its first call into the runtime (SIGSEGV, si_code SI_KERNEL); which blocks get which boundary follows from
the sizes of everything allocated before. The library hands every block out on a 32-byte boundary. --no-heap-align
runs the reference without it.

    python3 sycl/tests/glm_agreement.py --pack ~/models/glm-maya-xs/pack --port <build>/maya --reference <build>/maya \
        --out <dir> [--device 0] [--cpu-lane 0|N|auto] [--run-seconds 900] [--whole-positions 600] [--decode-positions 128] \
        [--new 64] [--max-context 4096] [--prefill auto|N|0] [--reference-prefill auto|N|0] [--again] [--floor] [--no-heap-align] [--restarts N --probe <build>/sycl_probe]
The port's card is ONEAPI_DEVICE_SELECTOR=level_zero:<device>; the reference runs on HIP device 0. A run whose output
is in <dir> is not made again. The verdict is <dir>/compare.json. The exit code is 0 when the port passes, 1 when it
does not, 2 for a run that failed or a prompt too short. Without --floor the test is the argmax the same at 99.5 %
of the positions, the mean difference at most 0.01 nats and three of the four continuations the same tokens: it says
whether the port repeats itself when --reference names the port's own binary, and no other build can pass it on this
model. With --floor the test is the floor, the losses, the expert check and the seams.
Needs regex and jinja2 (the tokenizer's and the template's), on the system's Python.
"""
from __future__ import annotations

import argparse
import array
import functools
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
HIP_HEAP_ALIGN = pathlib.Path(__file__).with_name("hip_heap_align.c")
ENGINE_ARGS = ("--expert-cache", "auto", "--prefill", "auto", "--kv-streaming", "off", "--kv", "int8", "--greedy")


def engine_args(prefill: str) -> tuple[str, ...]:
    """The arguments both engines run with, maya.py's, with the prompt chunk `prefill` in place of maya.py's default:
    auto, a number of tokens, or 0, which reads every prompt token by token."""
    at = ENGINE_ARGS.index("--prefill")
    return ENGINE_ARGS[:at + 1] + (prefill,) + ENGINE_ARGS[at + 2:]
TOP1_MIN = 0.995
DLOGPROB_MAX = 0.01


def prefill_of(build: str, prefill: str, reference_prefill: str | None) -> str:
    """The prompt chunk the build `build` ("port" or "reference") runs with: the reference's own when one is given
    (--reference-prefill: a build's batched prompt path against its own token-by-token one, for instance)."""
    return reference_prefill if build == "reference" and reference_prefill is not None else prefill
MIN_PROMPT_TOKENS = 512
CONTINUATIONS_MIN = 3
FLOOR_SE = 2.0
LOSS_SE = 2.0
EXPERT_CHECK_RATIO = 1.1
SEAM_MAX = 1e-6
SEAM_LAYERS = (0, 1)
SEAM_NAMES = ("attn_norm", "mixer", "hc_attn_post", "ffn_norm", "ffn_out")
EXPERT_CHECK = re.compile(r"CPU lane check \(layer (\d+), types (\d+)/(\d+)\): relative L2 error vs the double "
                          r"reference: device ([\d.]+), CPU lane ([\d.]+); device vs CPU lane ([\d.]+)")
RUN_SECONDS = 900
WHOLE_POSITIONS = 600
STALL_LINE = re.compile(r"token \d+ waiting > \d+ s")
STALL_EXIT = 70
CARD_BACK_GIB = 0.125
CARD_WAIT_SECONDS = 120

PASSAGE = (
    "A mixture-of-experts layer gives a language model more parameters without spending proportionally more compute on "
    "each token. In a dense feed-forward block every input passes through the same two matrices: one widens the "
    "vector, a nonlinearity is applied, and a second matrix narrows it back. In a mixture-of-experts block those two "
    "matrices exist many times over, once per expert, and a small routing network decides which few of them a given "
    "token should use. The router is usually a single linear layer that produces a score for every expert; the highest "
    "scoring ones are selected, their scores are normalized, and the outputs of the selected experts are added together "
    "with those weights. Everything before and after the block, the attention, the normalization and the residual "
    "connections, is unchanged.\n\n"
    "The difficulty of serving such a model is memory rather than arithmetic. The weights of thousands of experts do not "
    "fit in the memory of one accelerator, but each token touches only a handful of them. A serving engine therefore "
    "keeps the experts in tiers: the hottest ones in video memory, the next ones in pinned host memory, and the rest on "
    "disk. When a token routes to an expert that is not on the card, the engine has to fetch it before the layer can "
    "finish. Two ideas hide most of that latency. The first is prediction: the router of layer i sees almost the same "
    "vector that the router of layer i + 1 will see a moment later, so the engine can run the next layer's router "
    "early and start copying the experts it will probably select while the current layer is still computing. The "
    "second is division of labour: the experts that are resident in host memory can be computed by the processor from "
    "host memory directly, in parallel with the card, and only the result has to be summed in. The card then waits for "
    "the processor only at the point where the partial sums are combined.\n\n"
    "Which expert sits in which tier is a cache problem. A simple least-recently-used policy works poorly because "
    "routing is bursty and differs sharply between layers: in many trained models the first layers of the stack spread "
    "their traffic almost uniformly over the experts, while deeper layers concentrate it on a small set. Engines "
    "count the routes per expert, halve the counts at intervals so that old traffic decays, and promote an expert to "
    "the card when its count clears a threshold and a spare slot is free. A fetched expert that is kept is said to be "
    "promoted; one that is used once and thrown away is said to be scratched. The proportion of routed experts already "
    "on the card is the hit rate, and the hit rate together with the link's bandwidth decides how fast a token can be "
    "produced.\n\n"
    "Quantization compounds the problem and also relieves it. Storing each weight in eight bits instead of sixteen "
    "doubles the number of experts that fit on a card, and the coarser formats of one to three bits per weight, which "
    "keep a small floating-point scale per block of weights and a codebook of a few dozen values, multiply that again. "
    "The arithmetic for those formats is unusual: the weight is looked up rather than decoded, the multiplication is "
    "folded into a sum over lookup tables indexed by bits of the activation, and the result is scaled back at the end "
    "of each block. Not every processor family has instructions that make this fast, which is why an engine checks "
    "what the host can do before it hands experts to it.\n\n"
    "Finally, the order of operations matters for correctness. A router that publishes its decision to the host must "
    "write the experts and their weights before it writes the sequence number the host polls, and the host must read "
    "that number before anything else. Both sides use a ring of request slots so that the card can run ahead by a few "
    "layers while the host is busy, and both count routes in sequence so that a skipped or repeated slot is noticed. "
    "When the two sides disagree about the format of a slot, the symptom is a token that never completes: the card has "
    "done its part and is waiting, and the host is looking at a slot that will never be filled."
)

PIPELINE_CODE = '''import csv
import datetime
import hashlib
import json
from collections import defaultdict


def load_events(path):
    events = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row["user_id"] or not row["timestamp"]:
                continue
            try:
                ts = datetime.datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            events.append({
                "user": row["user_id"],
                "kind": row["event_type"],
                "ts": ts,
                "value": float(row["value"]) if row["value"] else 0.0,
            })
    return events


def daily_totals(events):
    totals = defaultdict(float)
    for e in events:
        day = e["ts"].date()
        totals[day] += e["value"]
    return totals


def top_users(events, n=10, days=None):
    scores = {}
    for e in events:
        if days is not None and e["ts"].date() < days:
            continue
        if e["kind"] not in ("click", "purchase"):
            continue
        weight = 1 if e["kind"] == "click" else 5
        scores[e["user"]] = scores.get(e["user"], 0) + weight * e["value"]
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    return ranked[:n]


def sessionize(events, gap_minutes=30):
    by_user = defaultdict(list)
    for e in events:
        by_user[e["user"]].append(e)
    sessions = []
    for user, evs in by_user.items():
        evs = sorted(evs, key=lambda e: e["ts"])
        start = evs[0]
        prev = evs[0]
        for e in evs[1:]:
            if (e["ts"] - prev["ts"]).total_seconds() > gap_minutes * 60:
                sessions.append((user, start["ts"], prev["ts"], 0))
                start = e
            prev = e
        sessions.append((user, start["ts"], prev["ts"], 0))
    return sessions


def dedupe(events):
    seen = set()
    out = []
    for e in events:
        key = hashlib.md5(json.dumps(e, sort_keys=True, default=str).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def report(path, since=None):
    events = dedupe(load_events(path))
    if since is not None:
        cutoff = datetime.datetime.strptime(since, "%Y-%m-%d")
        events = [e for e in events if e["ts"] > cutoff]
    totals = daily_totals(events)
    users = top_users(events, n=10)
    sessions = sessionize(events)
    longest = max(sessions, key=lambda s: s[2] - s[1]) if sessions else None
    return {
        "events": len(events),
        "days": {d.isoformat(): round(v, 2) for d, v in sorted(totals.items())},
        "top_users": users,
        "sessions": len(sessions),
        "longest_hours": round((longest[2] - longest[1]).total_seconds() / 3600, 2) if longest else 0.0,
    }
'''

GERMAN_PASSAGE = (
    "Die Geschichte der optischen Telegrafie in Europa beginnt im späten achtzehnten Jahrhundert. Claude Chappe "
    "errichtete 1792 zwischen Paris und Lille die erste Linie mit Signalstationen, die sich in Sichtweite standen. "
    "Auf jedem Turm befand sich ein beweglicher Armsimulator, dessen drei Balken unterschiedliche Winkel einnehmen "
    "konnten. Jede Stellung entsprach einem Zeichen oder einem Wort aus einem Codebuch. Der Beobachter auf der "
    "nächsten Station las die Stellung mit einem Fernrohr, notierte das Zeichen und stellte die eigenen Balken "
    "entsprechend ein. Auf diese Weise lief eine Botschaft in wenigen Minuten Hunderte von Kilometern weit, während "
    "ein Reiter dafür Tage brauchte.\n\n"
    "Das System hatte mit klaren Nachteilen zu kämpfen. Bei Nebel, Regen oder Dunkelheit war die Sicht unterbrochen, "
    "und die Betreiber behalfen sich mit beleuchteten Signalen, die aber weniger Zeichen unterscheiden konnten. "
    "Außerdem musste jede Station besetzt sein; ein einzelner unaufmerksamer Beamter konnte eine Meldung entstellen "
    "oder versäumen. Die Codebücher wurden geheim gehalten, denn jeder, der ein Exemplar besaß, konnte die Nachrichten "
    "mitlesen. Deshalb wechselte man die Codes regelmäßig und ergänzte sie um Zeichen für Uhrzeit, Datum und "
    "Dringlichkeit.\n\n"
    "In den folgenden Jahrzehnten entstanden Netze in vielen Ländern. In Preußen verband eine Linie Berlin mit "
    "Koblenz, in Großbritannien entstanden Stationen zwischen London und den Hafenstädten, und in Schweden gab es ein "
    "Netz, das über neunzig Stationen umfasste. Die Baumeister mussten Höhen wählen, die eine freie Sicht von mehr "
    "als zehn Kilometern erlaubten, und sie vermieden Standorte in Tälern, in denen sich im Winter kalte Luft und "
    "Nebel sammelten. Der Betrieb einer Linie verschlang Geld für Personal, Wartung und Miete, und so wurde manche "
    "Strecke schon nach wenigen Jahren wieder aufgegeben, wenn der Verkehr nicht die Kosten deckte.\n\n"
    "Das Ende kam mit dem elektrischen Telegrafen. Nachdem man in den vierziger Jahren des neunzehnten Jahrhunderts "
    "gelernt hatte, Signale über Drähte zu schicken, die entlang von Eisenbahnstrecken verlegt wurden, waren die "
    "optischen Linien nicht mehr konkurrenzfähig. Ein Draht konnte Tag und Nacht und bei jedem Wetter arbeiten, die "
    "Zeichen wurden mit einem Zeichengerät auf einem Papierband aufgezeichnet, und eine Störung ließ sich durch "
    "Prüfen des Drahtes eingrenzen. Innerhalb von etwa zwanzig Jahren verschwanden fast alle Signalstationen. "
    "Einige Türme blieben als Aussichtspunkte oder als Wohnhäuser erhalten, und die Bezeichnung Telegraphenberg "
    "erinnert in manchen Städten bis heute an die frühere Nutzung."
)

LONG_PROMPTS: tuple[dict[str, Any], ...] = (
    {"name": "passage", "messages": [{"role": "user", "content": PASSAGE + "\n\nThe text above describes how a "
      "mixture-of-experts layer works and what a serving engine does about it. Explain it back to me in your own words, "
      "in the order the text presents it, and point out which of its difficulties are about arithmetic and which are "
      "about waiting."}]},
    {"name": "dialogue", "messages": [
        {"role": "user", "content": "I maintain a small weather-forecast service. Twice an hour a job downloads "
         "observation files from about forty stations, each a zip archive with one CSV per station, and writes the "
         "rows into a PostgreSQL table. Lately the job takes fifty minutes instead of six. The files grew from two "
         "megabytes to about sixty, the table has four hundred million rows, and I was told not to buy hardware. The "
         "database runs on the same virtual machine as the job, with four cores and sixteen gigabytes of memory, and "
         "there are two other jobs reading that table all day for a dashboard. During the import the dashboard becomes "
         "very slow. Nobody knows which indexes the dashboard's queries use, and I inherited the schema without "
         "documentation. What would you look at first, and how would you decide what to change?"},
        {"role": "assistant", "content": "Measure before you change anything. Record, for one run, how long each step "
         "takes: downloading, unzipping, parsing, and inserting. In a pipeline the slowest stage is usually the one "
         "that touches the database, and parsing CSV in Python is the second suspect. If the insert is the bottleneck, "
         "load the rows through a temporary table: write the parsed rows to a text file and use the database's bulk "
         "copy command, which is an order of magnitude faster than single inserts. Build any index on the temporary "
         "table after the copy, not before. If parsing is the bottleneck, let the database parse the file for you: "
         "its copy command reads CSV directly, with a small function for the timestamp format. Only if the download "
         "is slow should you look at the network, and there the answer is concurrency: fetch the forty archives at the "
         "same time instead of one after another. Keep the old job runnable until the new one has produced identical "
         "row counts for a week.\n\nAs for the indexes and the triggers: find out which indexes the dashboard's "
         "queries actually use before you drop any. The database can show you the access path it chooses for a query, "
         "and it keeps a counter per index of how often a scan started there. An index that was never used in weeks is "
         "a candidate, but the counters are reset when the service restarts, so read them twice, a few days apart. A "
         "trigger that updates a summary table on every row is expensive in a bulk import: it runs millions of small "
         "transactions. If the summary can be recomputed from the main table, drop the trigger, and rebuild the summary "
         "once at the end of the import in one statement. Take a consistent backup first, and write down the row "
         "counts and the summary totals before you begin, so that you can compare them afterwards."},
        {"role": "user", "content": "I measured it. The downloads take one minute, unzipping half a minute, parsing "
         "nine minutes, and the insert forty. The table has five indexes, two of which nothing uses any more, and the "
         "primary key is a sequence column filled by a trigger. There is also a trigger that rewrites a summary table "
         "on every inserted row. Given that, what would you do in which order, what could break, and how would you "
         "prove afterwards that the result is the same as before?"}]},
    {"name": "code", "messages": [{"role": "user", "content": "Here is a script that a colleague left behind. It is "
      "supposed to produce a report about user events, and the numbers it prints look wrong: the top users list seems "
      "to be upside down, the session count looks far too low, and the script crashes on an empty file. Find every "
      "bug you can see, explain for each what goes wrong and when, and show the corrected version of the affected "
      "functions.\n\n```python\n" + PIPELINE_CODE + "```"}]},
    {"name": "german", "messages": [{"role": "user", "content": GERMAN_PASSAGE + "\n\nFasse den Text oben in fünf "
      "Sätzen zusammen und nenne anschließend die drei Gründe, aus denen die optische Telegrafie vom elektrischen "
      "Telegrafen verdrängt wurde. Antworte auf Deutsch."}]},
)
SHORT_PROMPTS = (
    ("primes", "List ten prime numbers greater than 1000 and explain for each how you verified that it is prime."),
    ("lighthouse", "Write a story of about 200 words about a lighthouse keeper who finds a message in a bottle."),
    ("tcp_udp", "Explain the difference between TCP and UDP to a junior programmer, with one example of when to "
                "use each."),
    ("translations", "Translate 'The weather is beautiful today' into French, Spanish, German, Italian and "
                     "Portuguese, then say for each language which word carries the article."),
)


def tokenizer_and_template(pack: pathlib.Path) -> tuple[Any, Any]:
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
    strata_tokenizer: Any = importlib.import_module("strata_tokenizer")
    frontend: Any = importlib.import_module("serve.frontend")
    tdir = pack / "tokenizer"
    return strata_tokenizer.Tokenizer.from_dir(tdir), frontend.ChatTemplate(tdir / "chat_template.jinja", glm_dsa=True)


def encode_prompt(tok: Any, chat: Any, messages: list[dict[str, Any]]) -> list[int]:
    return tok.encode(chat.render(messages), parse_special=True)


def read_rows(path: pathlib.Path, rows: int) -> tuple[int, list[array.array[float]]]:
    """A MAYA_GLM_KL_DUMP file of `rows` positions: its n_vocab and a row of n_vocab float32 per position."""
    data = path.read_bytes()
    if not rows or len(data) % (4 * rows):
        raise ValueError(f"{path.name}: {len(data)} bytes are not {rows} rows of as many floats")
    vocab = len(data) // (4 * rows)
    return vocab, [array.array("f", data[r * 4 * vocab:(r + 1) * 4 * vocab]) for r in range(rows)]


def compare_row(port: array.array[float], ref: array.array[float], true: int) -> dict[str, Any]:
    """One position: the argmaxes, the mean over the vocabulary of |log softmax(port) - log softmax(ref)|, the same
    at the reference's argmax, KL(ref || port), and the two losses on the true next token (-ln p)."""
    mp, mr = max(port), max(ref)
    zp = mp + math.log(math.fsum(math.exp(x - mp) for x in port))
    zr = mr + math.log(math.fsum(math.exp(x - mr) for x in ref))
    abs_sum = kl = 0.0
    for x, y in zip(port, ref):
        d = (x - zp) - (y - zr)
        abs_sum += d if d >= 0.0 else -d
        if y - zr > -40.0:
            kl += math.exp(y - zr) * ((y - zr) - (x - zp))
    top_r = ref.index(mr)
    return {"same": port.index(mp) == top_r,
            "mean_abs": abs_sum / len(ref),
            "argmax_abs": abs((port[top_r] - zp) - (ref[top_r] - zr)),
            "kl": kl,
            "nll_port": -(port[true] - zp),
            "nll_ref": -(ref[true] - zr)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The means over `rows` of one position's measures, and the port's loss minus the reference's with its paired
    standard error (infinite for one position)."""
    n = len(rows)
    loss = [r["nll_port"] - r["nll_ref"] for r in rows]
    mean_loss = math.fsum(loss) / n
    return {"positions": n,
            "top1_agree": sum(r["same"] for r in rows) / n,
            "mean_abs_dlogprob": math.fsum(r["mean_abs"] for r in rows) / n,
            "mean_abs_dlogprob_argmax": math.fsum(r["argmax_abs"] for r in rows) / n,
            "mean_kl": math.fsum(r["kl"] for r in rows) / n,
            "mean_nll_port": math.fsum(r["nll_port"] for r in rows) / n,
            "mean_nll_ref": math.fsum(r["nll_ref"] for r in rows) / n,
            "nll_diff": mean_loss,
            "nll_diff_se": math.sqrt(math.fsum((x - mean_loss) ** 2 for x in loss) / (n - 1) / n)
            if n > 1 else math.inf}


def compared(out: pathlib.Path, name: str, ids: list[int], whole: int, tail: int) -> dict[str, Any]:
    """One long prompt: the measures over the whole run's rows (what the verdict is about), with the run's token count
    and the tail run's measures beside them. Row i of a run of `count` rows predicts token len - count + i + 1, so the
    last row of a run has no next token in the file and is not compared. No tail is made when `tail` is 0."""
    n = len(ids)
    whole = min(whole, n - 1)
    if whole <= 0:
        raise ValueError(f"{name}: --whole-positions left no position to compare")
    vocab: int | None = None

    def run_rows(kind: str, count: int) -> list[dict[str, Any]]:
        nonlocal vocab
        v, port = read_rows(out / f"port-{name}.{kind}.bin", count)
        w, reference = read_rows(out / f"reference-{name}.{kind}.bin", count)
        if v != w or vocab not in (None, v):
            raise ValueError(f"{name}: the four dumps do not all have {vocab or v} floats a row")
        vocab = v
        return [compare_row(port[i], reference[i], ids[n - count + i + 1]) for i in range(count - 1)]

    whole_rows = run_rows("whole", whole)
    return dict(summarize(whole_rows), tokens=n,
                tail=None if tail <= 0 else summarize(run_rows("decode", tail)))


def verdict(prompts: dict[str, Any], continuations: dict[str, Any]) -> dict[str, Any]:
    agree = {name: (s["top1_agree"] >= TOP1_MIN and s["mean_abs_dlogprob"] <= DLOGPROB_MAX) for name, s in prompts.items()}
    same = {name: c["port"] == c["reference"] for name, c in continuations.items()}
    return {"within_thresholds": agree, "continuations_identical": same,
            "pass": bool(prompts) and bool(continuations) and all(agree.values()) and sum(same.values()) >= CONTINUATIONS_MIN}


def floor_measures(between: list[float], port_own: list[float], reference_own: list[float]) -> dict[str, Any]:
    """One measure of one prompt, per position: `between` the two builds, and each build's distance from itself with
    the processor lane on (`port_own`, `reference_own`). The three means with their standard errors, and the excess
    `between - (port own + reference own)` with the paired standard error of that difference. `within` while the
    excess is at most FLOOR_SE of its standard error."""
    n = len(between)

    def mean_se(x: list[float]) -> tuple[float, float]:
        m = math.fsum(x) / n
        return m, math.sqrt(math.fsum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else math.inf

    (b, b_se), (p, p_se), (own_r, r_se), (e, e_se) = (
        mean_se(x) for x in (between, port_own, reference_own,
                             [c - q - s for c, q, s in zip(between, port_own, reference_own)]))
    return {"between": b, "between_se": b_se, "port_own": p, "port_own_se": p_se, "reference_own": own_r,
            "reference_own_se": r_se, "excess": e, "excess_se": e_se, "within": e <= FLOOR_SE * e_se}


def floored(out: pathlib.Path, name: str, ids: list[int], count: int) -> dict[str, Any]:
    """One long prompt's floor, over the whole run's positions: the whole run (the processor lane off) and the lane
    run (on) of each build give three distances per position, measured as compare_row measures a pair - its second
    argument is the baseline: KL(baseline || other) -, the two builds' distance taking the reference for it.
    `measures` holds floor_measures of KL, of the mean difference and of the share of positions with another argmax;
    `within` when every measure's excess is within its paired standard errors."""
    vocab: int | None = None

    def rows_of(kind: str, build: str) -> list[array.array[float]]:
        nonlocal vocab
        v, got = read_rows(out / f"{build}-{name}.{kind}.bin", count)
        if vocab not in (None, v):
            raise ValueError(f"{name}: the dumps do not all have {vocab} floats a row")
        vocab = v
        return got

    port, reference, port_lane, reference_lane = (
        rows_of(kind, build) for kind, build in (("whole", "port"), ("whole", "reference"), ("lane", "port"),
                                                 ("lane", "reference")))
    series = {"kl": ([], [], []), "mean_abs": ([], [], []), "other_argmax": ([], [], [])}
    for i in range(count - 1):
        true = ids[len(ids) - count + i + 1]
        for j, (variant, baseline) in enumerate(((port, reference), (port_lane, port), (reference_lane, reference))):
            c = compare_row(variant[i], baseline[i], true)
            series["kl"][j].append(c["kl"])
            series["mean_abs"][j].append(c["mean_abs"])
            series["other_argmax"][j].append(1.0 - c["same"])
    measures = {key: floor_measures(*columns) for key, columns in series.items()}
    return {"positions": count - 1, "measures": measures, "within": all(m["within"] for m in measures.values())}


def expert_check(log: pathlib.Path) -> dict[str, Any] | None:
    """maya's three-way expert check (MAYA_GLM_CPU_LANE_CHECK=1) as an engine's log holds it: the layer, the types of
    its gate/up and down weights, and the three relative L2 errors. None without the line."""
    found = EXPERT_CHECK.search(log.read_text(errors="replace")) if log.is_file() else None
    if found is None:
        return None
    layer, up, down, device, lane, both = found.groups()
    return {"layer": int(layer), "types": f"{up}/{down}", "device": float(device), "cpu_lane": float(lane),
            "device_vs_cpu_lane": float(both)}


def seam_differences(port: pathlib.Path, reference: pathlib.Path) -> dict[str, float]:
    """maya's seam dumps of two builds (GLM_CB_DIR, after the first forward): for each seam of SEAM_LAYERS the
    relative L2 difference |port - reference| / |reference|, by "<seam>-<layer>"; a reference of no length gives
    0.0 for an equal port and infinity otherwise. A seam one build did not write raises FileNotFoundError, unequal
    lengths ValueError."""
    out = {}
    for layer in SEAM_LAYERS:
        for seam in SEAM_NAMES:
            a = array.array("f", (port / f"{seam}-{layer}.f32").read_bytes())
            b = array.array("f", (reference / f"{seam}-{layer}.f32").read_bytes())
            if len(a) != len(b):
                raise ValueError(f"{seam}-{layer}: {len(a)} against {len(b)} floats")
            norm = math.sqrt(math.fsum(y * y for y in b))
            gap = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))
            out[f"{seam}-{layer}"] = gap / norm if norm > 0.0 else (0.0 if gap == 0.0 else math.inf)
    return out


def floor_verdict(prompts: dict[str, Any], checks: dict[str, Any], seams: dict[str, float]) -> dict[str, Any]:
    """--floor's verdict: a prompt passes when the two builds stay within the floor on every measure and the port's
    mean loss is within LOSS_SE paired standard errors of the reference's; the check passes when the port's device is
    within EXPERT_CHECK_RATIO of the reference build's against the double reference; the seams pass when each is
    within SEAM_MAX. `pass` when every prompt does, the check does and the seams do."""
    floor = {name: bool(s["floor"]["within"]) and abs(s["nll_diff"]) <= LOSS_SE * s["nll_diff_se"]
             for name, s in prompts.items()}
    port, reference = checks.get("port"), checks.get("reference")
    checked = (port is not None and reference is not None
               and port["device"] <= EXPERT_CHECK_RATIO * reference["device"])
    agreed = bool(seams) and all(v <= SEAM_MAX for v in seams.values())
    return {"floor": floor, "expert_check_within": checked, "seams_within": agreed,
            "pass": bool(floor) and all(floor.values()) and checked and agreed}


def lane_environment(env_extra: dict[str, str]) -> dict[str, str]:
    """The environment of a lane run: maya's own calibration decides the processor lane (MAYA_GLM_CPU_LANE is not set)
    and its three-way expert check is switched on."""
    env = {k: v for k, v in env_extra.items() if k != "MAYA_GLM_CPU_LANE"}
    env["MAYA_GLM_CPU_LANE_CHECK"] = "1"
    return env


def build_heap_align(out: pathlib.Path) -> pathlib.Path | None:
    """Compiles hip_heap_align.c into `out` with the first C compiler found; None when there is none or it fails (the
    compiler's complaint is then on the standard error)."""
    compiler = next((name for name in ("cc", "gcc", "clang") if shutil.which(name)), None)
    if compiler is None:
        return None
    library = out / "hip_heap_align.so"
    built = subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-o", str(library), str(HIP_HEAP_ALIGN)],
                           capture_output=True, text=True)
    if built.returncode != 0:
        sys.stderr.write(built.stderr)
        library.unlink(missing_ok=True)
    return library if library.is_file() else None


def split_args(port_gpus: list[int] | None) -> list[str]:
    """The engine's arguments for a split of the model's layers over the port's cards (--port-gpus 0,1): what
    serve/server.py writes for several GPUs. The engine takes no list of cards - the runtime sees them through
    ONEAPI_DEVICE_SELECTOR (engine_environments) - and stops at --gpus with "unknown argument"; none on one card."""
    return ["--layer-split", "auto"] if port_gpus else []


def engine_environments(port: pathlib.Path, reference: pathlib.Path, device: int, cpu_lane: str,
                        heap_align: pathlib.Path | None = None,
                        port_gpus: list[int] | None = None) -> dict[str, tuple[pathlib.Path, dict[str, str]]]:
    """Each build's binary and the environment its engine runs in. The processor lane is the same on both sides. The
    reference is maya's HIP build on its device 0, with `heap_align` loaded before it (see build_heap_align); when it
    names the port's own binary, it is the port again, on the port's card, without the library, and the comparison says
    whether the port repeats itself.  `port_gpus` names the port's cards (--port-gpus): the runtime sees those for the
    port, which splits the model's layers over them (split_args), while the reference stays on the one card `device`."""
    lane = {} if cpu_lane == "auto" else {"MAYA_GLM_CPU_LANE": cpu_lane}
    one = {"ONEAPI_DEVICE_SELECTOR": f"level_zero:{device}", "SYCL_CACHE_PERSISTENT": "0"}
    sycl = dict(one, ONEAPI_DEVICE_SELECTOR="level_zero:" + ",".join(str(g) for g in port_gpus)) if port_gpus else one
    on_port = reference.resolve() == port.resolve()
    reference_env = dict(one if on_port else {"HIP_VISIBLE_DEVICES": "0"}, **lane)
    if heap_align is not None and not on_port:
        reference_env["LD_PRELOAD"] = f"{heap_align} {os.environ.get('LD_PRELOAD', '')}".strip()
    return {"port": (port, dict(sycl, **lane)), "reference": (reference, reference_env)}


def run_engine(exe: pathlib.Path, pack: pathlib.Path, max_context: int, env_extra: dict[str, str], args: list[str],
               log: pathlib.Path, seconds: int = RUN_SECONDS, prefill: str = "auto") -> tuple[int, str, float, list[str]]:
    """One engine run: its exit code, stdout, seconds and command line. The engine is ended when it has printed its
    stall line (the exit code is then STALL_EXIT) or when `seconds` are over (STALL_EXIT + 1)."""
    env = dict(os.environ, **env_extra)
    cmd = [str(exe), "--glm-pack", str(pack), "--max-context", str(max_context), *engine_args(prefill), *args]
    t0 = time.monotonic()
    with open(log, "wb") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=f, env=env)
        ended = None
        while True:
            try:
                out, _ = p.communicate(timeout=2)
                break
            except subprocess.TimeoutExpired:
                stalled = STALL_LINE.search(log.read_text(errors="replace"))
                if stalled or time.monotonic() - t0 > seconds:
                    ended = STALL_EXIT if stalled else STALL_EXIT + 1
                    p.kill()
                    out, _ = p.communicate()
                    break
    rc = p.returncode if ended is None else ended
    return rc, out.decode("utf-8", "replace"), time.monotonic() - t0, cmd


def free_gib(probe: pathlib.Path, device: int) -> float:
    """The port's card's free memory in GiB, as the probe's `--free` prints it for that card alone (nothing is
    allocated); -1.0 when it prints no such line."""
    env = dict(os.environ, ONEAPI_DEVICE_SELECTOR=f"level_zero:{device}")
    run = subprocess.run([str(probe), "--free"], capture_output=True, text=True, timeout=300, env=env)
    found = re.search(r"^\[0\] .*free=(-?[\d.]+)GiB", run.stdout, re.MULTILINE)
    return float(found.group(1)) if found else -1.0


def card_ready(probe: pathlib.Path, device: int, free_at_start: float, seconds: int = CARD_WAIT_SECONDS) -> bool:
    """Waits until the port's card has its memory back (its free memory within CARD_BACK_GIB of the first start's),
    at most `seconds`: whether it does."""
    deadline = time.monotonic() + seconds
    while free_gib(probe, device) < free_at_start - CARD_BACK_GIB:
        if time.monotonic() > deadline:
            return False
        time.sleep(2)
    return True


def run_engine_restarting(restarts: int, ready: Callable[[], bool], exe: pathlib.Path, pack: pathlib.Path,
                          max_context: int, env_extra: dict[str, str], args: list[str], log: pathlib.Path,
                          seconds: int = RUN_SECONDS, run: Callable[..., tuple[int, str, float, list[str]]] = run_engine,
                          ) -> tuple[int, str, float, list[str], int]:
    """run_engine's run, made again when the engine stalled (its exit code STALL_EXIT): at most `restarts` times and
    only once `ready()` says the card has its memory back (else the result is STALL_EXIT + 2). A stalled run's log is
    kept as <log>.stalled-<n>. Returns what run_engine returned, its seconds summed, and the restarts made."""
    rc, out, took, cmd = run(exe, pack, max_context, env_extra, args, log, seconds)
    made = 0
    while rc == STALL_EXIT and made < restarts:
        log.replace(log.with_name(log.name + f".stalled-{made + 1}"))
        made += 1
        if not ready():
            return STALL_EXIT + 2, out, took, cmd, made
        rc, out, seconds_more, cmd = run(exe, pack, max_context, env_extra, args, log, seconds)
        took += seconds_more
    return rc, out, took, cmd, made


def failure(build: str, what: str, log: pathlib.Path, cmd: list[str]) -> str:
    """Why a run counts as failed: the engine's stall line when it printed one, else the run's command line."""
    stalled = STALL_LINE.search(log.read_text(errors="replace")) if log.is_file() else None
    if stalled:
        return f"glm agreement: {build} {what}: the engine stalled: {stalled.group(0)}"
    return f"glm agreement: {build} {what}: the run failed: {' '.join(cmd)}"


def generated_ids(stdout: str) -> list[int]:
    return [int(line[2:]) for line in stdout.splitlines() if line.startswith("T ")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", type=pathlib.Path, required=True)
    ap.add_argument("--port", type=pathlib.Path, required=True, help="this port's maya")
    ap.add_argument("--reference", type=pathlib.Path, required=True, help="maya's HIP build of the same sources")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--device", type=int, default=0, help="the port's card: ONEAPI_DEVICE_SELECTOR=level_zero:<n>")
    ap.add_argument("--port-gpus", default=None,
                    help="the port's cards (0,1): its engine splits the model's layers over them (--layer-split auto) "
                         "and the runtime sees just those cards; the reference stays "
                         "on --device, which must be one of them (a split against the port on one card)")
    ap.add_argument("--cpu-lane", default="0", help="MAYA_GLM_CPU_LANE for both engines: the processor lane's threads, "
                    "0 off, auto maya's own calibration (the lane's share then depends on timing)")
    ap.add_argument("--run-seconds", type=int, default=RUN_SECONDS, help="a longer engine run is ended and counts as failed")
    ap.add_argument("--whole-positions", type=int, default=WHOLE_POSITIONS,
                    help="a long prompt is read from its start, this many of its tokens one at a time (at least 1)")
    ap.add_argument("--decode-positions", type=int, default=128,
                    help="a long prompt is read again, its prompt path first and then this many tokens one at a time; "
                         "0 makes no such run and the report has no tail")
    ap.add_argument("--prefill", default="auto",
                    help="the engines' --prefill as both get it: auto, a chunk of tokens, or 0 (every prompt token "
                         "by token, for a reference whose prompt path cannot run)")
    ap.add_argument("--reference-prefill", default=None,
                    help="the reference's own --prefill when the two are to read the prompt differently (default: --prefill)")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--again", action="store_true", help="make every run again")
    ap.add_argument("--floor", action="store_true",
                    help="measure what a build can hold on this model instead of argmax identity: each build once "
                         "more with the processor lane on, maya's three-way expert check, and the seams of layers 0 "
                         "and 1")
    ap.add_argument("--restarts", type=int, default=0,
                    help="an engine that stalls is started again, at most this many times (with --probe)")
    ap.add_argument("--probe", type=pathlib.Path, help="the port's build's sycl_probe, for --restarts: the card's memory")
    ap.add_argument("--tokens-only", action="store_true", help="write the token files and stop")
    ap.add_argument("--no-heap-align", action="store_true",
                    help="run the reference without the library that hands every block out on a 32-byte boundary")
    a = ap.parse_args(argv)
    if a.floor and a.cpu_lane != "0":
        print("glm agreement: --floor compares each build with the processor lane on against off: it needs "
              "--cpu-lane 0", file=sys.stderr)
        return 2
    if a.restarts > 0 and a.probe is None:
        print("glm agreement: --restarts needs --probe <build>/sycl_probe", file=sys.stderr)
        return 2
    port_gpus = None
    if a.port_gpus:
        try:
            port_gpus = [int(x) for x in a.port_gpus.split(",") if x.strip()]
        except ValueError:
            print(f"glm agreement: --port-gpus takes card numbers, e.g. 0,1, not {a.port_gpus!r}", file=sys.stderr)
            return 2
        if len(port_gpus) < 2 or len(set(port_gpus)) != len(port_gpus) or a.device not in port_gpus:
            print("glm agreement: --port-gpus names two cards or more, each once, and among them the reference's card "
                  "(--device)", file=sys.stderr)
            return 2
    free_at_start = free_gib(a.probe, a.device) if a.probe is not None else -1.0
    restarts_made = 0

    side = {"prefill": a.prefill, "split": []}  # the prompt chunk of the build the loop is on; the port's split, if one

    def run(exe: pathlib.Path, pack: pathlib.Path, max_context: int, env_extra: dict[str, str], args: list[str],
            log: pathlib.Path, seconds: int = RUN_SECONDS) -> tuple[int, str, float, list[str]]:
        nonlocal restarts_made
        ready = ((lambda: card_ready(a.probe, a.device, free_at_start)) if a.probe is not None else (lambda: False))
        rc, out, took, cmd, made = run_engine_restarting(a.restarts, ready, exe, pack, max_context, env_extra,
                                                          [*side["split"], *args], log, seconds,
                                                          functools.partial(run_engine, prefill=side["prefill"]))
        restarts_made += made
        if made:
            print(f"glm agreement: {log.name}: restarted after {made} stall(s)", flush=True)
        return rc, out, took, cmd
    tok, chat = tokenizer_and_template(a.pack)
    a.out.mkdir(parents=True, exist_ok=True)
    heap_align = None if a.no_heap_align else build_heap_align(a.out)
    if heap_align is None and not a.no_heap_align:
        print("glm agreement: hip_heap_align.c could not be built: the reference runs without it", flush=True)
    builds = engine_environments(a.port, a.reference, a.device, a.cpu_lane, heap_align, port_gpus)
    prompts: dict[str, list[int]] = {}
    for p in LONG_PROMPTS:
        ids = encode_prompt(tok, chat, p["messages"])
        if len(ids) < MIN_PROMPT_TOKENS:
            print(f"glm agreement: the prompt '{p['name']}' has {len(ids)} tokens, fewer than {MIN_PROMPT_TOKENS}",
                  file=sys.stderr)
            return 2
        (a.out / f"{p['name']}.tokens").write_text(" ".join(map(str, ids)) + "\n")
        prompts[p["name"]] = ids
    (a.out / "seams.tokens").write_text(" ".join(map(str, next(iter(prompts.values()))[:2])) + "\n")
    short: dict[str, list[int]] = {}
    for name, text in SHORT_PROMPTS:
        ids = encode_prompt(tok, chat, [{"role": "user", "content": text}])
        (a.out / f"short-{name}.tokens").write_text(" ".join(map(str, ids)) + "\n")
        short[name] = ids
    print(" ".join(f"{k}={len(v)}" for k, v in prompts.items()), "|",
          " ".join(f"{k}={len(v)}" for k, v in short.items()))
    if a.tokens_only:
        return 0
    for build, (exe, env_extra) in builds.items():
        side["prefill"] = prefill_of(build, a.prefill, a.reference_prefill)
        side["split"] = split_args(port_gpus) if build == "port" else []
        if not exe.is_file():
            print(f"glm agreement: {exe} is not there", file=sys.stderr)
            return 2
        for name, ids in prompts.items():
            tokfile = a.out / f"{name}.tokens"
            decode = a.out / f"{build}-{name}.decode.bin"
            if a.decode_positions > 0 and (a.again or not decode.is_file()):
                rc, _, s, cmd = run(exe, a.pack, a.max_context, dict(env_extra, MAYA_GLM_KL_DUMP=f"{decode},{a.decode_positions}"),
                                    ["--tokens-file", str(tokfile)], a.out / f"{build}-{name}.decode.log", a.run_seconds)
                print(f"{build} {name}: decode {rc} in {s:.0f} s", flush=True)
                if rc != 0 or not decode.is_file():
                    print(failure(build, name, a.out / f"{build}-{name}.decode.log", cmd), file=sys.stderr)
                    return 2
            whole = a.out / f"{build}-{name}.whole.bin"
            whole_n = min(len(ids) - 1, a.whole_positions)
            if whole_n > 0 and (a.again or not whole.is_file()):
                rc, _, s, cmd = run(exe, a.pack, a.max_context, dict(env_extra, MAYA_GLM_KL_DUMP=f"{whole},{whole_n}"),
                                    ["--tokens-file", str(tokfile)], a.out / f"{build}-{name}.whole.log", a.run_seconds)
                print(f"{build} {name}: whole {rc} in {s:.0f} s", flush=True)
                if rc != 0 or not whole.is_file():
                    print(failure(build, name, a.out / f"{build}-{name}.whole.log", cmd), file=sys.stderr)
                    return 2
            if a.floor and whole_n > 0:
                lane = a.out / f"{build}-{name}.lane.bin"
                if a.again or not lane.is_file():
                    rc, _, s, cmd = run(exe, a.pack, a.max_context,
                                        dict(lane_environment(env_extra), MAYA_GLM_KL_DUMP=f"{lane},{whole_n}"),
                                        ["--tokens-file", str(tokfile)],
                                        a.out / f"{build}-{name}.lane.log", a.run_seconds)
                    print(f"{build} {name}: lane {rc} in {s:.0f} s", flush=True)
                    if rc != 0 or not lane.is_file():
                        print(failure(build, f"{name} with the processor lane on",
                                      a.out / f"{build}-{name}.lane.log", cmd), file=sys.stderr)
                        return 2
        if a.floor:
            seams = a.out / f"seams-{build}"
            seams.mkdir(exist_ok=True)
            last = seams / f"ffn_out-{SEAM_LAYERS[-1]}.f32"
            if a.again or not last.is_file():
                rc, _, s, cmd = run(exe, a.pack, a.max_context,
                                    dict(env_extra, GLM_CB_DIR=str(seams),
                                         MAYA_GLM_KL_DUMP=f"{seams / 'logits.bin'},1"),
                                    ["--tokens-file", str(a.out / "seams.tokens")], a.out / f"{build}-seams.log",
                                    a.run_seconds)
                print(f"{build} seams: {rc} in {s:.0f} s", flush=True)
                if rc != 0 or not last.is_file():
                    print(failure(build, "the seams", a.out / f"{build}-seams.log", cmd), file=sys.stderr)
                    return 2
        for name, _ in short.items():
            path = a.out / f"{build}-short-{name}.continue.json"
            if a.again or not path.is_file():
                rc, out, s, cmd = run(exe, a.pack, a.max_context, env_extra,
                                     ["--tokens-file", str(a.out / f"short-{name}.tokens"), "--max-new", str(a.new),
                                      "--stream-token"], a.out / f"{build}-short-{name}.continue.log", a.run_seconds)
                print(f"{build} short {name}: {rc} in {s:.0f} s", flush=True)
                ids = generated_ids(out)
                if rc != 0 or not ids:
                    print(failure(build, f"short {name}", a.out / f"{build}-short-{name}.continue.log", cmd), file=sys.stderr)
                    return 2
                path.write_text(json.dumps(ids) + "\n")
    report: dict[str, Any] = {"pack": str(a.pack), "port": str(a.port), "reference": str(a.reference), "device": a.device,
              "whole_positions": a.whole_positions, "decode_positions": a.decode_positions, "new": a.new, "cpu_lane": a.cpu_lane,
              "prefill": a.prefill, "reference_prefill": a.reference_prefill,
              "run_seconds": a.run_seconds, "restarts": restarts_made, "probe": None if a.probe is None else str(a.probe),
              "reference_is_port": a.reference.resolve() == a.port.resolve(), "port_gpus": port_gpus,
              "thresholds": {"top1_min": TOP1_MIN, "dlogprob_max": DLOGPROB_MAX, "min_prompt_tokens": MIN_PROMPT_TOKENS,
                             "floor_se": FLOOR_SE, "loss_se": LOSS_SE, "expert_check_ratio": EXPERT_CHECK_RATIO,
                             "seam_max": SEAM_MAX},
              "prompts": {}, "continuations": {}}
    for name, ids in prompts.items():
        try:
            report["prompts"][name] = compared(a.out, name, ids, a.whole_positions, a.decode_positions)
        except (ValueError, OSError) as problem:
            print(f"glm agreement: {name}: {problem}", file=sys.stderr)
            return 2
        s = report["prompts"][name]
        t = s["tail"]
        after = "" if t is None else (f"; after the prompt path, {t['positions']} positions: the same at "
                                       f"{100 * t['top1_agree']:.2f} %, mean |dlogprob| {t['mean_abs_dlogprob']:.5f}")
        print(f"{name:9s} {s['tokens']} tokens: argmax the same at {100 * s['top1_agree']:.2f} % of {s['positions']} positions "
              f"read one at a time; mean |dlogprob| {s['mean_abs_dlogprob']:.5f} nats, at the argmax "
              f"{s['mean_abs_dlogprob_argmax']:.5f}; loss {s['mean_nll_port']:.4f} / {s['mean_nll_ref']:.4f} "
              f"(the difference {s['nll_diff']:+.4f}, its standard error {s['nll_diff_se']:.4f}){after}", flush=True)
        if a.floor:
            try:
                s["floor"] = floored(a.out, name, ids, s["positions"] + 1)
            except (ValueError, OSError) as problem:
                print(f"glm agreement: {name}: {problem}", file=sys.stderr)
                return 2
            for key, label in (("kl", "KL(reference || port)"), ("mean_abs", "mean |dlogprob|"),
                               ("other_argmax", "another argmax")):
                m = s["floor"]["measures"][key]
                print(f"{'':9s} {label:21s} between the builds {m['between']:.4f}; with the processor lane on, "
                      f"against itself: the port {m['port_own']:.4f}, the reference {m['reference_own']:.4f}; the "
                      f"excess {m['excess']:+.4f} (its paired standard error {m['excess_se']:.4f}): "
                      f"{'within' if m['within'] else 'ABOVE'}", flush=True)
            print(f"{'':9s} loss: the port minus the reference {s['nll_diff']:+.4f}, its paired standard error "
                  f"{s['nll_diff_se']:.4f}: "
                  f"{'within' if abs(s['nll_diff']) <= LOSS_SE * s['nll_diff_se'] else 'ABOVE'}", flush=True)
    for name in short:
        p = json.loads((a.out / f"port-short-{name}.continue.json").read_text())
        r = json.loads((a.out / f"reference-short-{name}.continue.json").read_text())
        first = next((i for i, (x, y) in enumerate(zip(p, r)) if x != y), None)
        report["continuations"][name] = {"port": p, "reference": r, "first_difference": first}
        print(f"short {name:12s}: {len(p)} / {len(r)} tokens, {'the same' if first is None else f'differ at {first}'}", flush=True)
    if a.floor:
        report["expert_check"] = {
            build: next((c for name in prompts
                         if (c := expert_check(a.out / f"{build}-{name}.lane.log")) is not None), None)
            for build in builds}
        try:
            report["seams"] = seam_differences(a.out / "seams-port", a.out / "seams-reference")
        except (ValueError, OSError) as problem:
            print(f"glm agreement: the seams: {problem}", file=sys.stderr)
            return 2
        report.update(floor_verdict(report["prompts"], report["expert_check"], report["seams"]))
        devices = ", ".join(f"the {build} {c['device']:.5f}"
                            for build, c in report["expert_check"].items() if c is not None)
        print(f"expert check, the device against the double reference: {devices or 'no check line'}: "
              f"{'within' if report['expert_check_within'] else 'ABOVE'} one part in ten", flush=True)
        worst = max(report["seams"], key=lambda seam: report["seams"][seam])
        print(f"seams of layers {SEAM_LAYERS[0]} and {SEAM_LAYERS[-1]}: the largest relative difference "
              f"{report['seams'][worst]:.2e} ({worst}): "
              f"{'within' if report['seams_within'] else 'ABOVE'} {SEAM_MAX:g}", flush=True)
    else:
        report.update(verdict(report["prompts"], report["continuations"]))
    (a.out / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    print("glm agreement:", "PASS" if report["pass"] else "FAIL",
          f"({'the floor, ' if a.floor else ''}{a.out / 'compare.json'}; {restarts_made} restart(s) after stalls)")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
