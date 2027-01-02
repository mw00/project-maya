# SPDX-License-Identifier: MIT
"""Clean-room repetition & agent-loop guard for Maya serving.

Provides:
  - Exact cycle detection up to 4096-token periods (configurable via
    ``MAYA_LOOP_P_MAX``, default 4096).
  - Smooth stream holdback controlled by ``HOLD_MIN_RUN`` and ``HOLD_MAX`` so
    normal output streams without micro-stutter while repeating tails are held
    back cleanly.
  - ``#2155`` temporary thinking-penalty termination at ``think_end`` via
    ``split_answer()`` so thinking-phase repetition penalties never leak into
    answer sampling.
  - ``#2164`` across-turn harness reminder stripping (``<system-reminder>``,
    step clocks, and repeated-tool warnings) so repeated agent tool loops are
    detected reliably across turns.
"""

from __future__ import annotations

import collections
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Tunable defaults
# ---------------------------------------------------------------------------

P_MIN = 8
DEFAULT_P_MAX = 4096
P_MAX_HARD_CAP = 16384
MAYA_LOOP_P_MAX_ENV = "MAYA_LOOP_P_MAX"

SHORT_BELOW = 32
REPS_SHORT = 4
REPS_LONG = 3
MIN_SPAN = 96

REPS_SHORT_THINK = 5
REPS_LONG_THINK = 4
MIN_SPAN_THINK = 192

HOLD_MIN_RUN = 16
HOLD_MAX = 64

THINK_PENALTIES = 2
STOP_AFTER = 4
LOOP_PENALTY = 1.15
PENALTY_MIN_N = 128
PENALTY_EXTRA = 128
PENALTY_N_MAX = 4096

BOS_ID = 0
BOS_REPS = 8

ACTION_PENALTY = "penalty"
ACTION_CLOSE_THINKING = "close_thinking"
ACTION_STOP = "stop"


def resolve_p_max(override: int | None = None) -> int:
    """Resolve maximum detectable cycle period from override or ``MAYA_LOOP_P_MAX``."""
    if override is not None:
        return max(P_MIN, min(P_MAX_HARD_CAP, int(override)))
    raw = os.environ.get(MAYA_LOOP_P_MAX_ENV, "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed >= P_MIN:
                return min(P_MAX_HARD_CAP, parsed)
        except ValueError:
            pass
    return DEFAULT_P_MAX


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CycleMatch:
    """Detected exact periodicity at the tail of the generated token stream."""

    period: int
    repeats: int

    @property
    def copies(self) -> float:
        return (self.repeats + self.period) / self.period


@dataclass
class PenaltySpec:
    """Active temporary repetition penalty triggered by a detected loop."""

    penalty_repeat: float
    penalty_last_n: int
    remaining_tokens: int
    origin: str  # "thinking" or "answer"


@dataclass(frozen=True)
class LoopAction:
    """Action returned when ``LoopGuard`` breaks a detected loop."""

    kind: str  # ACTION_PENALTY, ACTION_CLOSE_THINKING, ACTION_STOP
    period: int
    copies: float
    drop: int
    where: str  # "thinking" or "answer"
    at: int
    penalty: PenaltySpec | None = None
    bos: bool = False


@dataclass
class FeedResult:
    """Outcome of feeding one generated token into ``LoopGuard``."""

    emitted: list[int]
    action: LoopAction | None = None
    split_answer: bool = False
    penalty_cleared: bool = False
    held: int = 0


@dataclass(frozen=True)
class ToolLoopFinding:
    """Result of across-turn tool repetition inspection."""

    detected: bool
    tool_name: str = ""
    repetitions: int = 0
    note: str = ""


# ---------------------------------------------------------------------------
# Exact rolling cycle detector (up to 4096-token cycles)
# ---------------------------------------------------------------------------


class CycleDetector:
    """Incremental exact periodicity detector over token IDs.

    For each incoming token at position ``i``, only prior occurrences of the
    same token within ``[i - p_max, i - p_min]`` are inspected. Active suffix
    runs ``runs[p]`` track consecutive tokens matching ``tok[i] == tok[i - p]``.
    """

    def __init__(
        self,
        *,
        p_min: int = P_MIN,
        p_max: int | None = None,
        short_below: int = SHORT_BELOW,
        reps_short: int = REPS_SHORT,
        reps_long: int = REPS_LONG,
        min_span: int = MIN_SPAN,
        reps_short_think: int = REPS_SHORT_THINK,
        reps_long_think: int = REPS_LONG_THINK,
        min_span_think: int = MIN_SPAN_THINK,
    ) -> None:
        self.p_min = max(1, int(p_min))
        self.p_max = resolve_p_max(p_max)
        if self.p_max < self.p_min:
            self.p_max = self.p_min

        self._need_answer = [0] * (self.p_max + 1)
        self._need_think = [0] * (self.p_max + 1)
        for p in range(self.p_min, self.p_max + 1):
            r_ans = reps_short if p < short_below else reps_long
            self._need_answer[p] = max((r_ans - 1) * p, min_span - p)
            r_thk = reps_short_think if p < short_below else reps_long_think
            self._need_think[p] = max((r_thk - 1) * p, min_span_think - p)

        self.total_tokens: int = 0
        self._seen: dict[int, list[int]] = {}
        self.runs: dict[int, int] = {}
        self.max_run: int = 0

    def reset(self, kept_tokens: Sequence[int] = ()) -> None:
        """Rebuild token positions from the kept suffix and clear active runs."""
        self.total_tokens = 0
        self._seen = {}
        self.runs = {}
        self.max_run = 0
        if kept_tokens:
            tail = list(kept_tokens)[-3 * self.p_max :]
            for idx, tok in enumerate(tail):
                bucket = self._seen.get(tok)
                if bucket is None:
                    self._seen[tok] = [idx]
                else:
                    lo = idx - self.p_max
                    if bucket and bucket[0] < lo:
                        drop_n = 0
                        while drop_n < len(bucket) and bucket[drop_n] < lo:
                            drop_n += 1
                        if drop_n:
                            del bucket[:drop_n]
                    bucket.append(idx)
            self.total_tokens = len(tail)

    def clear_runs(self) -> None:
        """Clear active repetition runs while preserving token position history."""
        self.runs = {}
        self.max_run = 0

    def push(self, token_id: int, *, thinking: bool = False) -> CycleMatch | None:
        """Advance the detector by one token and return a ``CycleMatch`` if triggered."""
        i = self.total_tokens
        self.total_tokens = i + 1

        bucket = self._seen.get(token_id)
        if bucket is None:
            self._seen[token_id] = [i]
            self.runs = {}
            self.max_run = 0
            return None

        lo = i - self.p_max
        if bucket and bucket[0] < lo:
            trim = 0
            while trim < len(bucket) and bucket[trim] < lo:
                trim += 1
            if trim:
                del bucket[:trim]

        prev_runs = self.runs
        thresholds = self._need_think if thinking else self._need_answer
        new_runs: dict[int, int] = {}
        best_run = 0
        matched_period: int | None = None
        matched_run = 0

        for j in bucket:
            p = i - j
            if p < self.p_min:
                break
            run_len = prev_runs.get(p, 0) + 1
            new_runs[p] = run_len
            if run_len > best_run:
                best_run = run_len
            if run_len >= thresholds[p]:
                # Prefer the smallest (primitive) period that meets its threshold.
                if matched_period is None or p < matched_period:
                    matched_period = p
                    matched_run = run_len

        bucket.append(i)
        self.runs = new_runs
        self.max_run = best_run

        if matched_period is not None:
            return CycleMatch(period=matched_period, repeats=matched_run)
        return None


# ---------------------------------------------------------------------------
# LoopGuard: smooth holdback + #2155 split_answer at think_end
# ---------------------------------------------------------------------------


class LoopGuard:
    """Stateful per-request loop guard with smooth holdback and ``#2155`` reset.

    Key behaviours:
      - Smooth holdback: holds 0 tokens while ``detector.max_run < HOLD_MIN_RUN``;
        ramps smoothly up to ``HOLD_MAX`` tokens once a repeating run develops.
      - Temporary repetition penalty: breaks the initial loop with a bounded
        ``PenaltySpec``.
      - ``#2155`` boundary reset: ``split_answer()`` (invoked automatically when
        ``think_end`` arrives during thinking, or called explicitly) immediately
        terminates any active thinking-phase penalty before answer sampling.
    """

    def __init__(
        self,
        *,
        p_max: int | None = None,
        p_min: int = P_MIN,
        hold_min_run: int = HOLD_MIN_RUN,
        hold_max: int = HOLD_MAX,
        think_end: int | None = None,
        think_end_also: int | None = None,
        in_thinking: bool = False,
        think_penalties: int = THINK_PENALTIES,
        stop_after: int = STOP_AFTER,
        loop_penalty: float = LOOP_PENALTY,
        bos_id: int | None = None,
        bos_reps: int = BOS_REPS,
    ) -> None:
        self.p_max = resolve_p_max(p_max)
        self.hold_min_run = max(1, int(hold_min_run))
        self.hold_max = max(0, int(hold_max))
        self.think_end = think_end
        self.think_end_also = think_end_also
        self.in_thinking = bool(in_thinking)
        self.think_penalties = max(0, int(think_penalties))
        self.stop_after = max(1, int(stop_after))
        self.loop_penalty = float(loop_penalty)
        self.bos_id = None if bos_id is None else int(bos_id)
        self.bos_reps = max(1, int(bos_reps))
        self.bos_run: int = 0

        self.detector = CycleDetector(p_min=p_min, p_max=self.p_max)
        self.penalty: PenaltySpec | None = None
        self.thinking_loops: int = 0
        self.answer_loops: int = 0
        self.total_loops: int = 0
        self.split_answer_count: int = 0
        self.penalties_cleared_at_think_end: int = 0

        self._pending: collections.deque[int] = collections.deque()
        self._history: list[int] = []

    @property
    def history(self) -> list[int]:
        """Copy of accepted token IDs retained so far."""
        return list(self._history)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def smooth_hold_target(self, max_run: int) -> int:
        """Compute smooth holdback depth from current longest repeat run."""
        if self.hold_max <= 0 or max_run < self.hold_min_run:
            return 0
        return min(max_run, self.hold_max)

    def active_sampling_overrides(self) -> dict[str, Any]:
        """Return temporary sampling overrides if a loop penalty is active."""
        if self.penalty is None:
            return {}
        return {
            "penalty_repeat": self.penalty.penalty_repeat,
            "penalty_last_n": self.penalty.penalty_last_n,
        }

    def split_answer(self) -> bool:
        """Transition from thinking to answer at ``think_end`` (issue ``#2155``).

        Terminates any active temporary penalty that originated in the thinking
        phase so answer sampling starts with clean sampling parameters, and
        clears thinking-phase repetition runs.

        Returns ``True`` if an active thinking-phase penalty was cleared.
        """
        self.in_thinking = False
        self.split_answer_count += 1
        cleared = False
        if self.penalty is not None and self.penalty.origin == "thinking":
            self.penalty = None
            self.penalties_cleared_at_think_end += 1
            cleared = True
        self.detector.clear_runs()
        self.bos_run = 0
        return cleared

    def _is_think_end(self, token_id: int) -> bool:
        if self.think_end is not None and token_id == self.think_end:
            return True
        if self.think_end_also is not None and token_id == self.think_end_also:
            return True
        return False

    def feed(self, token_id: int) -> FeedResult:
        """Process one newly generated token ID."""
        self._history.append(token_id)
        self._pending.append(token_id)

        # Advance active temporary penalty countdown.
        if self.penalty is not None:
            self.penalty.remaining_tokens -= 1
            if self.penalty.remaining_tokens <= 0:
                self.penalty = None

        # Issue #2155: terminate temporary thinking penalty cleanly at think_end.
        if self.in_thinking and self._is_think_end(token_id):
            emitted = list(self._pending)
            self._pending.clear()
            cleared = self.split_answer()
            return FeedResult(
                emitted=emitted,
                action=None,
                split_answer=True,
                penalty_cleared=cleared,
                held=0,
            )

        # Abort immediately on consecutive generated BOS tokens (DeepSeek templates).
        if self.bos_id is not None:
            if token_id == self.bos_id:
                self.bos_run += 1
                if self.bos_run >= self.bos_reps:
                    at = len(self._history)
                    where = "thinking" if self.in_thinking else "answer"
                    self.total_loops += 1
                    if self.in_thinking:
                        self.thinking_loops += 1
                    else:
                        self.answer_loops += 1
                    drop_count = min(self.bos_run, len(self._pending))
                    for _ in range(drop_count):
                        self._pending.pop()
                        if self._history:
                            self._history.pop()
                    emitted = list(self._pending)
                    self._pending.clear()
                    self.bos_run = 0
                    self.detector.reset(self._history)
                    action = LoopAction(
                        kind=ACTION_STOP,
                        period=1,
                        copies=float(drop_count),
                        drop=drop_count,
                        where=where,
                        at=at,
                        bos=True,
                    )
                    return FeedResult(
                        emitted=emitted,
                        action=action,
                        split_answer=False,
                        penalty_cleared=False,
                        held=0,
                    )
            else:
                self.bos_run = 0

        match = self.detector.push(token_id, thinking=self.in_thinking)
        if match is not None:
            return self._handle_match(match)

        target = max(self.smooth_hold_target(self.detector.max_run), self.bos_run)
        emitted: list[int] = []
        while len(self._pending) > target:
            emitted.append(self._pending.popleft())

        return FeedResult(
            emitted=emitted,
            action=None,
            split_answer=False,
            penalty_cleared=False,
            held=len(self._pending),
        )

    def _handle_match(self, match: CycleMatch) -> FeedResult:
        at = len(self._history)
        where = "thinking" if self.in_thinking else "answer"
        self.total_loops += 1

        if self.in_thinking:
            self.thinking_loops += 1
            if self.thinking_loops <= self.think_penalties and self.total_loops < self.stop_after:
                kind = ACTION_PENALTY
            else:
                kind = ACTION_CLOSE_THINKING
        else:
            self.answer_loops += 1
            if self.answer_loops == 1 and self.total_loops < self.stop_after:
                kind = ACTION_PENALTY
            else:
                kind = ACTION_STOP

        # Drop unsent repeating tail tokens held in _pending; flush earlier safe tokens.
        drop_count = min(match.repeats, len(self._pending))
        for _ in range(drop_count):
            self._pending.pop()
            if self._history:
                self._history.pop()
        emitted = list(self._pending)
        self._pending.clear()

        self.detector.reset(self._history)

        penalty_spec: PenaltySpec | None = None
        if kind == ACTION_PENALTY:
            window = min(PENALTY_N_MAX, max(PENALTY_MIN_N, 2 * match.period))
            duration = 2 * match.period + PENALTY_EXTRA
            penalty_spec = PenaltySpec(
                penalty_repeat=self.loop_penalty,
                penalty_last_n=window,
                remaining_tokens=duration,
                origin=where,
            )
            self.penalty = penalty_spec
        elif kind == ACTION_CLOSE_THINKING:
            # Closing thinking ends any prior thinking penalty before the answer.
            self.split_answer()

        action = LoopAction(
            kind=kind,
            period=match.period,
            copies=match.copies,
            drop=drop_count,
            where=where,
            at=at,
            penalty=penalty_spec,
        )
        return FeedResult(
            emitted=emitted,
            action=action,
            split_answer=(kind == ACTION_CLOSE_THINKING),
            penalty_cleared=(kind == ACTION_CLOSE_THINKING),
            held=0,
        )

    def flush(self) -> list[int]:
        """Release all remaining held-back tokens at end-of-generation."""
        emitted = list(self._pending)
        self._pending.clear()
        return emitted


# ---------------------------------------------------------------------------
# Issue #2164: across-turn harness reminder stripping & tool-loop detection
# ---------------------------------------------------------------------------

_TAG_BLOCK_RE = re.compile(
    r"<(?:system[-_]reminder|repeated[-_]tool[-_]warning|tool[-_]warning)\b[^>]*>"
    r".*?"
    r"</(?:system[-_]reminder|repeated[-_]tool[-_]warning|tool[-_]warning)>",
    re.IGNORECASE | re.DOTALL,
)

_STEP_CLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bracketed counters: [Step 12/50], [Turn 4/20], [Iteration 2 of 8], [Clock: 12:34:56]
    re.compile(
        r"\[(?:step|turn|iteration|round|budget|clock|elapsed)\s*[:#]?\s*[^\]]{1,80}\]",
        re.IGNORECASE,
    ),
    # Standalone line step/turn/time/budget notices
    re.compile(
        r"(?im)^[ \t]*(?:step|turn|iteration|round)\s+\d+\s*(?:/|of)\s*\d+[^\n]*$",
    ),
    re.compile(
        r"(?im)^[ \t]*(?:you\s+have\s+\d+\s+(?:steps?|turns?|iterations?)\s+(?:remaining|left)[^\n]*|"
        r"(?:steps?|turns?)\s+remaining\s*:\s*\d+[^\n]*|"
        r"elapsed(?:\s+time)?\s*:\s*[\d.]+\s*(?:ms|s|sec|seconds|m|min)?[^\n]*|"
        r"current\s+time\s*:\s*[^\n]+)$",
    ),
)

_REPEATED_TOOL_WARNING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?im)^[ \t]*(?:\[(?:maya(?:\s+loop\s+guard)?|loop[-_\s]?guard|warning)\][^\n]*|"
        r"(?:warning|notice)\s*:\s*[^\n]*(?:repeated\s+tool|same\s+tool|already\s+called)[^\n]*|"
        r"you\s+have\s+(?:already\s+)?called\s+[^\n]*(?:times|same\s+arguments|repeatedly)[^\n]*)$",
    ),
)

_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def strip_harness_reminders(text: str) -> str:
    """Strip ephemeral agent-harness reminders from message text (issue ``#2164``).

    Removes:
      - ``<system-reminder>...</system-reminder>`` (and warning tag blocks)
      - Step clocks, turn/iteration counters, and elapsed-time notices
      - Repeated-tool warning banners injected by agent harnesses or loop guards
    """
    if not text:
        return ""
    cleaned = _TAG_BLOCK_RE.sub("", text)
    for pat in _STEP_CLOCK_PATTERNS:
        cleaned = pat.sub("", cleaned)
    for pat in _REPEATED_TOOL_WARNING_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_message_text(content: Any) -> str:
    """Extract text from string or structured content blocks and strip reminders."""
    if content is None:
        return ""
    if isinstance(content, str):
        return strip_harness_reminders(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                itype = item.get("type")
                if itype == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif itype == "tool_result":
                    parts.append(normalize_message_text(item.get("content")))
        return strip_harness_reminders("\n".join(p for p in parts if p))
    return strip_harness_reminders(str(content))


def _canonical_args(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        raw_s = raw_args.strip()
        try:
            parsed = json.loads(raw_s)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except ValueError:
            return raw_s
    try:
        return json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return str(raw_args)


def detect_tool_loop(
    messages: Sequence[Mapping[str, Any]],
    *,
    min_repeats: int = 3,
    window: int = 12,
) -> ToolLoopFinding:
    """Detect across-turn repeated tool calls while ignoring harness reminders.

    Supports both OpenAI (``tool_calls`` + ``role="tool"``) and Anthropic
    (``tool_use`` + ``tool_result`` blocks) conversation schemas. User messages
    consisting solely of stripped harness reminders do not reset the window.
    """
    if not messages:
        return ToolLoopFinding(detected=False)

    # Locate the last substantive user turn (ignoring reminder-only user messages
    # and Anthropic tool_result-only user messages).
    start_idx = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            has_non_tool_text = any(
                isinstance(b, Mapping)
                and b.get("type") == "text"
                and bool(strip_harness_reminders(str(b.get("text", ""))))
                for b in content
            )
            if has_non_tool_text:
                start_idx = idx + 1
        else:
            if normalize_message_text(content):
                start_idx = idx + 1

    calls_by_id: dict[str, tuple[str, str]] = {}
    records: list[tuple[str, str, str]] = []

    for msg in messages[start_idx:]:
        role = msg.get("role", "")
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    tc_id = str(tc.get("id", ""))
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        name = str(fn.get("name", ""))
                        args = _canonical_args(fn.get("arguments", ""))
                    else:
                        name = str(tc.get("name", ""))
                        args = _canonical_args(tc.get("arguments", ""))
                    if tc_id:
                        calls_by_id[tc_id] = (name, args)
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                        tc_id = str(blk.get("id", ""))
                        name = str(blk.get("name", ""))
                        args = _canonical_args(blk.get("input", {}))
                        if tc_id:
                            calls_by_id[tc_id] = (name, args)

        elif role == "tool":
            tc_id = str(msg.get("tool_call_id", ""))
            name, args = calls_by_id.get(tc_id, (str(msg.get("name", "")), ""))
            norm_res = normalize_message_text(msg.get("content"))
            records.append((name, args, norm_res))

        elif role == "user" and isinstance(msg.get("content"), list):
            for blk in msg["content"]:
                if isinstance(blk, Mapping) and blk.get("type") == "tool_result":
                    tc_id = str(blk.get("tool_use_id", ""))
                    name, args = calls_by_id.get(tc_id, ("", ""))
                    norm_res = normalize_message_text(blk.get("content"))
                    records.append((name, args, norm_res))

    if len(records) < min_repeats:
        return ToolLoopFinding(detected=False)

    recent = records[-window:]
    latest = recent[-1]
    count = sum(1 for rec in recent if rec == latest)
    if count >= min_repeats:
        tool_name = latest[0] or "tool"
        note = (
            f"Tool '{tool_name}' was called {count} times with identical "
            f"arguments and returned the same result; try a different approach."
        )
        return ToolLoopFinding(
            detected=True,
            tool_name=tool_name,
            repetitions=count,
            note=note,
        )
    return ToolLoopFinding(detected=False)
