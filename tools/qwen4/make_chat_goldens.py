#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Chat-template goldens for Qwen4. Renders the template from the recorded GGUF headers for
# every case in tests/maya-core/chat/render_cases.json, the way Hugging Face transformers'
# apply_chat_template renders a chat template, and writes tests/maya-core/chat/render_goldens.json:
#
#   { "<case id>": "<the exact prompt string>", ... }
#
# A case that the template rejects through raise_exception() maps to {"error": "<message>"}.
#
# The transformers rendering environment, rebuilt here with jinja2 alone (transformers is not needed):
#   * jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True) with the
#     loopcontrols extension and a {% generation %}...{% endgeneration %} tag that renders its body
#     unchanged (transformers uses that tag only to locate assistant tokens for
#     return_assistant_tokens_mask; it does not change the text);
#   * the tojson filter is json.dumps(value, ensure_ascii=False, indent=None, separators=None,
#     sort_keys=False): ", " and ": " separators, key order kept, no HTML escaping, non-ASCII kept;
#   * globals raise_exception(message), which raises jinja2's TemplateError, and strftime_now(format);
#   * the template is called with messages, tools (None when the request has none), documents=None,
#     add_generation_prompt and the template keyword arguments of the case (enable_thinking,
#     reasoning_effort, preserve_thinking); the template reads no special-token variable, so none is
#     passed;
#   * continue_final_message: a tag is appended to the text of the final message, the template is
#     rendered without a generation prompt and the output is cut at the tag (and right-stripped when
#     the template trimmed the space that follows the tag).
"""Render the Qwen4 chat-template goldens.

    make_chat_goldens.py [--template FILE] [--cases FILE] [--out FILE] [--check] [--show ID]

Without options the template is read from the recorded GGUF headers, the cases from
tests/maya-core/chat/render_cases.json and the goldens are written to
tests/maya-core/chat/render_goldens.json.

--check   render and compare with the goldens on disk instead of writing them (exit status 1 on
          any difference), for CI
--show ID print the rendered prompt of one case to stdout
"""

import argparse
import copy
import datetime
import hashlib
import json
import sys
from pathlib import Path

try:
    import jinja2
    from jinja2 import meta, nodes
    from jinja2.exceptions import TemplateError
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:  # pragma: no cover - reported to the user
    sys.exit("make_chat_goldens.py needs jinja2 >= 3.1 (pip install jinja2)")

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CASES = REPO / "tests" / "maya-core" / "chat" / "render_cases.json"
DEFAULT_OUT = REPO / "tests" / "maya-core" / "chat" / "render_goldens.json"

# transformers' marker for continue_final_message (the trailing space is part of it)
CONTINUE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "

# Keys a case may have; anything else is a typo in render_cases.json.
CASE_KEYS = {"id", "description", "messages", "tools", "add_generation_prompt", "kwargs",
             "continue_final_message", "expect_error", "notes"}


class TemplateRaised(TemplateError):
    """Raised by the template's own raise_exception() call (transformers raises TemplateError)."""


class GenerationTag(Extension):
    """{% generation %} ... {% endgeneration %}: renders the enclosed body as it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys)


def _raise_exception(message):
    raise TemplateRaised(message)


def _strftime_now(fmt):
    return datetime.datetime.now().strftime(fmt)


def make_environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[GenerationTag, loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env


def template_variables(env, source):
    """Names the template may read from its context (a superset: it includes names that the template
    also sets itself); jinja2 globals such as namespace are left out."""
    names = meta.find_undeclared_variables(env.parse(source))
    return {name for name in names if name not in env.globals}


def render(template, case):
    """The prompt for one case, as transformers' apply_chat_template(tokenize=False) returns it."""
    messages = copy.deepcopy(case["messages"])
    tools = copy.deepcopy(case["tools"]) if "tools" in case else None
    kwargs = dict(case.get("kwargs", {}))
    add_generation_prompt = bool(case.get("add_generation_prompt", False))
    continue_final = bool(case.get("continue_final_message", False))

    final_text = None
    if continue_final:
        if add_generation_prompt:
            raise ValueError("continue_final_message and add_generation_prompt are not compatible")
        final = messages[-1]
        content = final["content"]
        if isinstance(content, (list, tuple)):
            for part in reversed(content):
                if "text" in part:
                    final_text = part["text"]
                    part["text"] = part["text"] + CONTINUE_TAG
                    break
            else:
                raise ValueError("continue_final_message needs a text part in the final message")
        else:
            final_text = content
            final["content"] = content + CONTINUE_TAG

    text = template.render(messages=messages, tools=tools, documents=None,
                           add_generation_prompt=add_generation_prompt, **kwargs)

    if continue_final:
        tag = CONTINUE_TAG.strip()
        if final_text.strip() not in text or tag not in text:
            raise ValueError("the final message does not appear in the rendered chat")
        at = text.rindex(tag)
        if text[at:at + len(CONTINUE_TAG)] == CONTINUE_TAG:
            text = text[:at]
        else:
            text = text[:at].rstrip()
    return text


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cases = data["cases"]
    seen = set()
    for case in cases:
        unknown = set(case) - CASE_KEYS
        if unknown:
            raise SystemExit(f"{path}: case {case.get('id')!r} has unknown keys {sorted(unknown)}")
        if case["id"] in seen:
            raise SystemExit(f"{path}: duplicate case id {case['id']!r}")
        seen.add(case["id"])
    return data, cases


def build_goldens(template_path, cases_path, allow_other_template=False):
    if template_path is None:
        if __package__:
            from .fixture_template import model_template
        else:
            from fixture_template import model_template
        source = model_template()
    else:
        source = Path(template_path).read_text(encoding="utf-8")
    data, cases = load_cases(cases_path)

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    pinned = data.get("template", {}).get("sha256")
    if pinned and digest != pinned and not allow_other_template:
        raise SystemExit(f"{template_path}: sha256 {digest} is not the pinned {pinned} "
                         "(use --any-template to render another template)")

    env = make_environment()
    template = env.from_string(source)
    readable = template_variables(env, source)

    goldens = {}
    problems = []
    for case in cases:
        cid = case["id"]
        for name in case.get("kwargs", {}):
            if name not in readable:
                problems.append(f"{cid}: the template does not read the keyword argument {name!r}")
        expected_error = case.get("expect_error")
        try:
            goldens[cid] = render(template, case)
        except TemplateRaised as e:
            message = str(e)
            goldens[cid] = {"error": message}
            if expected_error is None:
                problems.append(f"{cid}: unexpected template error: {message}")
            elif expected_error not in message:
                problems.append(f"{cid}: error {message!r} does not contain {expected_error!r}")
            continue
        if expected_error is not None:
            problems.append(f"{cid}: expected an error containing {expected_error!r}, the template rendered")
    return goldens, problems, digest, readable


def dump_goldens(goldens):
    return json.dumps(goldens, ensure_ascii=False, indent=1) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", help="the chat template (.jinja)")
    ap.add_argument("--cases", default=str(DEFAULT_CASES), help="render_cases.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="render_goldens.json to write or check")
    ap.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    ap.add_argument("--show", metavar="ID", help="print the prompt of one case")
    ap.add_argument("--any-template", action="store_true", help="do not require the pinned template sha256")
    args = ap.parse_args(argv)

    goldens, problems, digest, _ = build_goldens(args.template, args.cases, args.any_template)
    if problems:
        for p in problems:
            print("error:", p, file=sys.stderr)
        return 1

    if args.show:
        value = goldens.get(args.show)
        if value is None:
            print(f"no case {args.show!r}", file=sys.stderr)
            return 1
        sys.stdout.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) + "\n")
        return 0

    n_err = sum(1 for v in goldens.values() if not isinstance(v, str))
    text = dump_goldens(goldens)
    if args.check:
        try:
            old = json.loads(Path(args.out).read_text(encoding="utf-8"))
        except FileNotFoundError:
            print(f"{args.out}: missing", file=sys.stderr)
            return 1
        differ = [cid for cid in goldens if old.get(cid) != goldens[cid]]
        extra = [cid for cid in old if cid not in goldens]
        for cid in differ:
            print(f"differs: {cid}", file=sys.stderr)
        for cid in extra:
            print(f"not a case any more: {cid}", file=sys.stderr)
        if differ or extra:
            return 1
        print(f"{len(goldens)} cases match {args.out} (template sha256 {digest[:16]}, jinja2 {jinja2.__version__})")
        return 0

    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: {len(goldens)} cases, {n_err} rejected by the template "
          f"(template sha256 {digest[:16]}, jinja2 {jinja2.__version__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
