#!/usr/bin/env python3
"""Compare NemoChonk tool choices on a running Maya server. No tools are executed."""
import argparse
import json
import os
import urllib.error
import urllib.request


def tool(name, description, field):
    parameters = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


CALCULATOR = tool("calculator", "Evaluate an arithmetic expression", "expression")
PROMPT = "Use calculator to compute (137 + 268) * 19. Pass the original expression."


def probe(args, tool_choice):
    body = {"model": args.model, "stream": False, "temperature": 0, "seed": args.seed,
            "max_tokens": args.max_tokens, "reasoning_effort": "high", "tool_choice": tool_choice,
            "messages": [{"role": "user", "content": PROMPT}], "tools": [CALCULATOR]}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("MAYA_REPRO_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["MAYA_REPRO_API_KEY"]
    req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            data = json.load(response)
    except urllib.error.URLError as exc:
        raise SystemExit(f"{tool_choice} failed at {req.full_url}: {exc}") from exc

    choice = data["choices"][0]
    message = choice["message"]
    # Show the API fields that changed, without dumping model reasoning or random IDs.
    summary = {"case": tool_choice, "reasoning_chars": len(message.get("reasoning_content") or ""),
               "content_chars": len(message.get("content") or ""),
               "tool_calls": [call["function"] for call in message.get("tool_calls") or []],
               "finish_reason": choice["finish_reason"], "completion_tokens": data["usage"]["completion_tokens"]}
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="nemochonk-nano-95b-maya-m")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for choice in ("required", "auto"):
        probe(args, choice)


if __name__ == "__main__":
    main()
