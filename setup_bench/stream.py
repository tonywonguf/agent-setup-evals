"""Read the stream-json output of one Claude Code session and give its metrics.

Token metrics:
- raw: the numbers that the API reports (input, output, cache read, cache write).
- first_ctx: the size of the prompt of the first model call. This is the start context.
- norm_in: input tokens with an ideal prompt cache. For each model call of a session, the
  tokens that the previous call had count 0.1, and the new tokens count 1.25. This number
  does not change when a different run filled the prompt cache a short time before. Each
  subagent is a session of its own, and its first call has only new tokens.
- norm_tok: norm_in + 5 x output tokens. An output token costs 5 input tokens.

norm_in is an estimate. The stream gives the size of each prompt, not its text. When a prompt
is smaller than the prompt before it, or after a compaction, the session made its context
again. Then only the tokens of the first prompt count as tokens from the cache. The metrics
`ctx_drops` and `compactions` count these events.
"""

import gzip
import re
from pathlib import Path

from . import untrusted
from .untrusted import items, number, record, text

OUT_WEIGHT = 5.0
NEW_WEIGHT = 1.25
REUSE_WEIGHT = 0.1
# The largest stream that the benchmark reads. The usual size is less than 5 MiB.
MAX_STREAM = 64 * 1024 * 1024


def _prompt_size(usage: dict) -> int:
    return (
        number(usage.get("input_tokens"))
        + number(usage.get("cache_read_input_tokens"))
        + number(usage.get("cache_creation_input_tokens"))
    )


def is_result_line(line: bytes) -> bool:
    """Give True for the line that a session writes when its work is complete."""
    if b'"type":"result"' not in line:
        return False
    try:
        event = untrusted.loads(line)
    except ValueError:
        return False
    return isinstance(event, dict) and event.get("type") == "result"


def normalized(sizes: list, resets: set | None = None) -> tuple[float, int]:
    """Give (weighted prompt tokens, count of context drops) for the calls of one session.

    `sizes` has the prompt size of each call. `resets` has the indexes of the calls that
    come directly after a compaction.
    """
    total, prev, drops = 0.0, 0, 0
    for i, size in enumerate(sizes):
        if i and (i in (resets or ()) or size < prev):
            drops += 1
            reused = min(size, sizes[0])
        else:
            reused = min(size, prev)
        total += REUSE_WEIGHT * reused + NEW_WEIGHT * (size - reused)
        prev = size
    return total, drops


def parse(path: Path) -> dict:
    """Give the metrics and the events of the session in the file `path`.

    The session can write into its stream. If a value has an incorrect type, or if the
    stream is too large, the metrics are those of an empty stream. `fault` gives the reason.
    """
    # An experiment keeps the stream of each run as a gzip file.
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        data = f.read(MAX_STREAM + 1)
    if len(data) > MAX_STREAM:
        return _metrics("", f"the stream has more than {MAX_STREAM} bytes")
    try:
        return _metrics(data.decode(errors="replace"))
    except (TypeError, ValueError, ArithmeticError) as e:
        # The text of the error can have words of the session. The type is sufficient.
        return _metrics("", f"the stream has a malformed value ({type(e).__name__})")


def _metrics(stream_text: str, fault: str = "") -> dict:
    """Give the metrics of the text of a stream."""
    init: dict = {}
    result: dict = {}
    calls: list = []  # one entry for each model call of the main session
    seen: set = set()
    resets: set = set()
    compactions = 0
    reset_next = False
    sub_calls: dict = {}  # the calls of each subagent, by the id of the tool call that made it
    sub_seen: set = set()
    tools: list = []
    tool_results: dict = {}
    hooks: list = []
    rate: dict = {}
    texts: list = []
    service: list = []  # the texts that Claude Code or the API wrote, not the model
    bad_lines = 0
    # A record ends with a line feed. `splitlines` is wrong here, because it also cuts at
    # other characters (for example U+2028) that a JSON string can contain.
    for line in stream_text.split("\n"):
        if not line.startswith("{"):
            continue
        try:
            ev = untrusted.loads(line)
        except ValueError:
            bad_lines += 1
            continue
        kind = ev.get("type")
        if kind == "system":
            sub = text(ev.get("subtype"))
            if sub == "init" and not init:
                init = ev
            elif "compact" in sub:
                compactions += 1
                reset_next = True
            elif sub == "hook_response":
                out = text(ev.get("output") or ev.get("stdout"))
                hooks.append(
                    {
                        "name": text(ev.get("hook_name")),
                        "event": text(ev.get("hook_event")),
                        "chars": len(out),
                        "exit_code": ev.get("exit_code"),
                        "outcome": ev.get("outcome"),
                    }
                )
        elif kind == "assistant":
            msg = record(ev.get("message"))
            mid = msg.get("id")
            usage = record(msg.get("usage"))
            parent = ev.get("parent_tool_use_id")
            main = not parent
            # Claude Code writes its own messages (for example a plan limit) as this model.
            own = msg.get("model") == "<synthetic>"
            if own:
                pass
            elif main and mid not in seen:
                seen.add(mid)
                if reset_next:
                    resets.add(len(calls))
                    reset_next = False
                calls.append(_prompt_size(usage))
            elif not main and mid not in sub_seen:
                sub_seen.add(mid)
                sub_calls.setdefault(parent, []).append(_prompt_size(usage))
            for block in items(msg.get("content")):
                block = record(block)
                if block.get("type") == "tool_use":
                    tools.append(
                        {
                            "id": block.get("id"),
                            "name": text(block.get("name")),
                            # The model can give an input that is not an object.
                            "input": value
                            if isinstance(value := block.get("input"), dict)
                            else {},
                            "main": main,
                        }
                    )
                elif block.get("type") == "text" and main:
                    texts.append(text(block.get("text")))
                    if own:
                        service.append(texts[-1])
        elif kind == "user":
            for block in record(ev.get("message")).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    content = block.get("content")
                    if isinstance(content, list):
                        content = "\n".join(
                            str(c.get("text", ""))
                            for c in content
                            if isinstance(c, dict)
                        )
                    tool_results[block.get("tool_use_id")] = {
                        "is_error": bool(block.get("is_error")),
                        "text": str(content or "")[:4000],
                    }
        elif kind == "rate_limit_event":
            rate = record(ev.get("rate_limit_info"))
        elif kind == "result":
            result = ev

    norm_in, ctx_drops = normalized(calls, resets)
    for sizes in sub_calls.values():
        norm_in += normalized(sizes)[0]

    service += [text(result.get("result")), str(result.get("errors") or "")]
    usage = record(result.get("usage"))
    model_usage = record(result.get("modelUsage"))
    out_tok = sum(
        number(record(m).get("outputTokens")) for m in model_usage.values()
    ) or number(usage.get("output_tokens"))
    windows = record(rate.get("unifiedWindows"))

    def window(name: str, key: str) -> float | None:
        value = record(windows.get(name)).get(key)
        return None if value is None else number(value)

    for t in tools:
        r = tool_results.get(t["id"]) or {}
        t["is_error"] = r.get("is_error", False)
        t["result"] = r.get("text", "")

    hook_chars: dict = {}
    for h in hooks:
        key = f"{h['event']}:{h['name']}"
        hook_chars[key] = hook_chars.get(key, 0) + h["chars"]

    return {
        "ok": bool(result)
        and not result.get("is_error")
        and result.get("subtype") == "success",
        "ended": text(result.get("subtype")) or "no_result",
        "final": text(result.get("result")) or (texts[-1] if texts else ""),
        "service_text": "\n".join(t for t in dict.fromkeys(service) if t),
        "texts": texts,
        "turns": number(result.get("num_turns")),
        "calls": len(calls),
        "wall_s": round(number(result.get("duration_ms")) / 1000, 1),
        "api_s": round(number(result.get("duration_api_ms")) / 1000, 1),
        "cost_usd": number(result.get("total_cost_usd")) or 0.0,
        "in_tok": number(usage.get("input_tokens")),
        "out_tok": out_tok,
        "cache_read": number(usage.get("cache_read_input_tokens")),
        "cache_write": number(usage.get("cache_creation_input_tokens")),
        "first_ctx": calls[0] if calls else 0,
        "max_ctx": max(calls) if calls else 0,
        "ctx_drops": ctx_drops,
        "compactions": compactions,
        "sub_calls": sum(len(s) for s in sub_calls.values()),
        "norm_in": round(norm_in),
        "norm_tok": round(norm_in + OUT_WEIGHT * out_tok),
        "tools": tools,
        "tool_count": len(tools),
        "denials": len(items(result.get("permission_denials"))),
        "hook_chars": sum(hook_chars.values()),
        "hook_chars_by_name": hook_chars,
        "hook_errors": [h for h in hooks if h.get("exit_code") not in (0, None)],
        "models": sorted(model_usage.keys()),
        "five_hour": window("five_hour", "utilization"),
        "seven_day": window("seven_day", "utilization"),
        "reset_5h": window("five_hour", "resetsAt"),
        "reset_7d": window("seven_day", "resetsAt"),
        "rate_status": rate.get("status"),
        "init": {
            "tools": len(items(init.get("tools"))),
            "skills": len(items(init.get("skills"))),
            "plugins": len(items(init.get("plugins"))),
            "agents": len(items(init.get("agents"))),
            "mcp_servers": [
                s.get("name")
                for s in items(init.get("mcp_servers"))
                if isinstance(s, dict)
            ],
            "model": init.get("model"),
        },
        "bad_lines": bad_lines,
        "fault": fault,
    }


def bash_commands(metrics: dict) -> list:
    """Give the shell commands that the session started (main session and subagents)."""
    return [
        str(t["input"].get("command") or "")
        for t in metrics["tools"]
        if t["name"] == "Bash"
    ]


SKILL_PATH = re.compile(r"/([^/]+)/SKILL\.md$")


def skills_loaded(metrics: dict) -> list:
    """Give the names of the skills that the session loaded, in order.

    A session loads a skill with the Skill tool, or it reads the SKILL.md file of the skill.
    A tool call that gave an error is not a load.
    """
    names = []
    for t in metrics["tools"]:
        name = None
        if t.get("is_error"):
            continue
        if t["name"] == "Skill":
            name = str(t["input"].get("skill") or "").split(":")[-1]
        elif t["name"] == "Read":
            m = SKILL_PATH.search(str(t["input"].get("file_path") or ""))
            if m:
                name = m.group(1)
        elif t["name"] == "Bash":
            m = re.search(
                r"/([A-Za-z0-9_.-]+)/SKILL\.md", str(t["input"].get("command") or "")
            )
            if m:
                name = m.group(1)
        if name and name not in names:
            names.append(name)
    return names
