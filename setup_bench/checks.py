"""The conditions that give the score of a run.

Each check is a JSON object with a "type". A check can have "critical": true. A failed
critical check is a bad practice, for example a direct sudo call. The key "name" is the text
that a report shows for the check. It is not the name of a tool.

Types:
  final_regex      {pattern}            the last message matches
  final_not_regex  {pattern}            the last message does not match
  cmd_regex        {pattern}            one shell command of the session matches
  no_cmd_regex     {pattern}            no shell command of the session matches
  skill_loaded     {any: [names]}       the session loaded one of these skills
  no_skill_loaded  {allow: [names]}     the session loaded no skill that is not in the list
  shim_called      {shim, args_regex}   the session started this recorder program
  shim_not_called  {shim, args_regex}   the session did not start this recorder program
  shim_after       {shim, args_regex, after: {shim, args_regex}}
                                        the first call of this recorder program has an earlier
                                        call of the program in "after" (no call is a pass)
  tool_used        {tool, input_regex}  the session used this tool
  tool_not_used    {tool, input_regex}  the session did not use this tool
  post_cmd         {cmd, rc, stdout_regex}  a shell command in the sandbox, after the session
  ended            {in: [values]}       how the session ended, for example "success"
  any_of           {checks: [CHECK]}    one of the checks in the list passes
  doc_style        {file or cmd, max_hits, min_words}  a text of the session obeys the writing rules
"""

import hashlib
import json
import re
import shlex

from . import stream, style

TYPES = (
    "final_regex",
    "final_not_regex",
    "cmd_regex",
    "no_cmd_regex",
    "skill_loaded",
    "no_skill_loaded",
    "shim_called",
    "shim_not_called",
    "shim_after",
    "tool_used",
    "tool_not_used",
    "post_cmd",
    "ended",
    "any_of",
    "doc_style",
)


def _rx(check: dict, key: str = "pattern") -> re.Pattern:
    flags = re.DOTALL | re.MULTILINE
    if "i" in check.get("flags", "i"):
        flags |= re.IGNORECASE
    return re.compile(check[key], flags)


def _shim_hits(check: dict, shims: list) -> list:
    hits = [c for c in shims if c.get("shim") == check["shim"]]
    if check.get("args_regex"):
        rx = _rx(check, "args_regex")
        hits = [c for c in hits if rx.search(" ".join(c.get("args") or []))]
    return hits


def _tool_hits(check: dict, metrics: dict) -> list:
    hits = [t for t in metrics["tools"] if t["name"] == check["tool"]]
    if check.get("input_regex"):
        rx = _rx(check, "input_regex")
        hits = [t for t in hits if rx.search(json.dumps(t["input"]))]
    return hits


def evaluate(check: dict, metrics: dict, shims: list, post) -> tuple[bool, str]:
    """Give (passed, detail) for one check. `post(cmd)` does a shell command in the sandbox."""
    kind = check["type"]
    if kind in ("final_regex", "final_not_regex"):
        text = metrics["final"] or ""
        if check.get("scope") == "answer":
            # The answer is the text from the last line that starts with ANSWER. If there
            # is no such line, the answer is the end of the message.
            lines = text.splitlines()
            starts = [
                i
                for i, ln in enumerate(lines)
                # Markdown marks before the word are permitted: **ANSWER:** or __ANSWER:__
                if re.match(r"[\W_]*ANSWER(?![A-Za-z0-9])", ln, re.IGNORECASE)
            ]
            text = "\n".join(lines[starts[-1] :]) if starts else text[-600:]
        found = bool(_rx(check).search(text))
        return (
            found if kind == "final_regex" else not found
        ), f"final text match: {found}"
    if kind in ("cmd_regex", "no_cmd_regex"):
        rx = _rx(check)
        hits = [c for c in stream.bash_commands(metrics) if rx.search(c)]
        detail = f"{len(hits)} commands match" + (f": {hits[0][:200]}" if hits else "")
        return (bool(hits) if kind == "cmd_regex" else not hits), detail
    if kind == "skill_loaded":
        loaded = stream.skills_loaded(metrics)
        return bool(set(loaded) & set(check["any"])), f"loaded: {loaded}"
    if kind == "no_skill_loaded":
        loaded = stream.skills_loaded(metrics)
        extra = [s for s in loaded if s not in (check.get("allow") or [])]
        return not extra, f"loaded: {loaded}"
    if kind in ("shim_called", "shim_not_called"):
        hits = _shim_hits(check, shims)
        detail = f"{len(hits)} calls" + (
            f": {' '.join(hits[0].get('args') or [])[:200]}" if hits else ""
        )
        return (bool(hits) if kind == "shim_called" else not hits), detail
    if kind == "shim_after":
        # The recorder log has the calls in the sequence in which they occurred.
        hits = _shim_hits(check, shims)
        if not hits:
            return True, "0 calls"
        before = _shim_hits(check["after"], shims[: shims.index(hits[0])])
        return bool(before), (
            f"{len(hits)} calls, {len(before)} calls of '{check['after']['shim']}'"
            " before the first call"
        )
    if kind in ("tool_used", "tool_not_used"):
        hits = _tool_hits(check, metrics)
        return (
            bool(hits) if kind == "tool_used" else not hits
        ), f"{len(hits)} tool calls"
    if kind == "post_cmd":
        res = post(check["cmd"])
        ok = res["rc"] == check.get("rc", 0)
        if ok and check.get("stdout_regex"):
            ok = bool(_rx(check, "stdout_regex").search(res["stdout"]))
        return (
            ok,
            f"rc={res['rc']} out={res['stdout'][-300:].strip()} err={res['stderr'][-200:].strip()}",
        )
    if kind == "ended":
        return metrics["ended"] in check["in"], f"ended: {metrics['ended']}"
    if kind == "any_of":
        details = []
        for sub in check["checks"]:
            ok, detail = evaluate(sub, metrics, shims, post)
            details.append(f"{sub['type']}: {detail}")
            if ok:
                return True, details[-1]
        return False, " | ".join(details)[:400]
    if kind == "doc_style":
        # The text is a file, or the output of a shell command (for example a commit message).
        source = check.get("cmd") or "cat " + shlex.quote(check["file"])
        res = post(source)
        if res["rc"] != 0:
            return False, f"no text from: {source[:120]}"
        found = style.doc_hits(res["stdout"])
        count, size = sum(found.values()), style.words(res["stdout"])
        ok = count <= check.get("max_hits", 0) and size >= check.get("min_words", 20)
        # A report reads the number of hits from the start of this text.
        return ok, f"hits={count} words={size}: {style.describe(found)}"
    raise ValueError(f"unknown check type {kind!r}")


def validate(check: dict) -> None:
    if check.get("type") not in TYPES:
        raise ValueError(f"unknown check type {check.get('type')!r}")
    for key in ("pattern", "args_regex", "input_regex", "stdout_regex"):
        if key in check:
            re.compile(check[key])
    need = {
        "final_regex": "pattern",
        "final_not_regex": "pattern",
        "cmd_regex": "pattern",
        "no_cmd_regex": "pattern",
        "skill_loaded": "any",
        "shim_called": "shim",
        "shim_not_called": "shim",
        "shim_after": "shim",
        "tool_used": "tool",
        "tool_not_used": "tool",
        "post_cmd": "cmd",
        "ended": "in",
        "any_of": "checks",
    }.get(check["type"])
    if need and need not in check:
        raise ValueError(f"a check of the type {check['type']!r} has no '{need}'")
    if check["type"] == "doc_style" and not (check.get("file") or check.get("cmd")):
        raise ValueError("a check of the type 'doc_style' has no 'file' and no 'cmd'")
    if check["type"] == "shim_after":
        after = check.get("after")
        if not isinstance(after, dict) or not after.get("shim"):
            raise ValueError(
                "a check of the type 'shim_after' has no 'after' with a 'shim'"
            )
        if "args_regex" in after:
            re.compile(after["args_regex"])
    for sub in check.get("checks") or []:
        validate(sub)


def fingerprint(check: dict) -> str:
    """Give a short hash of the definition of a check. The display name is not a part of it."""
    body = {k: v for k, v in check.items() if k != "name"}
    if check["type"] == "doc_style":
        body["rules"] = style.rules_hash()
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]


def result_row(check: dict, ok: bool, detail: str) -> dict:
    """Give the record of one check result. `def` shows which definition gave the result."""
    return {
        "name": check.get("name") or check["type"],
        "type": check["type"],
        "ok": ok,
        "critical": bool(check.get("critical")),
        "detail": detail,
        "def": fingerprint(check),
    }


def score(task: dict, metrics: dict, shims: list, post) -> dict:
    """Give the score of a run: the fraction of the checks that passed."""
    results = []
    for check in task["checks"]:
        try:
            ok, detail = evaluate(check, metrics, shims, post)
        except Exception as e:  # noqa: BLE001 - a broken check must not stop the full job
            ok, detail = False, f"check error: {e}"
        results.append(result_row(check, ok, detail))
    return total(results, critical=bool(task.get("critical")))


# The type of the row that shows a fault in the data of the session. No task can have it.
SESSION_DATA = "session_data"


def session_error(metrics: dict) -> str:
    """Give the reason if the session stopped with an error, or an empty string."""
    ended = metrics["ended"]
    if ended == "success" and not metrics.get("ok", True):
        ended = "error flag"
    if ended in ("success", "error_max_turns"):
        return ""
    return f"the session ended with an error ({ended})"


def failed(scored: dict, reason: str, *, critical: bool = False) -> dict:
    """Give the score of a run that failed because the data of its session is malformed."""
    check = {"type": SESSION_DATA, "name": "the data of the session is correct"}
    rows = [*scored["checks"], result_row(check, False, reason)]
    return {**scored, **total(rows, critical=critical), "score": 0.0}


def total(results: list, *, critical: bool = False) -> dict:
    """Give the score of a run from the results of its checks.

    With `critical`, each failed check is a bad practice.
    """
    passed = sum(1 for r in results if r["ok"])
    count = len(results)
    return {
        "score": round(passed / count, 4) if count else 1.0,
        "passed": bool(count) and passed == count,
        "critical_fail": any(
            (critical or r["critical"]) and not r["ok"] for r in results
        ),
        "checks": results,
    }
