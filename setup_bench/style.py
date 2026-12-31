"""Count the places where a text breaks the writing rules of the setup.

The setup has two rule sets (the simple-english skill):
- Reply rules, for each chat reply: no em-dashes, no bold text, no contractions, no openers
  or closers.
- Document rules (Strict mode), for each document that a session writes.

The patterns for a document are a fixed copy of the list in the script `slop-check.py` of the
simple-english skill (idea and part of the word list: Illyism/seo-skills, MIT). The copy is
fixed so that a change of the skill does not change the measure of the benchmark.
Zero hits is necessary for a good text. It is not sufficient.
"""

import argparse
import hashlib
import re

DASH = ("em or en dash", r"[–—]|(?<=\w) -- (?=\w)")
BOLD = ("bold", r"\*\*[^*\n]+\*\*")
CONTRACTION = (
    "contraction",
    r"\b\w+(n't|'re|'ve|'ll|'d|'m)\b|\b(it|that|there|what|here|let)'s\b",
)
RESIDUE = (
    "opener or closer",
    r"\b(i hope this helps|great question|certainly!|let me know if|feel free to)\b",
)
REPLY_RULES = [DASH, BOLD, CONTRACTION, RESIDUE]
DOC_RULES = [
    DASH,
    ("curly quote", r"[“”‘’]"),
    ("semicolon", r";"),
    CONTRACTION,
    ("present perfect", r"\b(has|have) been\b"),
    BOLD,
    (
        "'-ing' after a comma",
        r", (making|allowing|enabling|ensuring|providing|leading|resulting|giving|letting)\b",
    ),
    (
        "not X but Y",
        r"\bnot (just|only|merely) [^.]{1,60}?\bbut\b|\b(it'?s|it is) not (just|only|merely)? ?[^.,;]{1,40}[,;] (it'?s|it is)\b|\bit is not [^.,]{1,40}, it is\b|\bisn't [^.,]{1,40}, it's\b",
    ),
    (
        "staged run-up",
        r"\b(let'?s (dive|explore|break)|here'?s (the thing|what you need)|the thing is|without further ado|real talk|let'?s be honest)\b",
    ),
    (
        "arguing with no one",
        r"\b(don'?t get me wrong|to be clear|this is not to say|one might be tempted|a tempting approach)\b",
    ),
    (
        "about the document",
        r"\b(in this (article|guide|post|document|section)|as (we have seen|mentioned (above|earlier))|in conclusion|in summary)\b",
    ),
    (
        "borrowed authority",
        r"\b(experts (believe|say|agree|argue|warn)|observers have (cited|noted)|studies show|industry reports|many teams find|it is widely (known|accepted))\b",
    ),
    RESIDUE,
    (
        "knowledge disclaimer",
        r"\b(as of my (last|knowledge)|up to my last|not widely (documented|known|disclosed)|based on available information|i (don'?t|do not) have access to real-time)\b",
    ),
    (
        "slop word",
        r"\b(delve\w*|leverag\w*|utiliz\w*|seamless\w*|robust|powerful|comprehensive|crucial|pivotal|vibrant|tapestry|testament|showcas\w*|facilitat\w*|streamlin\w*|game-changing|cutting-edge|groundbreaking|world-class|blazingly|effortless\w*|simply|underscores? (the|how|that|its|our|their)|in order to|due to the fact that|prior to|it is worth noting|moreover|furthermore|additionally)\b",
    ),
    (
        "check or verify",
        r"\b(verify|verifies|verified|confirm|confirms|ensure|ensures|validate)\b",
    ),
    (
        "modal",
        r"(?-i:\b(should|would|may|might|could)\b|(?:^|[.!?]\s+)(Should|Would|May|Might|Could)\b(?!\s+\d))",
    ),
]

FENCE = re.compile(r"^\s*(```|~~~)")
STRIP = re.compile(r"`[^`\n]*`|\"[^\"\n]*\"|\]\([^)]*\)|https?://\S+|<[^>\n]+>")
_COMPILED: dict = {}


def _rules(rules: list) -> list:
    key = id(rules)
    if key not in _COMPILED:
        _COMPILED[key] = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in rules]
    return _COMPILED[key]


def hits(text: str, rules: list, *, each: bool = False) -> dict:
    """Give {rule: count}. Code blocks, code spans and quotes do not count.

    The count is the number of lines with a hit. With `each`, the count is the number of
    hits, so that it does not change when the same text has its line ends at other places.
    """
    out: dict = {}
    fence = False
    for line in (text or "").splitlines():
        if FENCE.match(line):
            fence = not fence
            continue
        if fence:
            continue
        clean = STRIP.sub(" ", line)
        for name, rx in _rules(rules):
            n = (
                sum(1 for _ in rx.finditer(clean))
                if each
                else int(bool(rx.search(clean)))
            )
            if n:
                out[name] = out.get(name, 0) + n
    return out


def reply_hits(text: str) -> dict:
    """Count each break of the reply rules in a chat reply."""
    return hits(text, REPLY_RULES, each=True)


def doc_hits(text: str) -> dict:
    """Count the lines of a document that break a document rule (as the script of the skill)."""
    return hits(text, DOC_RULES)


def rules_hash() -> str:
    """Give a short hash of the document rules. A check result names the rules that made it."""
    return hashlib.sha256(repr(DOC_RULES).encode()).hexdigest()[:8]


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z][A-Za-z'-]*", text or ""))


def describe(found: dict) -> str:
    return ", ".join(f"{name} x{n}" for name, n in sorted(found.items())) or "no hits"


def summarize(records: list) -> dict:
    """Give for each arm the mean number of hits in a reply and in a document."""
    out: dict = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        arm = out.setdefault(
            r["arm"],
            {"replies": 0, "reply_hits": 0, "docs": 0, "doc_hits": 0, "rules": {}},
        )
        final = (r.get("metrics") or {}).get("final") or ""
        if final:
            found = reply_hits(final)
            arm["replies"] += 1
            arm["reply_hits"] += sum(found.values())
            for name, n in found.items():
                arm["rules"][name] = arm["rules"].get(name, 0) + n
        for c in r.get("checks") or []:
            m = re.match(r"hits=(\d+) ", c.get("detail") or "")
            if c.get("type") == "doc_style" and m:
                arm["docs"] += 1
                arm["doc_hits"] += int(m.group(1))
    for arm in out.values():
        arm["reply_mean"] = (
            arm["reply_hits"] / arm["replies"] if arm["replies"] else 0.0
        )
        arm["doc_mean"] = arm["doc_hits"] / arm["docs"] if arm["docs"] else 0.0
    return out


def cmd_style(a: argparse.Namespace) -> int:
    # The runner imports the checks, and the checks import this module.
    from . import runner

    records = []
    for name in [x for x in a.exp.split(",") if x]:
        records += runner.load_results(runner.exp_dir(name))
    summary = summarize(records)
    print(
        "| arm | replies | hits for each reply | documents | hits for each document |"
    )
    print("|---|---|---|---|---|")
    for arm, s in sorted(summary.items()):
        print(
            f"| {arm} | {s['replies']} | {s['reply_mean']:.3f} | {s['docs']} | {s['doc_mean']:.2f} |"
        )
    for arm, s in sorted(summary.items()):
        if s["rules"]:
            print(f"{arm}: {describe(s['rules'])}")
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser(
        "style", help="count the breaks of the writing rules in replies and documents"
    )
    s.add_argument("--exp", required=True, help="one or more experiments, with commas")
    s.set_defaults(fn=cmd_style)
