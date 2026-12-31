"""Tests for the reader of the session stream."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from setup_bench import stream


def assistant(mid, prompt, content, parent=None):
    return {
        "type": "assistant",
        "parent_tool_use_id": parent,
        "message": {
            "id": mid,
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": prompt - 10,
                "cache_creation_input_tokens": 0,
            },
            "content": content,
        },
    }


EVENTS = [
    {"type": "system", "subtype": "init", "tools": ["Bash", "Read"], "model": "m"},
    {
        "type": "system",
        "subtype": "hook_response",
        "hook_name": "SessionStart:startup",
        "hook_event": "SessionStart",
        "output": "x" * 120,
        "exit_code": 0,
    },
    assistant(
        "a1",
        1000,
        [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}],
    ),
    # The same message can occur two times in a stream. It is one model call.
    assistant("a1", 1000, []),
    {
        "type": "user",
        "message": {
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"}
            ]
        },
    },
    assistant("a2", 1400, [{"type": "text", "text": "ANSWER: a.txt"}]),
    {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": "allowed",
            "unifiedWindows": {
                "five_hour": {"utilization": 0.5, "resetsAt": 111},
                "seven_day": {"utilization": 0.25, "resetsAt": 222},
            },
        },
    },
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "ANSWER: a.txt",
        "num_turns": 2,
        "duration_ms": 4200,
        "usage": {"output_tokens": 30},
        "modelUsage": {"m": {"outputTokens": 30}},
    },
]


class Parse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.text = "\n".join(json.dumps(e) for e in EVENTS) + "\nnot json\n"
        self.file = Path(self.tmp.name) / "out.jsonl"
        self.file.write_text(self.text)

    def test_metrics(self):
        m = stream.parse(self.file)
        self.assertTrue(m["ok"])
        self.assertEqual(m["calls"], 2)
        self.assertEqual(m["first_ctx"], 1000)
        self.assertEqual(m["max_ctx"], 1400)
        # Call 1: 1000 new tokens. Call 2: 1000 tokens again and 400 new tokens.
        self.assertEqual(m["norm_in"], round(1.25 * 1000 + 0.1 * 1000 + 1.25 * 400))
        self.assertEqual(m["norm_tok"], m["norm_in"] + 5 * 30)
        self.assertEqual(m["turns"], 2)
        self.assertEqual(m["wall_s"], 4.2)
        self.assertEqual(m["final"], "ANSWER: a.txt")
        self.assertEqual(m["five_hour"], 0.5)
        self.assertEqual(m["seven_day"], 0.25)
        self.assertEqual(m["hook_chars"], 120)
        self.assertEqual(stream.bash_commands(m), ["ls"])
        self.assertEqual(m["tools"][0]["result"], "a.txt")

    def test_a_gzip_file_gives_the_same_metrics(self):
        packed = Path(self.tmp.name) / "r0.jsonl.gz"
        with gzip.open(packed, "wt") as f:
            f.write(self.text)
        self.assertEqual(stream.parse(packed), stream.parse(self.file))

    def test_no_result_line(self):
        self.file.write_text(json.dumps(EVENTS[2]) + "\n")
        m = stream.parse(self.file)
        self.assertFalse(m["ok"])
        self.assertEqual(m["ended"], "no_result")


def call(mid, usage, parent=None, content=None):
    return {
        "type": "assistant",
        "parent_tool_use_id": parent,
        "message": {"id": mid, "usage": usage, "content": content or []},
    }


class CacheIndependence(unittest.TestCase):
    """The token measure must not change with the state of the prompt cache."""

    def parse(self, events):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "out.jsonl"
            f.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n"
            )
            return stream.parse(f)

    def test_a_subagent_costs_the_same_with_each_cache_state(self):
        values = set()
        for key in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            m = self.parse(
                [
                    call("a1", {"input_tokens": 100}),
                    call("s1", {key: 1000}, parent="toolu_1"),
                ]
            )
            values.add(m["norm_in"])
        self.assertEqual(values, {round(1.25 * 100 + 1.25 * 1000)})

    def test_each_subagent_is_a_session_of_its_own(self):
        m = self.parse(
            [
                call("a1", {"input_tokens": 100}),
                call("s1", {"input_tokens": 1000}, parent="toolu_1"),
                call("s2", {"input_tokens": 1200}, parent="toolu_1"),
                call("s3", {"input_tokens": 1000}, parent="toolu_2"),
            ]
        )
        expected = 1.25 * 100 + 1.25 * 1000 + (0.1 * 1000 + 1.25 * 200) + 1.25 * 1000
        self.assertEqual(m["norm_in"], round(expected))
        self.assertEqual(m["sub_calls"], 3)
        self.assertEqual(m["calls"], 1)

    def test_a_smaller_prompt_is_a_new_context(self):
        total, drops = stream.normalized([1000, 5000, 3000])
        # The third call keeps only the 1000 tokens of the first prompt.
        self.assertEqual(drops, 1)
        self.assertAlmostEqual(
            total,
            1.25 * 1000 + (0.1 * 1000 + 1.25 * 4000) + (0.1 * 1000 + 1.25 * 2000),
        )

    def test_a_compaction_is_a_new_context(self):
        m = self.parse(
            [
                call("a1", {"input_tokens": 1000}),
                call("a2", {"input_tokens": 9000}),
                {"type": "system", "subtype": "compact_boundary"},
                call("a3", {"input_tokens": 10000}),
            ]
        )
        self.assertEqual(m["compactions"], 1)
        self.assertEqual(m["ctx_drops"], 1)
        expected = 1.25 * 1000 + (0.1 * 1000 + 1.25 * 8000) + (0.1 * 1000 + 1.25 * 9000)
        self.assertEqual(m["norm_in"], round(expected))

    def test_a_line_separator_in_a_text_does_not_cut_the_record(self):
        for sep in (" ", " ", "\x85"):
            text = f"one{sep}two"
            m = self.parse(
                [
                    call(
                        "a1",
                        {"input_tokens": 500},
                        content=[{"type": "text", "text": text}],
                    )
                ]
            )
            self.assertEqual(m["calls"], 1, repr(sep))
            self.assertEqual(m["first_ctx"], 500)
            self.assertEqual(m["bad_lines"], 0)
            self.assertEqual(m["texts"], [text])


class Skills(unittest.TestCase):
    def test_a_failed_tool_call_is_not_a_load(self):
        tools = [
            {"name": "Skill", "input": {"skill": "simple-english"}, "is_error": True},
            {
                "name": "Read",
                "input": {"file_path": "/x/skills/openspec/SKILL.md"},
                "is_error": False,
            },
            {
                "name": "Bash",
                "input": {"command": "cat /x/skills/gone/SKILL.md"},
                "is_error": True,
            },
        ]
        self.assertEqual(stream.skills_loaded({"tools": tools}), ["openspec"])


class ResultLine(unittest.TestCase):
    def test_key_order_does_not_change_the_result(self):
        self.assertTrue(stream.is_result_line(b'{"duration_ms":5,"type":"result"}'))
        self.assertTrue(stream.is_result_line(b'{"type":"result","subtype":"success"}'))

    def test_a_line_that_is_not_an_object_or_has_too_many_levels(self):
        inner = b'{"type":"result"}'
        self.assertIs(stream.is_result_line(b"[" + inner + b"]"), False)
        deep = b"[" * 100_000 + inner + b"]" * 100_000
        self.assertIs(stream.is_result_line(deep), False)

    def test_other_lines(self):
        self.assertFalse(stream.is_result_line(b'{"type":"assistant"}'))
        # The text of a message can contain the words of a result line.
        inner = json.dumps(
            {"type": "user", "message": {"content": '{"type":"result"}'}}
        )
        self.assertFalse(stream.is_result_line(inner.encode()))
        self.assertFalse(stream.is_result_line(b'{"type":"result"'))


if __name__ == "__main__":
    unittest.main()
