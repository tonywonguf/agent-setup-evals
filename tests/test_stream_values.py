"""Tests for the exact values that the reader of the session stream gives."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import stream
from tests.test_stream import assistant


def hook(name=None, event=None, exit_code=0, **kw):
    ev = {"type": "system", "subtype": "hook_response", "exit_code": exit_code, **kw}
    if name is not None:
        ev["hook_name"] = name
    if event is not None:
        ev["hook_event"] = event
    return ev


FULL = [
    {"type": "system", "subtype": "init", "tools": ["Bash", "Read"], "model": "m"},
    # A second init line does not replace the first line.
    {"type": "system", "subtype": "init", "tools": ["Bash"], "model": "other"},
    hook("Start:a", "SessionStart", output="x" * 120),
    hook("Start:a", "SessionStart", stdout="y" * 30, exit_code=None),
    hook("Stop:b", "Stop", output="z" * 7, exit_code=2),
    hook(exit_code=1),
    assistant(
        "a1",
        1000,
        [
            {"type": "thinking", "thinking": "plan"},
            {
                "type": "tool_use",
                "id": "t1",
                "name": "Bash",
                "input": {"command": "ls"},
            },
            {"type": "tool_use", "id": "t2", "name": "Task", "input": {}},
        ],
    ),
    # The message of a subagent: its text is not a text of the main session.
    assistant("s1", 300, [{"type": "text", "text": "text of the subagent"}], "t2"),
    {
        "type": "user",
        "message": {
            "content": [
                "a plain string",
                {"type": "text", "text": "a note"},
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": "a.txt",
                    "is_error": True,
                },
            ]
        },
    },
    {"type": "system", "subtype": "compact_boundary"},
    assistant("a2", 500, [{"type": "text", "text": "first text"}]),
    assistant("a3", 800, [{"type": "text", "text": "last text"}]),
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 6,
        "duration_ms": 123456,
        "duration_api_ms": 98765,
        "total_cost_usd": 0.25,
        "usage": {
            "input_tokens": 77,
            "output_tokens": 30,
            "cache_read_input_tokens": 5000,
            "cache_creation_input_tokens": 300,
        },
        "modelUsage": {
            "m": {"outputTokens": 30},
            "small": {"outputTokens": 12},
            "idle": {"outputTokens": 0},
        },
        "permission_denials": [{"tool_name": "Bash"}],
    },
]


class Values(unittest.TestCase):
    def parse(self, events, tail="") -> dict:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f = Path(tmp.name) / "out.jsonl"
        f.write_text("\n".join(json.dumps(e) for e in events) + "\n" + tail)
        return stream.parse(f)

    def test_the_numbers_of_the_result_line(self):
        m = self.parse(FULL)
        want = {
            "ok": True,
            "ended": "success",
            "turns": 6,
            "wall_s": 123.5,
            "api_s": 98.8,
            "cost_usd": 0.25,
            "in_tok": 77,
            "out_tok": 42,
            "cache_read": 5000,
            "cache_write": 300,
            "denials": 1,
            "models": ["idle", "m", "small"],
        }
        self.assertEqual({k: m[k] for k in want}, want)

    def test_the_calls_and_the_context_drop_after_a_compaction(self):
        m = self.parse(FULL)
        self.assertEqual((m["calls"], m["sub_calls"]), (3, 1))
        self.assertEqual((m["first_ctx"], m["max_ctx"]), (1000, 1000))
        # Only the call directly after the compaction is a drop.
        self.assertEqual((m["compactions"], m["ctx_drops"]), (1, 1))

    def test_the_texts_come_only_from_the_main_session(self):
        m = self.parse(FULL)
        self.assertEqual(m["texts"], ["first text", "last text"])
        # The result line has no text, thus the last text is the last message.
        self.assertEqual(m["final"], "last text")

    def test_the_tools_and_their_results(self):
        m = self.parse(FULL)
        got = [(t["name"], t["main"], t["is_error"], t["result"]) for t in m["tools"]]
        # The tool with no result line is not an error.
        self.assertEqual(
            got, [("Bash", True, True, "a.txt"), ("Task", True, False, "")]
        )
        self.assertEqual(m["tool_count"], 2)

    def test_the_hooks(self):
        m = self.parse(FULL)
        self.assertEqual(
            m["hook_chars_by_name"],
            {"SessionStart:Start:a": 150, "Stop:Stop:b": 7, ":": 0},
        )
        self.assertEqual(m["hook_chars"], 157)
        # An exit code of 0 and a hook with no exit code are not errors.
        self.assertEqual([h["exit_code"] for h in m["hook_errors"]], [2, 1])

    def test_the_first_init_line_counts(self):
        m = self.parse(FULL)
        self.assertEqual((m["init"]["tools"], m["init"]["model"]), (2, "m"))

    def test_a_stream_with_no_events(self):
        m = self.parse([])
        want = {
            "ok": False,
            "ended": "no_result",
            "final": "",
            "service_text": "",
            "turns": 0,
            "calls": 0,
            "wall_s": 0.0,
            "api_s": 0.0,
            "cost_usd": 0.0,
            "in_tok": 0,
            "out_tok": 0,
            "cache_read": 0,
            "cache_write": 0,
            "first_ctx": 0,
            "max_ctx": 0,
            "ctx_drops": 0,
            "norm_in": 0,
            "norm_tok": 0,
            "hook_chars": 0,
            "hook_errors": [],
            "bad_lines": 0,
            "fault": "",
        }
        self.assertEqual({k: m[k] for k in want}, want)

    def test_each_bad_line_counts_one_time(self):
        m = self.parse(FULL, tail='{"type": "assistant", cut\n{also bad\nno brace\n')
        self.assertEqual(m["bad_lines"], 2)

    def test_the_output_tokens_come_from_the_result_if_no_model_has_a_number(self):
        result = {
            "type": "result",
            "subtype": "success",
            "usage": {"output_tokens": 30},
        }
        self.assertEqual(self.parse([result])["out_tok"], 30)
        result["modelUsage"] = {"m": {"outputTokens": None}}
        self.assertEqual(self.parse([result])["out_tok"], 30)

    def test_a_result_with_an_error_is_not_ok(self):
        for result in (
            {"type": "result", "subtype": "success", "is_error": True},
            {"type": "result", "subtype": "error_max_turns", "is_error": False},
        ):
            m = self.parse([result])
            self.assertFalse(m["ok"], result)
            self.assertEqual(m["ended"], result["subtype"])

    def test_the_text_of_the_result_line_is_the_last_message(self):
        result = {"type": "result", "subtype": "success", "result": "the result text"}
        m = self.parse([*FULL[:-1], result])
        self.assertEqual((m["final"], m["service_text"]), ("the result text",) * 2)

    def test_the_text_of_the_service_has_no_words_of_the_model(self):
        own = {
            "type": "assistant",
            "message": {
                "id": "s",
                "model": "<synthetic>",
                "content": [{"type": "text", "text": "own message"}],
            },
        }
        result = {"type": "result", "subtype": "error", "errors": ["one", 2]}
        m = self.parse([*FULL[:-1], own, result])
        self.assertEqual(m["service_text"], "own message\n['one', 2]")


class Malformed(unittest.TestCase):
    """A session can write each value into its stream. The reader gives a fault, no error."""

    parse = Values.parse

    def fault(self, event, **changes) -> dict:
        m = self.parse([*FULL, {**event, **changes}])
        empty = self.parse([])
        self.assertEqual({**m, "fault": ""}, empty)
        return m["fault"]

    def test_each_value_with_an_incorrect_type_is_a_fault(self):
        call = assistant("a9", 5, [{"type": "text", "text": "x"}])
        result = next(e for e in FULL if e["type"] == "result")
        limit = {"type": "rate_limit_event"}
        window = {"unifiedWindows": {"five_hour": {"utilization": "9"}}}
        reset = {"unifiedWindows": {"seven_day": {"resetsAt": [9]}}}
        hook_line = {"type": "system", "subtype": "hook_response"}
        cases = [
            (call, {"message": 5}),
            (call, {"message": {"id": [], "content": []}}),
            (call, {"message": {"id": "z", "usage": 5}}),
            (call, {"message": {"id": "z", "usage": {"input_tokens": "5"}}}),
            (call, {"message": {"id": "z", "content": 5}}),
            (call, {"message": {"id": "z", "content": [5]}}),
            (call, {"message": {"content": [{"type": "text", "text": 5}]}}),
            (call, {"message": {"content": [{"type": "tool_use", "name": [1]}]}}),
            (call, {"parent_tool_use_id": [1]}),
            ({"type": "user"}, {"message": "x"}),
            ({"type": "user"}, {"message": {"content": 5}}),
            (hook_line, {"output": 5}),
            (hook_line, {"hook_name": [5]}),
            (hook_line, {"hook_event": 5}),
            ({"type": "system"}, {"subtype": 5}),
            (limit, {"rate_limit_info": 5}),
            (limit, {"rate_limit_info": {"unifiedWindows": 5}}),
            (limit, {"rate_limit_info": window}),
            (limit, {"rate_limit_info": reset}),
            (result, {"result": {"a": 1}}),
            (result, {"subtype": 5}),
            (result, {"num_turns": "9"}),
            (result, {"duration_ms": float("inf")}),
            (result, {"duration_api_ms": "9"}),
            (result, {"total_cost_usd": float("nan")}),
            (result, {"usage": 5}),
            (result, {"usage": {"cache_read_input_tokens": 10**400}}),
            (result, {"modelUsage": 5}),
            (result, {"modelUsage": {"m": 5}}),
            (result, {"modelUsage": {"m": {"outputTokens": "5"}}}),
            (result, {"permission_denials": 5}),
        ]
        for event, changes in cases:
            with self.subTest(type=event["type"], changes=str(changes)[:80]):
                self.assertRegex(
                    self.fault(event, **changes),
                    r"^the stream has a malformed value \(\w+Error\)$",
                )

    def test_an_error_does_not_show_words_of_the_session(self):
        fault = self.fault({"type": "result", "num_turns": {"usage limit": 1}})
        self.assertEqual(fault, "the stream has a malformed value (TypeError)")

    def test_a_first_line_with_an_incorrect_type_is_a_fault(self):
        for key in ("tools", "skills", "plugins", "agents", "mcp_servers"):
            with self.subTest(key=key):
                m = self.parse([{"type": "system", "subtype": "init", key: 5}])
                self.assertTrue(m["fault"])

    def test_a_tool_input_of_the_model_is_not_a_fault(self):
        # The model itself can give an incorrect input. The tool then gives an error.
        def use(name, value):
            block = {"type": "tool_use", "id": "t", "name": name, "input": value}
            return assistant("b", 5, [block])

        m = self.parse([use("Bash", "x"), use("Bash", {"command": ["ls"]})])
        self.assertEqual(m["fault"], "")
        self.assertEqual(stream.bash_commands(m), ["", "['ls']"])
        self.assertEqual(stream.skills_loaded(m), [])

    def test_a_line_with_too_many_levels_is_a_bad_line(self):
        m = self.parse(FULL, tail='{"a":' * 5000 + "1" + "}" * 5000)
        self.assertEqual((m["bad_lines"], m["fault"], m["ok"]), (1, "", True))

    def test_a_stream_that_is_too_large_is_a_fault(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f = Path(tmp.name) / "out.jsonl"
        text = json.dumps(FULL[-1])
        f.write_text(text)
        with mock.patch.object(stream, "MAX_STREAM", len(text)):
            self.assertEqual(stream.parse(f)["fault"], "")
            f.write_text(text + "\n")
            self.assertEqual(
                stream.parse(f)["fault"], f"the stream has more than {len(text)} bytes"
            )


class Weights(unittest.TestCase):
    def test_two_calls_of_the_same_size_are_not_a_drop(self):
        # Call 1: 1000 new tokens. Call 2: the same 1000 tokens again.
        self.assertEqual(stream.normalized([1000, 1000]), (1.25 * 1000 + 0.1 * 1000, 0))

    def test_a_smaller_call_is_a_drop(self):
        # Call 2 starts a new context: 400 of its tokens are the start context again.
        total, drops = stream.normalized([1000, 400])
        self.assertEqual((total, drops), (1.25 * 1000 + 0.1 * 400, 1))

    def test_a_call_after_a_compaction_is_a_drop(self):
        # Call 2 is larger, but it comes after a compaction. Only the start context
        # (1000 tokens) is there again, and 500 tokens are new.
        total, drops = stream.normalized([1000, 1500], {1})
        self.assertEqual((total, drops), (1.25 * 1000 + 0.1 * 1000 + 1.25 * 500, 1))


class SkillNames(unittest.TestCase):
    def test_each_way_to_load_a_skill(self):
        tools = [
            {"name": "Skill", "input": {"skill": "plugin:simple-english"}},
            {"name": "Skill", "input": {"skill": "simple-english"}},
            {"name": "Read", "input": {"file_path": "/x/skills/openspec/SKILL.md"}},
            {"name": "Read", "input": {"file_path": "/x/skills/openspec/notes.md"}},
            {
                "name": "Bash",
                "input": {"command": "cat /x/skills/pdf-tools/SKILL.md | head"},
            },
            {"name": "Bash", "input": {"command": "ls"}},
            {"name": "Bash", "input": {}},
            {"name": "Grep", "input": {"command": "cat /x/skills/not-bash/SKILL.md"}},
            {"name": "Skill", "input": {}},
        ]
        self.assertEqual(
            stream.skills_loaded({"tools": tools}),
            ["simple-english", "openspec", "pdf-tools"],
        )

    def test_the_shell_commands(self):
        tools = [
            {"name": "Bash", "input": {"command": "ls"}},
            {"name": "Read", "input": {"file_path": "/a"}},
            {"name": "Bash", "input": {}},
        ]
        self.assertEqual(stream.bash_commands({"tools": tools}), ["ls", ""])


if __name__ == "__main__":
    unittest.main()
