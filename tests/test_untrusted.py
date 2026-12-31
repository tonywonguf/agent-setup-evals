"""Tests for the reader of values that a session can write."""

import json
import unittest

from setup_bench import untrusted


def nested(levels: int) -> str:
    return "[" * levels + "]" * levels


class Loads(unittest.TestCase):
    def test_usual_values_do_not_change(self):
        for value in (5, None, "ä \U0001f600", {"a": [1, {"b": None}]}, [], {}):
            with self.subTest(value=value):
                self.assertEqual(untrusted.loads(json.dumps(value)), value)
        self.assertEqual(untrusted.loads(b'{"a": 1}'), {"a": 1})

    def test_a_value_with_too_many_levels_is_a_value_error(self):
        # The encoder of JSON must accept each value that the reader accepts.
        json.dumps(untrusted.loads(nested(untrusted.MAX_DEPTH)), indent=1)
        for levels in (untrusted.MAX_DEPTH + 1, 5000, 1_000_000):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                untrusted.loads(nested(levels))
        inner = '{"a":' * 200 + "1" + "}" * 200
        self.assertRaises(ValueError, untrusted.loads, inner)

    def test_half_of_a_surrogate_pair_can_go_to_a_file(self):
        value = untrusted.loads('{"a\\ud800": ["x\\udfff", "\\ud83d\\ude00"]}')
        self.assertEqual(value, {"a?": ["x?", "\U0001f600"]})

    def test_text_that_is_not_json_is_a_value_error(self):
        self.assertRaises(ValueError, untrusted.loads, "{")


class Types(unittest.TestCase):
    def test_no_value_gives_an_empty_value(self):
        for reader, empty in (
            (untrusted.text, ""),
            (untrusted.record, {}),
            (untrusted.items, []),
            (untrusted.number, 0),
        ):
            self.assertEqual(reader(None), empty)
            self.assertIs(type(reader(None)), type(empty))

    def test_a_correct_value_stays(self):
        self.assertEqual(untrusted.text("a"), "a")
        self.assertEqual(untrusted.record({"a": 1}), {"a": 1})
        self.assertEqual(untrusted.items([1]), [1])
        self.assertEqual((untrusted.number(3), untrusted.number(0.5)), (3, 0.5))

    def test_a_different_type_is_an_error(self):
        for reader, values in (
            (untrusted.text, (5, ["a"], {"a": 1}, True)),
            (untrusted.record, (5, "a", ["a"])),
            (untrusted.items, (5, "a", {"a": 1})),
            (untrusted.number, ("5", [5], {"a": 5}, True)),
        ):
            for value in values:
                with self.subTest(reader=reader.__name__, value=value):
                    self.assertRaises(TypeError, reader, value)
        for value in ("Infinity", "-Infinity", "NaN"):
            with self.subTest(value=value):
                self.assertRaises(ValueError, untrusted.number, json.loads(value))
