"""Read the values that a session can write: its logs and its output stream.

A session controls these files. A value can have each type, each depth and each size. The
functions of this module give a value with the correct type, or they raise an error that
the caller catches. Thus one session cannot stop the full job.
"""

import json
import math

# The usual data of a session has much fewer levels. The JSON encoder stops at some hundred.
MAX_DEPTH = 100


def loads(line: str | bytes) -> object:
    """Read one JSON value. A value that is not usable is a ValueError.

    Half of a surrogate pair is correct in JSON, but no file can have it. It becomes "?".
    """
    try:
        value = json.loads(line)
    except RecursionError as e:
        raise ValueError("the value has too many levels") from e
    level = [value]
    for _ in range(MAX_DEPTH):
        level = [
            child
            for item in level
            if isinstance(item, (dict, list))
            for child in (item.values() if isinstance(item, dict) else item)
        ]
        if not level:
            break
    else:
        raise ValueError("the value has too many levels")
    text = json.dumps(value, ensure_ascii=False)
    clean = text.encode(errors="replace").decode()
    return value if clean == text else json.loads(clean)


def _of_type(value: object, kind: type) -> object:
    """Give the value, or an empty value of the type `kind` if there is no value."""
    value = value or kind()
    if not isinstance(value, kind):
        raise TypeError(f"{type(value).__name__} is not {kind.__name__}")
    return value


def text(value: object) -> str:
    return _of_type(value, str)


def record(value: object) -> dict:
    return _of_type(value, dict)


def items(value: object) -> list:
    return _of_type(value, list)


def number(value: object) -> int | float:
    """Give a number, or 0 if there is no value. JSON of Python can also have NaN."""
    value = value or 0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{type(value).__name__} is not a number")
    if not math.isfinite(value):
        raise ValueError("the number is not finite")
    return value
