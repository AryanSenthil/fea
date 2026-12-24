"""JSON values on the command line: the forms an option takes, and what a shell does to them on the way.

A JSON option takes JSON text, ``@path`` for a file or ``-`` for standard input. The text may use single quotes in
place of double ones, as the help writes it. That form is the one to type in Windows PowerShell 5.1, which removes
double quotes inside an argument: ``--select "{'by': 'id', 'ids': [3]}"`` works there, in cmd and in Git Bash.

Text that lost its quotes is refused, never guessed: ``stripped`` recognises it, and ``working_form`` writes down
what to type instead. Only the standard library is imported here.
"""

import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", re.S)
_WORD = re.compile(r"[A-Za-z_]")
_OPENING, _CLOSING = "{[", "}]"
#: Characters inside a string that some shell changes when the text stands in double quotes.
_UNSAFE = frozenset("'\"$`\\%!")


def loads(text: str | bytes) -> Any:
    """Parse JSON, refusing NaN and infinity (``json`` accepts both, and turns 1e999 into infinity) with ``ValueError``.

    Text that is not JSON is read once more with single quotes taken for double ones.
    """

    def number(literal: str) -> float:
        value = float(literal)
        if not math.isfinite(value):
            raise ValueError(f"{literal} is not a finite number")
        return value

    if isinstance(text, bytes):  # files and pipes: UTF-8, or the UTF-16 that Windows PowerShell writes
        text = text.decode(json.detect_encoding(text))
    try:
        return json.loads(text, parse_float=number, parse_constant=number)
    except json.JSONDecodeError:
        if "'" not in text:
            raise
        try:
            return json.loads(_STRING.sub(_double_quoted, text), parse_float=number, parse_constant=number)
        except json.JSONDecodeError as exc:
            raise ValueError(exc.args[0]) from None  # about the text with double quotes, the one that came closer


def _double_quoted(match: re.Match[str]) -> str:
    text = match[0]
    if text[0] == '"':
        return text
    return '"' + re.sub(r"\\.|\"", lambda m: {"\\'": "'", '"': '\\"'}.get(m[0], m[0]), text[1:-1], flags=re.S) + '"'


def read(text: str) -> tuple[str, str | bytes]:
    """Where a JSON option's value comes from, in words, and its content: the argument, ``@file`` or ``-``.

    Files and pipes are read as bytes: ``loads`` then finds out their encoding, where text mode would decode them with
    the console's code page.
    """
    if text == "-":
        return "standard input", getattr(sys.stdin, "buffer", sys.stdin).read()
    if text.startswith("@"):
        return text[1:], Path(text[1:]).read_bytes()
    if text[:2] in ("'{", "'[") and text.endswith("'"):  # cmd passes the single quotes around an argument on
        text = text[1:-1]
    return "the argument", text


# --------------------------------------------------------------------------- text that a shell took apart


def _depth(text: str) -> int:
    """How many brackets are still open at the end of ``text`` (which holds no quotes)."""
    return sum(text.count(c) for c in _OPENING) - sum(text.count(c) for c in _CLOSING)


def stripped(text: str) -> bool:
    """True when ``text`` is an object or a list whose double quotes are gone."""
    body = text.lstrip().removeprefix("'")  # cmd keeps the single quotes around it
    if not body.startswith(tuple(_OPENING)) or '"' in body or re.search(r"[\[{:,]\s*'", body) or not _WORD.search(body):
        return False
    try:
        loads(body)
    except (ValueError, RecursionError):
        return True
    return False  # words that are JSON: true, false, null, 1e5


def rejoin(tokens: Sequence[str]) -> str:
    """The JSON text whose first piece is ``tokens[0]``: a shell also splits it at the spaces that were in quotes."""
    text = tokens[0]
    for token in tokens[1:]:
        if _depth(text) <= 0:
            break
        text += " " + token
    return text.strip().strip("'")


def _bare(text: str, at: int) -> tuple[Any, int]:
    """Read one value of JSON without quotes at ``text[at]``: every word that is no number, true, false or null is text."""
    while text[at] == " ":
        at += 1
    if text[at] in _OPENING:
        close = _CLOSING[_OPENING.index(text[at])]
        found: Any = {} if close == "}" else []
        at += 1
        while text[at] in " ,":
            at += 1
        while text[at] != close:
            if close == "}":
                end = text.index(":", at)
                key = text[at:end].strip()
                if not key:
                    raise ValueError("a name is missing")
                found[key], at = _bare(text, end + 1)
            else:
                value, at = _bare(text, at)
                found.append(value)
            while text[at] in " ,":
                at += 1
        return found, at + 1
    end = re.compile(r"[,}\]]").search(text, at).start()  # type: ignore[union-attr]
    word = text[at:end].strip()
    if not word:
        raise ValueError("a value is missing")
    try:
        return loads(word), end
    except ValueError:
        return word, end


def single_quoted(value: Any) -> str:
    """``value`` as JSON with single quotes. ``ValueError`` when a shell would change it inside double quotes."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{single_quoted(str(k))}: {single_quoted(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(single_quoted, value)) + "]"
    if isinstance(value, str):
        if _UNSAFE & set(value):
            raise ValueError("not safe in a shell")
        return f"'{value}'"
    return json.dumps(value)


def working_form(text: str, fallback: str) -> str:
    """The text a person meant when ``text`` lost its quotes, written so that every shell passes it on; else ``fallback``."""
    try:
        value, end = _bare(text, 0)
        return single_quoted(value) if not text[end:].strip() else fallback
    except (ValueError, IndexError, AttributeError, RecursionError):
        return fallback


def example(description: str, kind: str) -> str:
    """An example for a JSON option: the first one its help text gives, else one of the right shape."""
    for start in (m.start() for m in re.finditer(r"[\[{]", description)):
        text, depth = description[start:], 0
        for i, char in enumerate(text):
            depth += (char in _OPENING) - (char in _CLOSING)
            if depth == 0:
                try:
                    value = loads(text[: i + 1])
                    if value and isinstance(value, dict if kind == "object" else list if kind == "array" else (dict, list)):
                        return single_quoted(value)
                except (ValueError, RecursionError):
                    pass
                break
    return "[1, 2, 3]" if kind == "array" else "{'name': 'value'}"
