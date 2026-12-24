"""Readable text for the command line: values, lists and tables that fit the terminal, and command names as typed there.

Nothing is cut. At a terminal, long text is wrapped to its width; a table that would be wider wraps its text columns,
or becomes a list when they would get too narrow. A pipe or a file gets whole lines. Only the standard library is
imported here.
"""

import json
import re
import shutil
import sys
import textwrap
from collections.abc import Collection
from typing import Any

#: Narrowest text column of a wrapped table (characters); below it the rows are printed as a list.
MIN_TEXT_COLUMN = 30
#: In a pipe, a table with a longer cell than this is printed as a list, one line for each long value; the last column is free.
PIPE_CELL_WIDTH = 100
#: Width taken for a terminal that does not say how wide it is, and the least width text is wrapped to.
FALLBACK_COLUMNS, MIN_COLUMNS = 100, 40
#: A list of texts is printed one per line when one of them, or the whole line, is longer than this.
SHORT_LIST_ITEM, SHORT_LIST_LINE = 40, 100
_BULLET = re.compile(r"\s*(?:[-*] |\d+\. )?")


def text_width() -> int | None:
    """The width text is wrapped to at a terminal; None for a pipe or a file, whose lines stay whole."""
    isatty = getattr(sys.stdout, "isatty", None)
    if isatty is None or not isatty():
        return None
    # one column stays free: a console starts a new line by itself after a full one
    return max(MIN_COLUMNS, shutil.get_terminal_size((FALLBACK_COLUMNS, 24)).columns - 1)


def wrap(text: str, width: int | None, first: str = "", rest: str | None = None) -> list[str]:
    """``first + text`` as lines of at most ``width``; the lines after the first start with ``rest``. Words are never broken."""
    rest = first if rest is None else rest
    lines: list[str] = []
    for part in text.splitlines() or [""]:
        start = rest if lines else first
        if width is None or len(start) + len(part) <= width:
            lines.append((start + part).rstrip())
        else:
            lines += textwrap.wrap(part, width, initial_indent=start, subsequent_indent=rest, break_long_words=False, break_on_hyphens=False)
    return lines


def wrap_report(text: str, width: int | None) -> str:
    """A finished report with its long lines wrapped; the rest of a list item stands under its first word."""
    if width is None:
        return text
    lines: list[str] = []
    for line in text.split("\n"):
        start = _BULLET.match(line)[0]  # type: ignore[index] - it matches the empty text too
        lines += wrap(line[len(start):], width, start, " " * len(start))
    return "\n".join(lines)


# --------------------------------------------------------------------------- values, lists, tables


def scalar(value: Any) -> str:
    """One value on one line."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return ", ".join(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _is_image(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("path"), str) and str(value.get("mime_type", "")).startswith("image/")


def _image_line(img: dict[str, Any]) -> str:
    size = f" ({img['width']}x{img['height']})" if img.get("width") and img.get("height") else ""
    caption = f" - {img['caption']}" if img.get("caption") else ""
    return f"image written: {img['path']}{size}{caption}"


def table(rows: list[dict[str, Any]], indent: str = "", width: int | None = None) -> list[str]:
    """Rows as a table, or as a list when they do not fit. No value is cut."""
    cols = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[" ".join(scalar(row.get(c)).split()) for c in cols] for row in rows]
    natural = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(cols)]
    widths = _column_widths(cells, natural, None if width is None else width - len(indent) - 2 * (len(cols) - 1))
    if widths is None:
        return _records(cols, cells, natural, indent, width)

    def lines(values: list[str]) -> list[str]:
        columns = [wrap(v, w) for v, w in zip(values, widths, strict=True)]
        height = max(map(len, columns))
        return [(indent + "  ".join((c[n] if n < len(c) else "").ljust(w) for c, w in zip(columns, widths, strict=True))).rstrip()
                for n in range(height)]

    return [*lines(cols), *lines(["-" * (w if width else min(w, PIPE_CELL_WIDTH)) for w in widths]), *(line for r in cells for line in lines(r))]


def _column_widths(cells: list[list[str]], natural: list[int], room: int | None) -> list[int] | None:
    """The width of each column when the table fits in ``room``, text columns made narrower if need be; None when it does not."""
    if room is None:
        return natural if max(natural[:-1], default=0) <= PIPE_CELL_WIDTH else None
    if sum(natural) <= room:
        return natural
    # a column that can wrap: longer than the least width, and no word in it (an id, a path) longer than that
    texts = [i for i, w in enumerate(natural) if w > MIN_TEXT_COLUMN and all(len(word) <= MIN_TEXT_COLUMN for r in cells for word in r[i].split())]
    left = room - sum(w for i, w in enumerate(natural) if i not in texts)
    widths = list(natural)
    for n, i in enumerate(sorted(texts, key=lambda i: natural[i])):  # the shorter ones first: what they do not need goes to the longer
        widths[i] = min(natural[i], left // (len(texts) - n))
        left -= widths[i]
        if widths[i] < MIN_TEXT_COLUMN:
            return None
    return widths if texts else None


def _records(cols: list[str], cells: list[list[str]], natural: list[int], indent: str, width: int | None) -> list[str]:
    """Rows as a list: neighbouring short values share a line, each long one has its own."""
    out: list[str] = []
    for row in cells:
        groups: list[list[str]] = [[]]
        for col, value, longest in zip(cols, row, natural, strict=True):
            if longest > SHORT_LIST_ITEM:
                groups += [[f"{col}: {value}"], []]
            else:
                groups[-1].append(f"{col}: {value}")
        mark = "- "
        for group in filter(None, groups):
            out += wrap(", ".join(group), width, indent + mark, indent + "    ")
            mark = "  "
    return out


def _text_list(items: list[Any]) -> bool:
    """True for a list that reads better with one item on a line."""
    texts = [v for v in items if isinstance(v, str)]
    return len(texts) == len(items) and any(" " in t for t in texts) and (
        max(map(len, texts)) > SHORT_LIST_ITEM or sum(map(len, texts)) > SHORT_LIST_LINE)


def render_text(data: Any, indent: str = "", width: int | None = None) -> str:
    """A readable rendering for people: key-value lines, small tables for lists, image paths."""
    if _is_image(data):
        return indent + _image_line(data)
    if isinstance(data, dict):
        lines: list[str] = []
        deeper = indent + "  "
        for key, value in data.items():
            if _is_image(value):
                lines.append(f"{indent}{key}: {_image_line(value)}")
            elif isinstance(value, dict) and value:
                lines += [f"{indent}{key}:", render_text(value, deeper, width)]
            elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                lines.append(f"{indent}{key}:")
                lines += [_image_line(v) for v in value if _is_image(v)]
                rows = [v for v in value if not _is_image(v)]
                lines += table(rows, deeper, width) if rows else []
            elif isinstance(value, list) and _text_list(value):
                lines.append(f"{indent}{key}:")
                lines += [line for v in value for line in wrap(v, width, f"{deeper}- ", f"{deeper}  ")]
            elif isinstance(value, list):
                lines += wrap(", ".join(scalar(v) for v in value) or "(none)", width, f"{indent}{key}: ", deeper)
            else:
                lines += wrap(scalar(value), width, f"{indent}{key}: ", deeper)
        return "\n".join(line for line in lines if line != "") or f"{indent}(empty)"
    if isinstance(data, list):
        if data and all(isinstance(v, dict) for v in data):
            return "\n".join(table(data, indent, width))
        return "\n".join(line for v in data for line in wrap(scalar(v), width, indent)) or f"{indent}(none)"
    return "\n".join(wrap(scalar(data), width, indent))


# --------------------------------------------------------------------------- the engine's sentences, as typed here

_TOKEN = re.compile(r"[\w./\\:-]+|\s+|.", re.S)
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_VALUE_END = re.compile(r"[\s,;)]|$")
_CLOSE = {"[": "]", "{": "}"}


def _literal_end(text: str, start: int) -> int:
    """Where the bracketed or quoted text that begins at ``start`` ends; ``start`` when it does not end."""
    opening = text[start]
    if opening == "'":
        return text.find("'", start + 1) + 1 or start
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == opening) - (text[i] == _CLOSE[opening])
        if depth == 0:
            return i + 1
    return start


def _option(name: str, value: str) -> str:
    """``mesh_id='mesh_1'`` as an option: ``--mesh-id mesh_1``. Lists and objects go in double quotes, as a shell needs them."""
    flag = name.replace("_", "-")
    if value in ("true", "false"):
        return f"--{flag}" if value == "true" else f"--no-{flag}"
    if value[:1] in _CLOSE:
        return f'--{flag} "{value}"'
    plain = value[1:-1] if value[:1] == "'" else value
    return f'--{flag} "{plain}"' if re.search(r"\s", plain) else f"--{flag} {plain}"


_SCHEMA_LINE = re.compile(r"fea schema [\w.-]+ $")


def cli_words(text: str, commands: Collection[str], keys: Collection[str] = (), *, hint: bool = False) -> str:
    """The engine's text with command and argument names as they are typed here.

    ``geometry.faces lists every face`` becomes ``fea geometry faces lists every face``, and ``size='2 mm'`` becomes
    ``--size "2 mm"``. ``commands`` are the registered names and ``keys`` the arguments of the command that is running.
    A ``hint`` is about these arguments, so there ``pass mesh_id`` and ``'expect'`` are options too. Text in brackets,
    such as an example of JSON, stays as it is.
    """
    out: list[str] = []
    speaks_of_commands = any(t.rstrip(".:") in commands for t in _TOKEN.findall(text) if "." in t)
    at = 0
    while at < len(text):
        token = _TOKEN.match(text, at)[0]  # type: ignore[index] - it matches any character
        core = token.rstrip(".:-")
        after = at + len(token)
        if core in commands and not "".join(out[-4:]).endswith("fea schema "):
            out.append("fea " + core.replace(".", " ").replace("_", "-") + token[len(core):])
        elif _NAME.fullmatch(token) and text[after: after + 1] == "=" and (token in keys or speaks_of_commands):
            start = after + 1
            end = _literal_end(text, start) if text[start: start + 1] in ("'", *_CLOSE) else start
            if end == start:
                end = _VALUE_END.search(text, start).start()  # type: ignore[union-attr] - it matches the end
                end -= len(text[start:end]) - len(text[start:end].rstrip(".") or text[start:end])
            if end == start or text[start] == "=":
                out.append(token)
            else:
                out.append(_option(token, text[start:end]))
                after = end
        elif hint and "_" in core and core in keys and not _SCHEMA_LINE.search("".join(out[-6:])):
            # after `fea schema <command> ` the word is the field as that line takes it (point_sizes), not its option
            out.append("--" + core.replace("_", "-") + token[len(core):])
        elif token in _CLOSE:
            after = max(_literal_end(text, at), after)
            out.append(text[at:after])
        elif hint and token == "'" and (end := _literal_end(text, at)) > at and text[at + 1: end - 1] in keys:
            out.append("--" + text[at + 1: end - 1].replace("_", "-"))
            after = end
        else:
            out.append(token)
        at = after
    return "".join(out)


def data_in_cli_words(data: Any, commands: Collection[str], keys: Collection[str] = ()) -> Any:
    """``data`` with ``cli_words`` applied to every text of more than one word."""
    if isinstance(data, str):
        return cli_words(data, commands, keys) if " " in data else data
    if isinstance(data, dict):
        return {k: data_in_cli_words(v, commands, keys) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [data_in_cli_words(v, commands, keys) for v in data]
    return data
