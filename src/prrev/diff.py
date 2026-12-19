# diff parsing for checks that need real line numbers: which lines github
# takes inline comments on, and where hidden unicode sits. hunks are walked
# by their @@ line counts, not by line prefixes, bc a removed "-- note" line
# shows up as "--- note" and looks just like a file header

import ast
import contextlib
import re
from collections.abc import Iterator

from prrev.llm.base import ReviewItem

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# bidi controls, zero-width chars and tag chars. invisible in most editors
# and diff views, but the compiler and the model still read them (trojan
# source, tag chars spelling out hidden instructions)
HIDDEN_RE = re.compile("[‪-‮⁦-⁩​-‍⁠﻿\U000e0000-\U000e007f]")


def _path(raw: str, prefix: str) -> str | None:
    # "--- a/x" / "+++ b/x" -> x, /dev/null -> None. git c-quotes paths with
    # unusual chars ("b/caf\303\251.py"), undo that so paths match github
    raw = raw.rstrip("\t")
    if len(raw) > 1 and raw.startswith('"') and raw.endswith('"'):
        with contextlib.suppress(ValueError, SyntaxError, UnicodeDecodeError):
            raw = ast.literal_eval("b" + raw).decode("utf-8")
    if raw == "/dev/null":
        return None
    return raw.removeprefix(prefix)


def _hunk_lines(diff: str) -> Iterator[tuple[str, str, int, str]]:
    # yields (path, kind, line number, text) for every line inside a hunk.
    # kind is "+", "-" or " ". removed lines carry their old-file number,
    # the rest their new-file number. split on \n only, splitlines would
    # also break on form feeds and u+2028 inside code and shift the numbers
    old_path = new_path = None
    old_no = new_no = old_left = new_left = 0
    for line in diff.split("\n"):
        line = line.removesuffix("\r")
        if old_left > 0 or new_left > 0:
            tag = line[:1]
            if tag == "\\":
                continue  # "\ No newline at end of file"
            if tag in ("+", "-", " ") or not line:
                path = new_path or old_path
                if tag == "+":
                    number, new_no, new_left = new_no, new_no + 1, new_left - 1
                elif tag == "-":
                    number, old_no, old_left = old_no, old_no + 1, old_left - 1
                else:
                    number = new_no
                    old_no, new_no = old_no + 1, new_no + 1
                    old_left, new_left = old_left - 1, new_left - 1
                if path:
                    yield path, tag or " ", number, line[1:]
                continue
            # malformed hunk, treat the line as a header instead
            old_left = new_left = 0

        if line.startswith("diff --git "):
            old_path = new_path = None
        elif line.startswith("--- "):
            old_path = _path(line[4:], "a/")
        elif line.startswith("+++ "):
            new_path = _path(line[4:], "b/")
        elif m := _HUNK_RE.match(line):
            old_no, new_no = int(m.group(1)), int(m.group(3))
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1


def line_index(diff: str) -> dict[str, dict[str, set[int]]]:
    # path -> side -> lines github accepts inline comments on. added and
    # context lines are RIGHT (new numbering), removed lines LEFT (old
    # numbering). LEFT on a context line is left out on purpose, githubs docs
    # only promise LEFT for deletions
    index: dict[str, dict[str, set[int]]] = {}
    for path, kind, number, _ in _hunk_lines(diff):
        sides = index.setdefault(path, {"RIGHT": set(), "LEFT": set()})
        sides["LEFT" if kind == "-" else "RIGHT"].add(number)
    return index


def in_diff(index: dict[str, dict[str, set[int]]], item: ReviewItem) -> bool:
    # model-chosen file/line/side only count if they point at a real diff line
    if item.line is None:
        return False
    return item.line in index.get(item.file, {}).get(item.side, ())


def _escape_char(c: str) -> str:
    return f"<U+{ord(c):04X}>"


def escape_hidden_chars(text: str) -> str:
    # visible stand-ins so the model reviews what a human would actually see
    return HIDDEN_RE.sub(lambda m: _escape_char(m.group()), text)


def find_hidden_chars(diff: str) -> list[ReviewItem]:
    # one critical finding per added line with hidden chars. only added lines
    # count: context is code the pr didnt write, and removing a hidden char
    # shouldnt fail ci. everything still gets escaped before the model sees it
    items = []
    for path, kind, number, text in _hunk_lines(diff):
        if kind != "+":
            continue
        # a bom opening a file is normal editor output (windows tooling adds
        # it) and cant reorder or hide anything, so it alone doesnt count
        if number == 1:
            text = text.removeprefix("﻿")
        found = sorted(set(HIDDEN_RE.findall(text)))
        if not found:
            continue
        chars = ", ".join(_escape_char(c) for c in found)
        items.append(
            ReviewItem(
                severity="critical",
                file=path,
                line=number,
                summary=f"hidden unicode in added line: {chars}",
                explanation=(
                    "bidi controls, zero-width and tag characters are invisible in most editors "
                    "and diff views but still change what the compiler and the model read "
                    "(trojan source, hidden instructions). the model was shown them as <U+XXXX> "
                    "escapes. remove them unless the line really needs them."
                ),
            )
        )
    return items
