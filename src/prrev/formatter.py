# rich terminal output and markdown file export

import re
from collections.abc import Callable

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from prrev.diff import in_diff
from prrev.llm.base import ReviewItem, ReviewResult

console = Console()

# C0/C1 controls (ESC opens ansi and osc-8 link sequences, CR rewrites the
# line) and bidi controls that reorder what the reader sees. rich only strips
# a few of these itself. newlines and tabs stay
_TERMINAL_UNSAFE_RE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


def terminal_safe(text: str) -> str:
    # for anything model-written or attacker-controlled (pr title) before it
    # hits the terminal
    return _TERMINAL_UNSAFE_RE.sub("", text)


def one_line(text: str) -> str:
    # headings and bold summaries break if a field smuggles in a newline
    return re.sub(r"[\r\n]+", " ", text)


SEVERITY_STYLES = {
    "critical": ("red", "CRITICAL"),
    "warning": ("yellow", "WARNING"),
    "suggestion": ("green", "SUGGESTION"),
}


def _format_item(item: ReviewItem, verified: bool = True) -> Text:
    color, label = SEVERITY_STYLES.get(item.severity, ("white", item.severity.upper()))

    text = Text()
    text.append(f"{terminal_safe(label):10s}", style=f"bold {color}")
    text.append(f"  {terminal_safe(item.file)}", style="bold")
    if item.line is not None:
        text.append(f":{item.line}", style="bold")
        if not verified:
            # model picked a location the diff doesnt have, so it wont be
            # posted inline either
            text.append("  (line not in diff)", style="dim")
    text.append("\n")
    text.append(f"   {terminal_safe(item.summary)}\n", style="bold")
    text.append(f"   {terminal_safe(item.explanation)}\n")

    return text


def print_review(
    result: ReviewResult,
    file_count: int = 0,
    line_index: dict[str, dict[str, set[int]]] | None = None,
) -> None:
    # header panel
    subtitle = f"Reviewed {file_count} files" if file_count else "Review"
    console.print(
        Panel(
            Text("PRRev", style="bold white"),
            subtitle=subtitle,
            border_style="blue",
        )
    )
    console.print()

    if not result.items:
        console.print("  No issues found.", style="bold green")
        console.print()
    else:
        for item in result.items:
            verified = line_index is None or in_diff(line_index, item)
            console.print(_format_item(item, verified=verified))

    # summary at the bottom. wrap in Text bc the summary comes from the llm
    # and a stray [/tag] would raise MarkupError from the panel renderer
    console.print(Panel(Text(terminal_safe(result.summary)), title="Summary", border_style="dim"))


def to_markdown(
    result: ReviewResult,
    show_empty_notice: bool = True,
    clean: Callable[[str], str] | None = None,
) -> str:
    # show_empty_notice off when findings went to inline comments, so the
    # posted body doesnt claim "no issues" above a summary describing one.
    # clean runs on every model-written field, the github path passes its
    # neutralizer, the local file export keeps the text as is
    clean = clean or (lambda text: text)
    lines = ["# PRRev Code Review\n"]

    if not result.items:
        if show_empty_notice:
            lines.append("No issues found.\n")
    else:
        for item in result.items:
            _, label = SEVERITY_STYLES.get(item.severity, ("white", item.severity.upper()))
            location = item.file
            if item.line is not None:
                location += f":{item.line}"
            lines.append(f"### {clean(label)} — {clean(one_line(location))}\n")
            lines.append(f"**{clean(one_line(item.summary))}**\n")
            lines.append(f"{clean(item.explanation)}\n")

    lines.append("## Summary\n")
    lines.append(f"{clean(result.summary)}\n")

    return "\n".join(lines)
