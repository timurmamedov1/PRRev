# tests for markdown and rich formatter output

import io

from rich.console import Console

from prrev import formatter as fmt
from prrev.formatter import _format_item, print_review, terminal_safe, to_markdown
from prrev.llm.base import ReviewItem, ReviewResult


def _item(
    severity="warning",
    file="app.py",
    line=10,
    summary="something wrong",
    explanation="here is why",
):
    return ReviewItem(
        severity=severity,
        file=file,
        line=line,
        summary=summary,
        explanation=explanation,
    )


class TestToMarkdown:
    def test_has_header(self):
        result = ReviewResult(items=[], summary="all good")
        md = to_markdown(result)
        assert md.startswith("# PRRev Code Review")

    def test_no_issues(self):
        result = ReviewResult(items=[], summary="clean")
        md = to_markdown(result)
        assert "No issues found." in md

    def test_empty_notice_suppressed(self):
        # posting path suppresses the notice when findings went inline
        result = ReviewResult(items=[], summary="found a bug on line 7")
        md = to_markdown(result, show_empty_notice=False)
        assert "No issues found." not in md
        assert "found a bug on line 7" in md

    def test_item_severity_label(self):
        result = ReviewResult(items=[_item("critical")], summary="bad")
        md = to_markdown(result)
        assert "CRITICAL" in md

    def test_item_file_and_line(self):
        result = ReviewResult(items=[_item(file="main.py", line=42)], summary="ok")
        md = to_markdown(result)
        assert "main.py:42" in md

    def test_item_no_line(self):
        result = ReviewResult(items=[_item(line=None)], summary="ok")
        md = to_markdown(result)
        assert "app.py\n" in md
        assert "app.py:" not in md

    def test_item_summary_bold(self):
        item = _item(summary="use a set here")
        result = ReviewResult(items=[item], summary="ok")
        md = to_markdown(result)
        assert "**use a set here**" in md

    def test_item_explanation(self):
        item = _item(explanation="sets have O(1) lookup")
        result = ReviewResult(items=[item], summary="ok")
        md = to_markdown(result)
        assert "sets have O(1) lookup" in md

    def test_summary_section(self):
        result = ReviewResult(items=[], summary="no problems")
        md = to_markdown(result)
        assert "## Summary" in md
        assert "no problems" in md

    def test_multiple_items(self):
        items = [_item("critical"), _item("suggestion"), _item("warning")]
        result = ReviewResult(items=items, summary="mixed")
        md = to_markdown(result)
        assert "CRITICAL" in md
        assert "SUGGESTION" in md
        assert "WARNING" in md


class TestFormatItem:
    def test_contains_severity_label(self):
        text = _format_item(_item("critical"))
        plain = text.plain
        assert "CRITICAL" in plain

    def test_contains_file(self):
        text = _format_item(_item(file="utils.py"))
        assert "utils.py" in text.plain

    def test_contains_line(self):
        text = _format_item(_item(line=99))
        assert ":99" in text.plain

    def test_no_line_no_colon(self):
        text = _format_item(_item(line=None))
        assert ":None" not in text.plain

    def test_contains_summary_and_explanation(self):
        text = _format_item(_item())
        plain = text.plain
        assert "something wrong" in plain
        assert "here is why" in plain


class TestPrintReview:
    def test_renders_items_and_file_count(self, monkeypatch):
        buf = io.StringIO()
        monkeypatch.setattr(fmt, "console", Console(file=buf, force_terminal=True))
        result = ReviewResult(items=[_item("critical")], summary="one bad thing")
        print_review(result, file_count=2)
        out = buf.getvalue()
        assert "Reviewed 2 files" in out
        assert "CRITICAL" in out
        assert "one bad thing" in out


class TestPrintReviewMarkupSafety:
    def test_summary_with_markup_like_text_does_not_raise(self, monkeypatch):
        # llm-produced summary can contain [/tag]-shaped substrings that
        # rich would try to parse as markup and raise MarkupError on
        monkeypatch.setattr(fmt, "console", Console(file=io.StringIO(), force_terminal=True))
        result = ReviewResult(items=[], summary="Removed the [/tool] wrapper")
        print_review(result)


class TestTerminalSafety:
    def test_strips_c0_c1_and_bidi_keeps_newlines_and_tabs(self):
        text = "a\x1b[31mb\x07c\x9bd\u202ee\u2066f\u200fg\rh\n\ti"
        assert terminal_safe(text) == "a[31mbcdefgh\n\ti"

    def test_model_text_cant_emit_escape_sequences(self, monkeypatch):
        buf = io.StringIO()
        monkeypatch.setattr(fmt, "console", Console(file=buf, force_terminal=False))
        item = _item(
            file="x.py\x1b]8;;http://evil\x07",
            summary="\x1b[2Jcleared",
            explanation="\u202eevil",
        )
        print_review(ReviewResult(items=[item], summary="sum\x1b[0m"))
        out = buf.getvalue()
        assert "\x1b" not in out
        assert "\u202e" not in out
        assert "cleared" in out

    def test_unverified_location_marked(self, monkeypatch):
        # findings at lines the diff doesnt have are flagged, they go to the
        # review body instead of inline when posted
        buf = io.StringIO()
        monkeypatch.setattr(fmt, "console", Console(file=buf))
        index = {"app.py": {"RIGHT": {10}, "LEFT": set()}}
        result = ReviewResult(items=[_item(line=10), _item(line=99)], summary="s")
        print_review(result, line_index=index)
        assert buf.getvalue().count("line not in diff") == 1


class TestMarkdownClean:
    def test_clean_runs_on_model_fields(self):
        result = ReviewResult(items=[_item(summary="two\nlines")], summary="sum")
        md = to_markdown(result, clean=str.upper)
        assert "**TWO LINES**" in md
        assert "HERE IS WHY" in md
        assert "SUM" in md
        # local export stays untouched without clean
        assert "here is why" in to_markdown(result)
