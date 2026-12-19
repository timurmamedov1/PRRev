# tests for url parsing, diff splitting, github url detection, review posting
# and the neutralizing of everything posted

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from prrev.cli import _is_github_url
from prrev.github import (
    MAX_BODY_BYTES,
    WORD_JOINER,
    _neutralize,
    fetch_pr,
    parse_pr_url,
    post_review,
)
from prrev.llm.base import ReviewItem, ReviewResult
from prrev.reviewer import _split_by_file


class TestParsePrUrl:
    def test_basic_url(self):
        owner, repo, number = parse_pr_url("https://github.com/user/repo/pull/42")
        assert owner == "user"
        assert repo == "repo"
        assert number == 42

    def test_url_with_trailing_path(self):
        # should still match, regex uses match() not fullmatch()
        owner, repo, number = parse_pr_url("https://github.com/org/project/pull/123/files")
        assert owner == "org"
        assert repo == "project"
        assert number == 123

    def test_invalid_url(self):
        with pytest.raises(ValueError, match="invalid github PR url"):
            parse_pr_url("https://github.com/user/repo/issues/5")

    def test_not_github(self):
        with pytest.raises(ValueError, match="invalid github PR url"):
            parse_pr_url("https://gitlab.com/user/repo/pull/1")

    def test_empty_string(self):
        with pytest.raises(ValueError):
            parse_pr_url("")

    def test_repo_with_dots_ok(self):
        owner, repo, number = parse_pr_url("https://github.com/user/my.repo/pull/2")
        assert repo == "my.repo"

    def test_owner_with_traversal_rejected(self):
        with pytest.raises(ValueError, match="invalid github PR url"):
            parse_pr_url("https://github.com/../repo/pull/1")

    def test_repo_dotdot_rejected(self):
        with pytest.raises(ValueError, match="invalid github PR url"):
            parse_pr_url("https://github.com/user/../pull/1")

    def test_percent_encoded_rejected(self):
        with pytest.raises(ValueError, match="invalid github PR url"):
            parse_pr_url("https://github.com/user/repo%2Fother/pull/1")


class TestSplitByFile:
    def test_single_file(self):
        diff = "diff --git a/foo.py b/foo.py\n+hello\n"
        chunks = _split_by_file(diff)
        assert len(chunks) == 1
        assert "foo.py" in chunks[0]

    def test_multiple_files(self):
        diff = (
            "diff --git a/foo.py b/foo.py\n"
            "+line1\n"
            "diff --git a/bar.py b/bar.py\n"
            "+line2\n"
            "diff --git a/baz.py b/baz.py\n"
            "+line3\n"
        )
        chunks = _split_by_file(diff)
        assert len(chunks) == 3
        assert "foo.py" in chunks[0]
        assert "bar.py" in chunks[1]
        assert "baz.py" in chunks[2]

    def test_empty_diff(self):
        chunks = _split_by_file("")
        assert len(chunks) == 0

    def test_preserves_content(self):
        diff = (
            "diff --git a/a.py b/a.py\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,3 +1,4 @@\n"
            " existing\n"
            "+new line\n"
            "diff --git a/b.py b/b.py\n"
            "+stuff\n"
        )
        chunks = _split_by_file(diff)
        assert len(chunks) == 2
        assert "+new line\n" in chunks[0]
        assert "+stuff\n" in chunks[1]


class TestIsGithubUrl:
    def test_valid_pr_url(self):
        assert _is_github_url("https://github.com/user/repo/pull/42") is True

    def test_issues_url(self):
        assert _is_github_url("https://github.com/user/repo/issues/42") is False

    def test_local_path(self):
        assert _is_github_url(".") is False
        assert _is_github_url("/home/user/project") is False

    def test_other_host(self):
        assert _is_github_url("https://gitlab.com/user/repo/pull/1") is False


class TestFetchPr:
    async def test_fetches_metadata_and_diff(self):
        req = httpx.Request("GET", "https://api.github.com/repos/o/r/pulls/7")
        meta = httpx.Response(200, request=req, json={"title": "my pr"})
        diff = httpx.Response(200, request=req, text="diff --git a/x b/x\n")

        with patch("prrev.github.httpx.AsyncClient") as mock_client:
            ctx = AsyncMock()
            ctx.get = AsyncMock(side_effect=[meta, diff])
            mock_client.return_value.__aenter__ = AsyncMock(return_value=ctx)
            mock_client.return_value.__aexit__ = AsyncMock(return_value=False)

            pr = await fetch_pr("o", "r", 7, "tok")
            assert pr.title == "my pr"
            assert pr.diff.startswith("diff --git")
            assert ctx.get.call_count == 2


WJ = WORD_JOINER

# one hunk: line 1 context, lines 2-3 added (new numbering), old line 2 removed
DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,2 +1,3 @@\n"
    " import os\n"
    "-x = 1\n"
    "+x = 2\n"
    "+y = 3\n"
)


def _item(line=2, side="RIGHT", file="app.py", summary="unused var", explanation="y is unused"):
    return ReviewItem(
        severity="warning",
        file=file,
        line=line,
        summary=summary,
        explanation=explanation,
        side=side,
    )


def _ok():
    ok = AsyncMock()
    ok.status_code = 200
    ok.raise_for_status = lambda: None
    return ok


def _patched_client(responses):
    # patches the github client, returns the ctx whose .post gets the payloads
    mock_client = patch("prrev.github.httpx.AsyncClient").start()
    ctx = AsyncMock()
    ctx.post = AsyncMock(side_effect=responses)
    mock_client.return_value.__aenter__ = AsyncMock(return_value=ctx)
    mock_client.return_value.__aexit__ = AsyncMock(return_value=False)
    return ctx


class TestNeutralizeMentions:
    def test_mention_gets_word_joiner(self):
        assert _neutralize("cc @octocat please") == f"cc @{WJ}octocat please"

    def test_mention_inside_code_span_cant_break_out(self):
        # the old backtick wrapper turned this into `cc `@victim`` and the
        # inserted backtick closed the span, so @victim pinged
        assert _neutralize("`cc @victim`") == f"`cc @{WJ}victim`"

    def test_backslash_before_mention(self):
        # \@victim used to escape the wrapper backtick. the backslash is now
        # doubled and the @ joined, nothing left to escape
        out = _neutralize("\\@victim")
        assert out == f"\\\\@{WJ}victim"

    def test_team_mention(self):
        assert _neutralize("@org/team") == f"@{WJ}org/team"

    def test_email_not_autolinked(self):
        assert _neutralize("mail user@example.com") == f"mail user@{WJ}example.com"

    def test_mention_in_fenced_block(self):
        assert f"@{WJ}victim" in _neutralize("```\n@victim\n```")

    def test_entity_encoded_at_stays_literal(self):
        # &#64; would decode to a live @ after our pass
        assert _neutralize("&#64;victim") == "\\&#64;victim"


class TestNeutralizeMarkdown:
    def test_link_escaped_and_defanged(self):
        assert _neutralize("[click](https://evil.com)") == "\\[click\\](hxxps://evil.com)"

    def test_image_cant_load(self):
        # tracking pixel
        assert _neutralize("![x](https://t.co/p.png)") == "!\\[x\\](hxxps://t.co/p.png)"

    def test_reference_link_definition_broken(self):
        assert _neutralize("[a]\n\n[a]: https://evil.com") == (
            "\\[a\\]\n\n\\[a\\]: hxxps://evil.com"
        )

    def test_raw_html_escaped(self):
        assert _neutralize("<img src=x>") == "\\<img src=x\\>"
        assert _neutralize("<details><summary>s</summary>") == (
            "\\<details\\>\\<summary\\>s\\</summary\\>"
        )

    def test_html_comment_cant_hide_text(self):
        assert _neutralize("<!-- hidden -->") == "\\<!-- hidden --\\>"

    def test_angle_autolink(self):
        assert _neutralize("<https://evil.com>") == "\\<hxxps://evil.com\\>"

    def test_bare_urls_defanged(self):
        out = _neutralize("see https://evil.com, HTTP://x.io and www.evil.com")
        assert out == "see hxxps://evil.com, HxxP://x.io and www\\[.\\]evil.com"

    def test_math_escaped(self):
        assert _neutralize("$x$") == "\\$x\\$"

    def test_code_span_left_alone(self):
        assert _neutralize("use `a[0](x) <b>` here") == "use `a[0](x) <b>` here"

    def test_fenced_block_left_alone(self):
        text = "```python\nx = [a](b) <i>\n```"
        assert _neutralize(text) == text

    def test_live_fence_language_dropped(self):
        # mermaid renders a widget, suggestion adds a commit button
        assert _neutralize("```mermaid\ngraph\n```") == "```\ngraph\n```"
        assert _neutralize("```suggestion\nx\n```") == "```\nx\n```"

    def test_unclosed_fence_is_prose(self):
        # an unclosed fence would swallow the rest of the comment, and a
        # fence in a later field could close it and flip code into prose
        out = _neutralize("```\n[x](http://e)")
        assert out == "\\`\\`\\`\n\\[x\\](hxxp://e)"

    def test_tilde_fence_unclosed(self):
        assert _neutralize("~~~\nz") == "\\~~~\nz"

    def test_list_containers_escaped(self):
        # a fence inside a list item ends where the item ends, not at its
        # closer, so lists cant be allowed to form at all
        out = _neutralize("- a\n  ```\n  [x](http://evil)\nfoo [y](http://evil2)")
        assert out.startswith("\\- a\n")
        assert "\\[y\\](hxxp://evil2)" in out
        assert _neutralize("1. one\n2) two\n+ plus\n> quote") == (
            "1\\. one\n2\\) two\n\\+ plus\n\\> quote"
        )

    def test_table_delimiter_escaped(self):
        # table cells split on pipes even inside code spans, which would
        # turn this code span into a live link
        out = _neutralize("a\n:--\n`[x](http://e)|`")
        assert out == "a\n\\:--\n`[x](http://e)|`"
        assert _neutralize("a | b") == "a \\| b"

    def test_stray_backtick_cant_pair_across_lines(self):
        # unescaped, the lone backtick would pair with the next line's first
        # one and push the span over, leaving the link outside it
        out = _neutralize("a ` b\n`[x](http://evil)` c")
        assert out == "a \\` b\n`[x](http://evil)` c"

    def test_hidden_chars_escaped(self):
        assert _neutralize("x\u202ey") == "x\\<U+202E\\>y"

    def test_field_length_capped(self):
        out = _neutralize("x" * 10_000, limit=100)
        assert len(out) < 130
        assert out.endswith("(truncated)")


class TestRetry:
    def _client_with(self, responses):
        return _patched_client(responses)

    def teardown_method(self):
        patch.stopall()

    async def test_retries_500_then_succeeds(self):
        req = httpx.Request("POST", "https://api.github.com/x")
        flaky = httpx.Response(500, request=req, headers={"retry-after": "0"})
        ok = AsyncMock()
        ok.status_code = 200
        ok.raise_for_status = lambda: None

        ctx = self._client_with([flaky, ok])
        await post_review("o", "r", 1, ReviewResult([], "body"), "tok", diff="")
        assert ctx.post.call_count == 2

    async def test_retries_403_rate_limit(self):
        req = httpx.Request("POST", "https://api.github.com/x")
        limited = httpx.Response(
            403,
            request=req,
            headers={"retry-after": "0"},
            json={"message": "API rate limit exceeded for user"},
        )
        ok = AsyncMock()
        ok.status_code = 200
        ok.raise_for_status = lambda: None

        ctx = self._client_with([limited, ok])
        await post_review("o", "r", 1, ReviewResult([], "body"), "tok", diff="")
        assert ctx.post.call_count == 2

    async def test_gives_up_after_max_retries(self):
        req = httpx.Request("POST", "https://api.github.com/x")
        down = httpx.Response(500, request=req, headers={"retry-after": "0"})

        ctx = self._client_with([down, down, down])
        with pytest.raises(httpx.HTTPStatusError):
            await post_review("o", "r", 1, ReviewResult([], "body"), "tok", diff="")
        assert ctx.post.call_count == 3  # first try + MAX_RETRIES


class TestPostReview:
    def teardown_method(self):
        patch.stopall()

    async def test_only_diff_lines_go_inline(self):
        ctx = _patched_client([_ok()])
        on_diff = _item(line=3)
        off_diff = _item(line=999, summary="made up line")
        fake_path = _item(file="[x](http://evil)/a.py", line=2, summary="fake path")
        result = ReviewResult([on_diff, off_diff, fake_path], "sum")
        await post_review("o", "r", 1, result, "tok", diff=DIFF)

        payload = ctx.post.call_args[1]["json"]
        assert payload["comments"] == [
            {"path": "app.py", "line": 3, "side": "RIGHT", "body": payload["comments"][0]["body"]}
        ]
        body = payload["body"]
        assert "made up line" in body
        assert "app.py:999" in body
        # model-chosen path lands neutralized
        assert "\\[x\\](hxxp://evil)/a.py:2" in body
        assert "No issues found." not in body

    async def test_context_line_is_right_side_only(self):
        ctx = _patched_client([_ok()])
        context_right = _item(line=1)
        context_left = _item(line=1, side="LEFT", summary="left on context")
        await post_review(
            "o", "r", 1, ReviewResult([context_right, context_left], "s"), "tok", diff=DIFF
        )
        payload = ctx.post.call_args[1]["json"]
        assert [c["line"] for c in payload["comments"]] == [1]
        assert "left on context" in payload["body"]

    async def test_deletion_comment_uses_left_side(self):
        ctx = _patched_client([_ok()])
        removed = _item(line=2, side="LEFT", summary="removed guard")
        await post_review("o", "r", 1, ReviewResult([removed], "s"), "tok", diff=DIFF)
        payload = ctx.post.call_args[1]["json"]
        assert payload["comments"][0]["side"] == "LEFT"
        assert payload["comments"][0]["line"] == 2

    async def test_notices_stay_in_body(self):
        ctx = _patched_client([_ok()])
        notice = ReviewItem("warning", "big.py", None, "file skipped", "too big", notice=True)
        await post_review("o", "r", 1, ReviewResult([notice], "s"), "tok", diff=DIFF)
        payload = ctx.post.call_args[1]["json"]
        assert "comments" not in payload
        assert "file skipped" in payload["body"]

    async def test_posted_body_and_comments_sanitized(self):
        ctx = _patched_client([_ok()])
        item = _item(line=2, summary="ping @someone here", explanation="written by @octocat")
        await post_review(
            "o", "r", 1, ReviewResult([item], "summary mentions @admin"), "tok", diff=DIFF
        )
        payload = ctx.post.call_args[1]["json"]
        assert f"@{WJ}admin" in payload["body"]
        assert "Review generated by [PRRev](https://pypi.org/project/prrev/)" in payload["body"]
        comment_body = payload["comments"][0]["body"]
        assert f"@{WJ}someone" in comment_body
        assert f"@{WJ}octocat" in comment_body
        assert "@someone" not in comment_body

    async def test_body_stays_under_github_limit(self):
        ctx = _patched_client([_ok()])
        items = [_item(line=None, explanation="x" * 4_000) for _ in range(40)]
        await post_review("o", "r", 1, ReviewResult(items, "s"), "tok", diff=DIFF)
        body = ctx.post.call_args[1]["json"]["body"]
        assert len(body.encode("utf-8")) <= MAX_BODY_BYTES
        assert "more finding(s) left out" in body

    async def test_422_falls_back_to_body(self):
        # the pr can move between fetch and post, so a verified line can
        # still get rejected
        rejected = AsyncMock()
        rejected.status_code = 422
        ctx = _patched_client([rejected, _ok()])
        item = _item(line=3, summary="bad line @dev")
        await post_review("o", "r", 1, ReviewResult([item], "s"), "tok", diff=DIFF)

        assert ctx.post.call_count == 2
        fallback_payload = ctx.post.call_args_list[1][1]["json"]
        assert "comments" not in fallback_payload
        assert "app.py:3" in fallback_payload["body"]
        assert f"@{WJ}dev" in fallback_payload["body"]

    async def test_422_fallback_path_neutralized_and_capped(self):
        rejected = AsyncMock()
        rejected.status_code = 422
        ctx = _patched_client([rejected, _ok()])
        # @ in a real filename, still only shown neutralized in the body
        diff = DIFF.replace("app.py", "@team.py")
        items = [_item(file="@team.py", line=3, explanation="y" * 4_000) for _ in range(40)]
        await post_review("o", "r", 1, ReviewResult(items, "s"), "tok", diff=diff)

        body = ctx.post.call_args_list[1][1]["json"]["body"]
        assert f"@{WJ}team.py:3" in body
        assert "@team.py" not in body
        assert len(body.encode("utf-8")) <= MAX_BODY_BYTES
        assert "more finding(s) left out" in body

    async def test_github_error_body_lands_in_message(self):
        # githubs json error detail should surface in the raised error
        req = httpx.Request("POST", "https://api.github.com/repos/o/r/pulls/1/reviews")
        resp = httpx.Response(
            422,
            request=req,
            json={
                "message": "Validation Failed",
                "errors": [{"resource": "PullRequestReview", "field": "line"}],
            },
        )
        _patched_client([resp])
        with pytest.raises(httpx.HTTPStatusError, match="Validation Failed"):
            await post_review("o", "r", 1, ReviewResult([], "body"), "tok", diff="")

    async def test_no_fallback_without_comments(self):
        # 422 without comments shouldnt retry, just raise
        rejected = AsyncMock()
        rejected.status_code = 422
        # sync json mock, an AsyncMock here would mint an unawaited coroutine
        rejected.json = MagicMock(return_value={})
        rejected.raise_for_status = lambda: (_ for _ in ()).throw(
            httpx.HTTPStatusError(
                "422",
                request=httpx.Request("POST", "http://x"),
                response=httpx.Response(422),
            )
        )
        ctx = _patched_client([rejected])
        with pytest.raises(httpx.HTTPStatusError):
            await post_review("o", "r", 1, ReviewResult([], "body"), "tok", diff="")
        assert ctx.post.call_count == 1
