# cli integration tests using typer's test runner

from unittest.mock import AsyncMock, MagicMock, patch

from typer.testing import CliRunner

from prrev.cli import app
from prrev.llm.anthropic import AnthropicProvider
from prrev.llm.base import ModelNotFoundError, ReviewItem, ReviewResult
from prrev.llm.ensemble import EnsembleProvider
from prrev.llm.openai import OpenAIProvider

runner = CliRunner()


def _mock_review_result(items=None):
    return ReviewResult(
        items=items or [],
        summary="looks fine",
    )


def _warning_item():
    return ReviewItem(
        severity="warning",
        file="app.py",
        line=5,
        summary="unused var",
        explanation="x is never read",
    )


def _notice():
    return ReviewItem(
        severity="warning",
        file="big.py",
        line=None,
        summary="partially reviewed, 1 oversized hunk(s) skipped",
        explanation="not reviewed",
        notice=True,
    )


def _mock_config(**overrides):
    defaults = dict(
        provider="anthropic",
        model=None,
        anthropic_model=None,
        openai_model=None,
        anthropic_api_key="sk-test",
        openai_api_key=None,
        github_token=None,
        max_items=20,
    )
    defaults.update(overrides)
    return MagicMock(**defaults)


class TestVersion:
    def test_version_flag(self):
        from prrev import __version__

        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_version_needs_no_target(self):
        # --version is eager, so it works without the required target arg
        result = runner.invoke(app, ["--version"])
        assert "Missing argument" not in result.output


class TestLocalReview:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_reviews_local_repo(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0

    @patch("prrev.cli.get_diff", side_effect=ValueError("no changes found"))
    @patch("prrev.cli.load_config")
    def test_no_changes_exits_2(self, mock_config, mock_diff):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 2
        assert "no changes found" in result.output

    @patch("prrev.cli.load_config", side_effect=ValueError("max_items must be an integer"))
    def test_invalid_config_exits_2(self, mock_config):
        result = runner.invoke(app, ["."])
        assert result.exit_code == 2
        assert "invalid config" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.find_repo_root", return_value="/repo/root")
    @patch("prrev.cli.load_config")
    def test_config_loaded_from_repo_root(self, mock_config, mock_root, mock_diff, mock_review):
        # repo config is read from the discovered root, not the target path
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["sub/dir"])
        assert result.exit_code == 0
        mock_config.assert_called_once_with(repo_path="/repo/root")


class TestDebug:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_debug_reraises_the_real_error(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.side_effect = RuntimeError("boom")
        result = runner.invoke(app, [".", "--debug"])
        assert isinstance(result.exception, RuntimeError)

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_without_debug_prints_short_error(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.side_effect = RuntimeError("boom")
        result = runner.invoke(app, ["."])
        assert result.exit_code == 2
        assert "error: review failed: boom" in result.output


class TestModelNotFound:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_unknown_model_is_a_short_error(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.side_effect = ModelNotFoundError("anthropic", "claude-nope")
        result = runner.invoke(app, [".", "--model", "claude-nope"])
        assert result.exit_code == 2
        assert "error: model claude-nope not found for provider anthropic" in result.output
        assert "Traceback" not in result.output


class TestFileCount:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff")
    @patch("prrev.cli.load_config")
    def test_added_diff_text_not_counted(self, mock_config, mock_diff, mock_review):
        # an added line containing diff header text isnt a file boundary
        mock_config.return_value = _mock_config()
        mock_diff.return_value = (
            "diff --git a/fixture.txt b/fixture.txt\n"
            "+diff --git a/embedded.py b/embedded.py\n"
            "+more added content\n"
        )
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0
        assert "Reviewed 1 files" in result.output


class TestFlagConflicts:
    @patch("prrev.cli.load_config")
    def test_commit_and_staged_conflict(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--commit", "abc", "--staged"])
        assert result.exit_code == 2
        assert "mutually exclusive" in result.output

    @patch("prrev.cli.load_config")
    def test_commit_and_range_conflict(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--commit", "abc", "--range", "a..b"])
        assert result.exit_code == 2
        assert "mutually exclusive" in result.output

    @patch("prrev.cli.load_config")
    def test_mode_flag_with_url_rejected(self, mock_config):
        mock_config.return_value = _mock_config(github_token="tok")
        result = runner.invoke(app, ["https://github.com/user/repo/pull/1", "--staged"])
        assert result.exit_code == 2
        assert "local repos" in result.output

    @patch("prrev.cli.load_config")
    def test_post_requires_url(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--post"])
        assert result.exit_code == 2
        assert "--post requires" in result.output


class TestArgumentOrder:
    # readme examples put the target first, so options must parse on
    # either side of it

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_options_after_target(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, [".", "--fail-on", "critical"])
        assert result.exit_code == 0

    @patch("prrev.cli.get_diff", side_effect=ValueError("no staged changes found"))
    @patch("prrev.cli.load_config")
    def test_staged_after_target(self, mock_config, mock_diff):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--staged"])
        assert result.exit_code == 2
        assert "no staged changes" in result.output
        assert mock_diff.call_args.kwargs["staged"] is True


class TestFailOn:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_exits_1_when_threshold_met(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_warning_item()])
        result = runner.invoke(app, ["--fail-on", "warning", "."])
        assert result.exit_code == 1

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_exits_0_when_below_threshold(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_warning_item()])
        result = runner.invoke(app, ["--fail-on", "critical", "."])
        assert result.exit_code == 0

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_notice_fails_closed(self, mock_config, mock_diff, mock_review):
        # a skipped hunk means part of the diff went unread. padding a hunk
        # past the context window used to get it thru ci with exit 0
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_notice()])
        result = runner.invoke(app, ["--fail-on", "warning", "."])
        assert result.exit_code == 1
        assert "review incomplete" in result.output
        assert "big.py" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_notice_fails_closed_even_on_critical(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_notice()])
        result = runner.invoke(app, ["--fail-on", "critical", "."])
        assert result.exit_code == 1

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_allow_partial_accepts_notices(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_notice()])
        result = runner.invoke(app, ["--fail-on", "warning", "--allow-partial", "."])
        assert result.exit_code == 0

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_allow_partial_still_fails_on_findings(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_notice(), _warning_item()])
        result = runner.invoke(app, ["--fail-on", "warning", "--allow-partial", "."])
        assert result.exit_code == 1

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_notices_ignored_without_fail_on(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result([_notice()])
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0

    @patch("prrev.cli.load_config")
    def test_allow_partial_needs_fail_on(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--allow-partial"])
        assert result.exit_code == 2
        assert "--allow-partial only applies" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_truncated_notice_still_fails_closed(self, mock_config, mock_diff, mock_review):
        # max_items cut the notice from the display, it still counts
        mock_config.return_value = _mock_config()
        mock_review.return_value = ReviewResult(items=[], summary="s", gate_items=[_notice()])
        result = runner.invoke(app, ["--fail-on", "critical", "."])
        assert result.exit_code == 1

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_gate_items_trip_threshold(self, mock_config, mock_diff, mock_review):
        # an ensemble sub-review flagged a warning the judge dropped
        mock_config.return_value = _mock_config()
        mock_review.return_value = ReviewResult(
            items=[], summary="judge says fine", gate_items=[_warning_item()]
        )
        result = runner.invoke(app, ["--fail-on", "warning", "."])
        assert result.exit_code == 1
        assert "not shown above" in result.output
        assert "app.py:5" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_gate_items_below_threshold_pass(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = ReviewResult(items=[], summary="s", gate_items=[_warning_item()])
        result = runner.invoke(app, ["--fail-on", "critical", "."])
        assert result.exit_code == 0

    def test_invalid_fail_on_exits_2(self):
        result = runner.invoke(app, ["--fail-on", "banana", "."])
        assert result.exit_code == 2


class TestOutput:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_writes_markdown_file(self, mock_config, mock_diff, mock_review, tmp_path):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result()
        out = tmp_path / "review.md"
        result = runner.invoke(app, ["--output", str(out), "."])
        assert result.exit_code == 0
        assert out.exists()
        assert "PRRev" in out.read_text()

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_missing_output_dir_exits_2(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config()
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["--output", "/nonexistent/dir/review.md", "."])
        assert result.exit_code == 2
        assert "directory does not exist" in result.output


class TestProviderRouting:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_unknown_provider_exits_2(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(provider="gemini")
        result = runner.invoke(app, ["."])
        assert result.exit_code == 2
        assert "error: unknown provider: gemini" in result.output


class TestEnsembleCli:
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_provider_both_builds_ensemble(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, [".", "--provider", "both"])
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        assert isinstance(llm, EnsembleProvider)
        assert isinstance(llm.judge, AnthropicProvider)

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_judge_flag_picks_the_reconciler(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, [".", "--provider", "both", "--judge", "openai"])
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        assert isinstance(llm.judge, OpenAIProvider)

    @patch("prrev.cli.load_config")
    def test_judge_without_both_rejected(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--judge", "openai"])
        assert result.exit_code == 2
        assert "--judge only applies" in result.output

    @patch("prrev.cli.load_config")
    def test_bare_model_with_both_rejected(self, mock_config):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        result = runner.invoke(app, [".", "--provider", "both", "--model", "gpt-4o"])
        assert result.exit_code == 2
        assert "provider=model pairs" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_per_provider_models(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(
            app,
            [
                ".",
                "--provider",
                "both",
                "--model",
                "anthropic=claude-haiku-4-5",
                "--model",
                "openai=gpt-4o-mini",
            ],
        )
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        by_type = {type(p).__name__: p.model for p in llm.providers}
        assert by_type["AnthropicProvider"] == "claude-haiku-4-5"
        assert by_type["OpenAIProvider"] == "gpt-4o-mini"

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_partial_model_pair_keeps_other_default(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(
            app, [".", "--provider", "both", "--model", "anthropic=claude-haiku-4-5"]
        )
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        by_type = {type(p).__name__: p.model for p in llm.providers}
        assert by_type["AnthropicProvider"] == "claude-haiku-4-5"
        assert by_type["OpenAIProvider"] == "gpt-6.2-sol"

    @patch("prrev.cli.load_config")
    def test_unknown_provider_in_model_pair(self, mock_config):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        result = runner.invoke(app, [".", "--provider", "both", "--model", "gemini=x"])
        assert result.exit_code == 2
        assert "unknown provider in --model" in result.output

    @patch("prrev.cli.load_config")
    def test_model_pairs_rejected_for_single_provider(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--model", "anthropic=claude-haiku-4-5"])
        assert result.exit_code == 2
        assert "only apply to --provider both" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_config_per_provider_models_reach_ensemble(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(
            provider="both",
            openai_api_key="sk-oai",
            anthropic_model="claude-haiku-4-5",
            openai_model="gpt-4o-mini",
        )
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        by_type = {type(p).__name__: p.model for p in llm.providers}
        assert by_type["AnthropicProvider"] == "claude-haiku-4-5"
        assert by_type["OpenAIProvider"] == "gpt-4o-mini"

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_cli_pair_overrides_config_model(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(
            provider="both", openai_api_key="sk-oai", anthropic_model="claude-haiku-4-5"
        )
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, [".", "--model", "anthropic=claude-opus-4-8"])
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        anthropic = next(p for p in llm.providers if type(p).__name__ == "AnthropicProvider")
        assert anthropic.model == "claude-opus-4-8"

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_provider_model_beats_generic_in_single_mode(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(
            provider="anthropic", model="claude-sonnet-5", anthropic_model="claude-haiku-4-5"
        )
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0
        assert mock_review.call_args.args[0].model == "claude-haiku-4-5"

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_generic_model_with_both_warns(self, mock_config, mock_diff, mock_review):
        # generic model differs from both defaults so leakage would show
        mock_config.return_value = _mock_config(
            provider="both", openai_api_key="sk-oai", model="claude-opus-4-8"
        )
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0
        assert "ignored with provider=both" in result.output
        llm = mock_review.call_args.args[0]
        # members kept their own defaults, generic model did not leak
        by_type = {type(p).__name__: p.model for p in llm.providers}
        assert by_type["AnthropicProvider"] == "claude-opus-5-5"
        assert by_type["OpenAIProvider"] == "gpt-6.2-sol"

    @patch("prrev.cli.load_config")
    def test_duplicate_bare_model_rejected(self, mock_config):
        mock_config.return_value = _mock_config()
        result = runner.invoke(app, [".", "--model", "a-model", "--model", "b-model"])
        assert result.exit_code == 2
        assert "pass --model once" in result.output

    @patch("prrev.cli.load_config")
    def test_mixed_model_forms_rejected(self, mock_config):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        result = runner.invoke(
            app, [".", "--provider", "both", "--model", "anthropic=x", "--model", "bare"]
        )
        assert result.exit_code == 2
        assert "dont mix" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.get_diff", return_value="diff content")
    @patch("prrev.cli.load_config")
    def test_config_model_reaches_the_provider(self, mock_config, mock_diff, mock_review):
        mock_config.return_value = _mock_config(model="claude-haiku-4-5")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["."])
        assert result.exit_code == 0
        llm = mock_review.call_args.args[0]
        assert llm.model == "claude-haiku-4-5"

    @patch("prrev.cli.load_config")
    def test_unknown_judge_rejected(self, mock_config):
        mock_config.return_value = _mock_config(openai_api_key="sk-oai")
        result = runner.invoke(app, [".", "--provider", "both", "--judge", "gemini"])
        assert result.exit_code == 2
        assert "unknown judge" in result.output

    @patch.dict("os.environ", {}, clear=True)
    @patch("prrev.cli.load_config")
    def test_both_needs_both_keys(self, mock_config):
        # env cleared so the providers real key fallback cant mask the error
        mock_config.return_value = _mock_config(openai_api_key=None)
        result = runner.invoke(app, [".", "--provider", "both"])
        assert result.exit_code == 2
        assert "OPENAI_API_KEY" in result.output


class TestGitHubUrl:
    @patch("prrev.cli.load_config")
    def test_missing_github_token_exits_2(self, mock_config):
        mock_config.return_value = _mock_config(github_token=None)
        result = runner.invoke(app, ["https://github.com/user/repo/pull/1"])
        assert result.exit_code == 2
        assert "GITHUB_TOKEN" in result.output

    @patch("prrev.cli.post_review", new_callable=AsyncMock)
    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.fetch_pr", new_callable=AsyncMock)
    @patch("prrev.cli.load_config")
    def test_post_hands_result_and_diff_to_github(
        self, mock_config, mock_fetch, mock_review, mock_post
    ):
        # post_review does the inline/body split against the reviewed diff
        mock_config.return_value = _mock_config(github_token="tok")
        mock_fetch.return_value = MagicMock(number=1, title="t", diff="diff --git a/x b/x\n")
        review = ReviewResult(items=[_warning_item()], summary="sum")
        mock_review.return_value = review
        result = runner.invoke(app, ["https://github.com/user/repo/pull/1", "--post"])
        assert result.exit_code == 0
        assert mock_post.call_args.args[3] is review
        assert mock_post.call_args.kwargs["diff"] == "diff --git a/x b/x\n"

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.fetch_pr", new_callable=AsyncMock)
    @patch("prrev.cli.load_config")
    def test_control_chars_in_pr_title_stripped(self, mock_config, mock_fetch, mock_review):
        # osc-8 hyperlink, ansi color and a bidi override in the title
        mock_config.return_value = _mock_config(github_token="tok")
        title = "fix \x1b]8;;http://evil\x07docs\x1b]8;;\x07 \x1b[31mred\u202e"
        mock_fetch.return_value = MagicMock(number=3, title=title, diff="diff --git a/x b/x\n")
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["https://github.com/user/repo/pull/3"])
        assert result.exit_code == 0
        assert "\x1b" not in result.output
        assert "\u202e" not in result.output
        assert "docs" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.fetch_pr", new_callable=AsyncMock)
    @patch("prrev.cli.load_config")
    def test_unknown_model_exits_2_on_pr(self, mock_config, mock_fetch, mock_review):
        mock_config.return_value = _mock_config(github_token="tok")
        mock_fetch.return_value = MagicMock(number=1, title="t", diff="diff --git a/x b/x\n")
        mock_review.side_effect = ModelNotFoundError("openai", "gpt-nope")
        result = runner.invoke(app, ["https://github.com/user/repo/pull/1"])
        assert result.exit_code == 2
        assert "error: model gpt-nope not found for provider openai" in result.output

    @patch("prrev.cli.review_diff", new_callable=AsyncMock)
    @patch("prrev.cli.fetch_pr", new_callable=AsyncMock)
    @patch("prrev.cli.load_config")
    def test_markup_in_pr_title_does_not_crash(self, mock_config, mock_fetch, mock_review):
        # pr title is attacker controlled, a bracket-tag-shaped title used to
        # crash the rich print with MarkupError before the review even ran
        mock_config.return_value = _mock_config(github_token="tok")
        pr = MagicMock(number=12, title="Fix the [/x] parser", diff="diff --git a/x b/x\n")
        mock_fetch.return_value = pr
        mock_review.return_value = _mock_review_result()
        result = runner.invoke(app, ["https://github.com/user/repo/pull/12"])
        assert result.exit_code == 0, result.exception
