# single command cli, typer runs the lone command directly so options
# parse on either side of the target

import asyncio
from pathlib import Path

import typer
from rich.console import Console

from prrev import __version__
from prrev.config import load_config
from prrev.diff import line_index
from prrev.formatter import print_review, terminal_safe, to_markdown
from prrev.git import find_repo_root, get_diff
from prrev.github import fetch_pr, parse_pr_url, post_review
from prrev.llm.anthropic import AnthropicProvider
from prrev.llm.base import ModelNotFoundError, ReviewItem
from prrev.llm.ensemble import EnsembleProvider
from prrev.llm.openai import OpenAIProvider
from prrev.reviewer import review_diff

app = typer.Typer(add_completion=False)
console = Console()


def _fail(message: str, *, debug: bool) -> None:
    # only call from inside an except block. --debug swaps the one-line
    # message for the real traceback
    if debug:
        raise
    console.print(message, style="red")
    raise typer.Exit(2) from None


def _is_github_url(target: str) -> bool:
    return target.startswith("https://github.com/") and "/pull/" in target


def _print_items(items: list[ReviewItem]) -> None:
    for item in items:
        location = item.file if item.line is None else f"{item.file}:{item.line}"
        console.print(
            terminal_safe(f"  {item.severity.upper()} {location}: {item.summary}"),
            markup=False,
        )


def _version_callback(value: bool) -> None:
    # eager so --version prints and exits before the required target arg
    if value:
        console.print(f"prrev {__version__}")
        raise typer.Exit(0)


# provider name -> (class, config field holding its api key)
PROVIDERS = {
    "openai": (OpenAIProvider, "openai_api_key"),
    "anthropic": (AnthropicProvider, "anthropic_api_key"),
}


def _make_provider(name: str, model: str | None, cfg):
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider: {name}")
    cls, key_field = PROVIDERS[name]
    kwargs = {"api_key": getattr(cfg, key_field)}
    if model:
        kwargs["model"] = model
    return cls(**kwargs)


def _make_ensemble(models: dict[str, str], cfg, judge: str | None):
    # every provider reviews (on its own model), one of them reconciles
    members = {p: _make_provider(p, models.get(p), cfg) for p in ("anthropic", "openai")}
    judge_name = judge or "anthropic"
    if judge_name not in members:
        raise ValueError(f"unknown judge: {judge_name}")
    return EnsembleProvider(list(members.values()), judge=members[judge_name])


def _parse_models(values: list[str]) -> tuple[str | None, dict[str, str]]:
    # --model takes a bare name for a single provider, or repeated
    # provider=model pairs for the ensemble
    bare = None
    per_provider: dict[str, str] = {}
    for value in values:
        if "=" in value:
            name, _, model = value.partition("=")
            if name not in PROVIDERS:
                raise ValueError(f"unknown provider in --model: {name}")
            if not model:
                raise ValueError(f"empty model in --model: {value}")
            per_provider[name] = model
        elif bare is not None:
            raise ValueError("pass --model once, or use provider=model pairs")
        else:
            bare = value
    if bare and per_provider:
        raise ValueError("dont mix bare and provider=model --model values")
    return bare, per_provider


def _resolve_models(prov: str, cli_bare: str | None, cli_map: dict[str, str], cfg) -> dict:
    # per-provider model choice, most specific wins:
    # cli pair > cli bare (single only) > config <provider>_model >
    # config generic model (single only) > provider default (None)
    names = ("anthropic", "openai") if prov == "both" else (prov,)
    resolved: dict[str, str | None] = {}
    for name in names:
        model = cli_map.get(name)
        if model is None and prov != "both":
            model = cli_bare
        if model is None:
            model = getattr(cfg, f"{name}_model", None)
        if model is None and prov != "both":
            model = cfg.model
        resolved[name] = model
    return resolved


async def _run(
    target: str,
    cfg,
    llm,
    *,
    post: bool,
    owner: str | None = None,
    repo: str | None = None,
    number: int | None = None,
):
    # fetch diff
    if _is_github_url(target):
        pr = await fetch_pr(owner, repo, number, cfg.github_token)
        diff = pr.diff
        # title is attacker controlled, keep escape sequences off the terminal
        console.print(
            f"reviewing PR #{pr.number}: {terminal_safe(pr.title)}",
            style="bold",
            markup=False,
        )
    else:
        raise RuntimeError("_run should not be called for local diffs")

    result = await review_diff(llm, diff, max_items=cfg.max_items)

    if post:
        # post_review checks findings against the diff and neutralizes all
        # posted text, everything going to github goes thru there
        await post_review(owner, repo, number, result, cfg.github_token, diff=diff)
        console.print("\nreview posted to PR", style="bold green")

    return diff, result


@app.command()
def main(
    target: str = typer.Argument(..., help="Local repo path or GitHub PR URL"),
    commit: str | None = typer.Option(None, help="Review a specific commit"),
    commit_range: str | None = typer.Option(
        None,
        "--range",
        help="Review a commit range (abc..def)",
    ),
    staged: bool = typer.Option(False, help="Review only staged changes"),
    provider: str | None = typer.Option(None, help="LLM provider: anthropic, openai, or both"),
    model: list[str] | None = typer.Option(  # noqa: B008, how typer options work
        None,
        help="Model override, or repeated provider=model pairs with --provider both",
    ),
    judge: str | None = typer.Option(
        None,
        help="Which provider reconciles when --provider both (default anthropic)",
    ),
    post: bool = typer.Option(False, help="Post review as GitHub PR comment"),
    output: str | None = typer.Option(None, help="Write review to markdown file"),
    fail_on: str | None = typer.Option(
        None,
        help="Exit 1 if issues at this severity or above, or if part of the diff went unreviewed",
    ),
    allow_partial: bool = typer.Option(
        False,
        help="With --fail-on, don't fail just because part of the diff went unreviewed",
    ),
    debug: bool = typer.Option(False, help="Show full tracebacks instead of short errors"),
    version: bool = typer.Option(  # noqa: B008, how typer options work
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit",
    ),
) -> None:
    # validate --fail-on early. tuple keeps the error message order stable
    valid_severities = ("critical", "warning", "suggestion")
    if fail_on and fail_on not in valid_severities:
        msg = f"error: --fail-on must be one of: {', '.join(valid_severities)}"
        console.print(msg, style="red")
        raise typer.Exit(2)
    if allow_partial and not fail_on:
        console.print("error: --allow-partial only applies with --fail-on", style="red")
        raise typer.Exit(2)

    # mode flags pick one diff source, so combinations are rejected up front
    is_url = _is_github_url(target)
    mode_flags = [
        name
        for name, value in (("--commit", commit), ("--range", commit_range), ("--staged", staged))
        if value
    ]
    if len(mode_flags) > 1:
        console.print(f"error: {' and '.join(mode_flags)} are mutually exclusive", style="red")
        raise typer.Exit(2)
    if is_url and mode_flags:
        console.print(f"error: {mode_flags[0]} only applies to local repos", style="red")
        raise typer.Exit(2)
    if post and not is_url:
        console.print("error: --post requires a github pr url target", style="red")
        raise typer.Exit(2)

    # cli flags override config, config fills in defaults. repo config lives
    # at the repo root, which may be above the target path
    repo_path = None
    if not is_url:
        repo_path = find_repo_root(target) or target
    try:
        cfg = load_config(repo_path=repo_path)
    except ValueError as e:
        # also covers TOMLDecodeError from a malformed config file
        _fail(f"error: invalid config: {e}", debug=debug)
    prov = provider or cfg.provider

    if judge and prov != "both":
        console.print("error: --judge only applies to --provider both", style="red")
        raise typer.Exit(2)

    try:
        bare_model, model_map = _parse_models(model or [])
    except ValueError as e:
        _fail(f"error: {e}", debug=debug)
    if prov == "both" and bare_model:
        console.print(
            "error: --model needs provider=model pairs with --provider both "
            "(e.g. --model anthropic=claude-haiku-4-5)",
            style="red",
        )
        raise typer.Exit(2)
    if prov != "both" and model_map:
        console.print("error: provider=model pairs only apply to --provider both", style="red")
        raise typer.Exit(2)
    # generic model cant apply in ensemble mode, say so instead of dropping it
    if prov == "both" and cfg.model and not model_map:
        console.print(
            "note: [llm] model is ignored with provider=both, use anthropic_model / openai_model",
            style="dim",
        )

    models = _resolve_models(prov, bare_model, model_map, cfg)

    # pick provider
    try:
        if prov == "both":
            llm = _make_ensemble(models, cfg, judge)
        else:
            llm = _make_provider(prov, models.get(prov), cfg)
    except ValueError as e:
        _fail(f"error: {e}", debug=debug)

    # route based on target type
    if is_url:
        if not cfg.github_token:
            console.print("error: GITHUB_TOKEN not set", style="red")
            raise typer.Exit(2)
        try:
            owner, repo, number = parse_pr_url(target)
        except ValueError as e:
            _fail(f"error: {e}", debug=debug)

        try:
            diff, result = asyncio.run(
                _run(
                    target,
                    cfg,
                    llm,
                    post=post,
                    owner=owner,
                    repo=repo,
                    number=number,
                )
            )
        except (ValueError, ModelNotFoundError) as e:
            _fail(f"error: {e}", debug=debug)
        except Exception as e:
            _fail(f"error: review failed: {e}", debug=debug)
    else:
        try:
            diff = get_diff(
                target,
                commit=commit,
                commit_range=commit_range,
                staged=staged,
            )
        except ValueError as e:
            _fail(f"error: {e}", debug=debug)

        try:
            result = asyncio.run(
                review_diff(llm, diff, max_items=cfg.max_items),
            )
        except ModelNotFoundError as e:
            _fail(f"error: {e}", debug=debug)
        except Exception as e:
            _fail(f"error: review failed: {e}", debug=debug)

    # count files in the diff for the header. only header lines count,
    # added content can legitimately contain the same text
    file_count = sum(1 for line in diff.splitlines() if line.startswith("diff --git "))
    print_review(result, file_count=file_count, line_index=line_index(diff))

    # markdown output
    if output:
        out_path = Path(output).resolve()
        if not out_path.parent.is_dir():
            console.print(
                f"error: directory does not exist: {out_path.parent}",
                style="red",
            )
            raise typer.Exit(2)
        out_path.write_text(to_markdown(result), encoding="utf-8")
        console.print(f"\nreview written to {output}", style="dim")

    # exit code based on --fail-on threshold. gate_items count too: findings
    # cut by max_items and the raw ensemble reviews behind the judges merge
    if fail_on:
        severity_rank = {"critical": 0, "warning": 1, "suggestion": 2}
        threshold = severity_rank[fail_on]

        def over(items: list[ReviewItem]) -> list[ReviewItem]:
            return [
                i for i in items if not i.notice and severity_rank.get(i.severity, 2) <= threshold
            ]

        if over(result.items):
            raise typer.Exit(1)
        hidden = over(result.gate_items)
        if hidden:
            console.print(
                f"\n--fail-on {fail_on}: {len(hidden)} finding(s) not shown above count "
                "(cut by max_items, or downgraded or dropped by the ensemble judge):",
                style="yellow",
                markup=False,
            )
            _print_items(hidden)
            raise typer.Exit(1)

        # tool notices (skipped file or hunk, failed chunk, degraded ensemble)
        # mean part of the diff went unreviewed. fail closed, otherwise padding
        # a hunk past the context window would get it thru ci unread
        notices = [i for i in result.items + result.gate_items if i.notice]
        if notices and not allow_partial:
            console.print(
                f"\n--fail-on: review incomplete ({len(notices)} tool notice(s)), failing. "
                "pass --allow-partial to accept a partial review",
                style="red",
                markup=False,
            )
            _print_items(notices)
            raise typer.Exit(1)
