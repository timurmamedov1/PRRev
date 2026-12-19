# PRRev

[![tests](https://github.com/timurmamedov1/PRRev/actions/workflows/tests.yml/badge.svg)](https://github.com/timurmamedov1/PRRev/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/prrev)](https://pypi.org/project/prrev/)

A CLI tool that reviews code diffs using LLMs. Point it at a local repo or a GitHub PR URL. It sends the diff to Claude or GPT and outputs a structured review with severity ratings, file references, and line numbers.

## Install

```bash
pip install prrev
```

Requires Python 3.10+.

## Usage

```bash
# review uncommitted changes
prrev .

# review only staged changes
prrev . --staged

# review a specific commit
prrev . --commit abc123

# review a commit range
prrev . --range abc123..def456

# review a GitHub PR
prrev https://github.com/user/repo/pull/42

# post review as inline PR comments
prrev https://github.com/user/repo/pull/42 --post

# write review to a markdown file
prrev . --output review.md

# fail in CI if there are warnings or worse, or if part of the diff went unreviewed
prrev . --fail-on warning

# same, but accept a partial review (skipped or failed chunks) as long as nothing was found
prrev . --fail-on warning --allow-partial

# review with both providers and reconcile the findings
prrev . --provider both

# show full tracebacks instead of short errors
prrev . --debug

# print the version
prrev --version
```

Note: brand new files don't appear in the diff until you `git add` them. PRRev will tell you when untracked files are being left out.

## Configuration

Set API keys as environment variables:

```bash
export ANTHROPIC_API_KEY=YOUR_ANTHROPIC_KEY
export OPENAI_API_KEY=YOUR_OPENAI_KEY
export GITHUB_TOKEN=YOUR_GITHUB_TOKEN
```

Or use a config file at `~/.config/prrev/config.toml`:

```toml
[llm]
provider = "anthropic"
model = "claude-sonnet-5-5"         # used in single-provider mode
anthropic_model = "claude-opus-5-5" # per-provider, used in ensemble mode
openai_model = "gpt-6.2-sol"
anthropic_api_key = "YOUR_ANTHROPIC_KEY"

[github]
token = "YOUR_GITHUB_TOKEN"

[review]
max_items = 20
```

`model` is the single-provider default. For ensemble mode (`provider = "both"`), set `anthropic_model` and `openai_model` instead, `model` doesn't apply there.

You can also put a `.prrev.toml` in your repo root for per-project settings. API keys are ignored in repo config for security. They only load from env vars or the global config.

Precedence: CLI flags > env vars > repo config > global config > defaults.

`--post` needs a `GITHUB_TOKEN` that can write PR comments: a fine-grained personal access token (PAT) with **Pull requests: write**, or a classic PAT with the `repo` scope. A read-only token can fetch and review a PR but not post comments.

## Providers

```bash
# use claude (default)
prrev . --provider anthropic

# use openai
prrev . --provider openai

# override the model
prrev . --provider anthropic --model claude-fable-5-2
```

### Models you can use

**Anthropic:**

| Model | ID |
|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` (default) |
| Claude Fable 5.2 | `claude-fable-5-2` |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` |
| Claude Haiku 5.5 | `claude-haiku-5-5` |

**OpenAI:**

| Model | ID |
|---|---|
| GPT-6.3 Astra | `gpt-6.3-astra` |
| GPT-6.2 Sol | `gpt-6.2-sol` (default) |
| GPT-6.1 Terra | `gpt-6.1-terra` (balanced) |
| GPT-6 Luna | `gpt-6-luna` (cheaper) |

### Ensemble mode

Review with both providers at once and have one of them reconcile the results into a single review:

```bash
# both models review, claude reconciles (default judge)
prrev . --provider both

# pick the judge
prrev . --provider both --judge openai

# choose each provider's model
prrev . --provider both --model anthropic=claude-sonnet-5-5 --model openai=gpt-6.1-terra
```

Findings flagged by both models are marked as higher confidence. If one provider fails, the review degrades to a single-model review with a notice instead of failing. The output shows the judge's merged review, but `--fail-on` also checks every finding from both raw reviews, so a finding from either model still fails CI even if the judge drops it. Ensemble mode needs both API keys set and costs roughly double a single review, plus one reconciliation call per chunk.

## How It Works

The diff is sent to the LLM using each provider's structured output mechanism: Anthropic's strict tool use and OpenAI's `response_format` with a strict JSON schema. The response matches the expected structure at the API level without fragile JSON text parsing. If a Claude model answers without calling the tool, PRRev retries once and then reports an error. Refusals and responses cut off at the output limit are reported as errors too.

For large diffs, PRRev automatically chunks by file based on actual token counts (not character estimates) and reviews each chunk in parallel. A single file too large for the context window is split further into hunk batches, so even oversized files get reviewed. Results are merged and truncated by severity: suggestions are dropped first, then warnings. Findings cut from the output still count toward `--fail-on`.

### Untrusted PRs

The diff is written by whoever opened the PR, so PRRev treats it, and everything the model says about it, as untrusted:

- Invisible Unicode in added lines (bidi controls like U+202E, zero-width characters, tag characters) is reported as a critical finding with file and line, and the model sees it as visible `<U+XXXX>` escapes. A byte order mark at the very start of a file is allowed.
- With `--post`, only findings on lines that are really in the diff become inline comments. The rest go into the review body.
- Everything posted is neutralized: @mentions can't ping anyone, links, images and raw HTML don't render, URLs are defanged, and the length stays under GitHub's limit.
- Control characters and bidi controls are stripped from model output and the PR title before they reach your terminal.
- The diff is wrapped in a random tag and the model is told it's data and not to be treated as instructions. This does make prompt injection harder but can't completely rule it out, which is why the checks above don't rely on the model.

## Exit Codes

- `0:` review completed, no issues at or above `--fail-on` threshold
- `1:` issues found at or above `--fail-on` threshold, or (with `--fail-on`) part of the diff went unreviewed
- `2:` tool error (missing API key, unknown model, invalid args, network failure)

With `--fail-on`, a review that couldn't cover the whole diff fails closed: any tool notice (a file or hunk skipped for size, a failed or refused chunk, a degraded ensemble) exits `1`, whatever the threshold. Pass `--allow-partial` to accept partial reviews and fail only on findings. Without `--fail-on`, notices are just shown as warnings. Findings from the hidden Unicode check count like any other critical finding.

## Stack

- **Typer:** CLI framework
- **Rich:** terminal output with colored severity panels
- **GitPython:** local diff extraction
- **httpx:** GitHub API (fetch PR diffs, post inline comments)
- **Anthropic SDK:** Claude API with tool use for structured output
- **OpenAI SDK:** GPT API with structured output
- **tiktoken:** token counting for OpenAI
