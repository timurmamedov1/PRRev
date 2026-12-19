# orchestrator, takes diff + provider, returns structured review
# auto-chunks when diff exceeds 80% of the providers context window

import asyncio
import re

from prrev.diff import escape_hidden_chars, find_hidden_chars
from prrev.llm.base import LLMProvider, ModelNotFoundError, ReviewItem, ReviewResult

DIFF_HEADER = "diff --git "

_HEADER_PATH = re.compile(r"^diff --git a/.* b/(.*)$")


def _path_from_header(header_line: str) -> str:
    # pull the new-side path out of a "diff --git a/x b/x" header so
    # warnings show a filename instead of the raw header
    m = _HEADER_PATH.match(header_line)
    return m.group(1) if m else header_line


# chunk when diff uses more than 80% of the providers max input tokens
CHUNK_THRESHOLD = 0.8

# dont fire every chunk at the api at once, big diffs would trip rate limits
MAX_CONCURRENT_REVIEWS = 5


def _byte_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _split_file_chunk(chunk: str) -> tuple[str, list[str]]:
    # split a single-file diff into its header block (diff --git, index,
    # ---/+++ lines) and its @@ hunks
    header_lines: list[str] = []
    hunks: list[str] = []
    current: list[str] | None = None

    for line in chunk.splitlines(keepends=True):
        if line.startswith("@@"):
            if current is not None:
                hunks.append("".join(current))
            current = [line]
        elif current is None:
            header_lines.append(line)
        else:
            current.append(line)
    if current is not None:
        hunks.append("".join(current))

    return "".join(header_lines), hunks


def _batch_hunks(header: str, hunks: list[str], threshold: int) -> tuple[list[str], int]:
    # greedily pack hunks into standalone diffs under the byte threshold,
    # re-attaching the header so each batch parses as a complete file diff.
    # bytes upper-bound tokens, so a byte-packed batch always fits the model.
    # hunks too big even on their own are counted as skipped
    batches: list[str] = []
    current: list[str] = []
    current_size = _byte_len(header)
    skipped = 0

    for hunk in hunks:
        hunk_size = _byte_len(hunk)
        if _byte_len(header) + hunk_size > threshold:
            skipped += 1
            continue
        if current and current_size + hunk_size > threshold:
            batches.append(header + "".join(current))
            current = []
            current_size = _byte_len(header)
        current.append(hunk)
        current_size += hunk_size
    if current:
        batches.append(header + "".join(current))

    return batches, skipped


def _split_by_file(diff: str) -> list[str]:
    chunks = []
    current: list[str] = []

    for line in diff.splitlines(keepends=True):
        if line.startswith(DIFF_HEADER) and current:
            chunks.append("".join(current))
            current = []
        current.append(line)

    if current:
        chunks.append("".join(current))

    return chunks


async def review_diff(
    provider: LLMProvider,
    diff: str,
    *,
    max_items: int = 20,
) -> ReviewResult:
    if max_items < 1:
        raise ValueError(f"max_items must be positive, got {max_items}")

    if not diff.strip():
        raise ValueError("empty diff")

    # hidden unicode is a finding in its own right (trojan source, invisible
    # instructions) and the model only ever sees it escaped. escaping adds no
    # newlines, so line numbers in model findings still line up
    hidden = find_hidden_chars(diff)
    diff = escape_hidden_chars(diff)

    threshold = int(provider.max_input_tokens * CHUNK_THRESHOLD)

    # utf-8 byte count is a safe upper bound on tokens bc tokenizers use
    # byte-level bpe, no token encodes less than 1 byte. when the diff
    # clearly fits we can skip the count_tokens call, which for anthropic
    # is a network round-trip on every review
    if _byte_len(diff) <= threshold or (await provider.count_tokens(diff)) <= threshold:
        result = await provider.review(diff)
        result.items[:0] = hidden
        return _truncate(result, max_items)

    # diff is too big, split by file and review in parallel
    file_diffs = _split_by_file(diff)

    # files that individually exceed the threshold get reviewed in hunk
    # batches. same byte-length shortcut so we dont call count_tokens for
    # every small chunk
    reviewable = []
    partial_files = []  # (path, oversized hunk count)
    skipped_files = []
    for chunk in file_diffs:
        if _byte_len(chunk) <= threshold or (await provider.count_tokens(chunk)) <= threshold:
            reviewable.append(chunk)
            continue
        path = _path_from_header(chunk.split("\n", 1)[0])
        header, hunks = _split_file_chunk(chunk)
        batches, skipped_hunks = _batch_hunks(header, hunks, threshold)
        reviewable.extend(batches)
        if not batches:
            skipped_files.append(path)
        elif skipped_hunks:
            partial_files.append((path, skipped_hunks))

    # review chunks in parallel. one chunk failing shouldnt sink the others,
    # so failures are collected and surfaced as warnings on the merged result
    sem = asyncio.Semaphore(MAX_CONCURRENT_REVIEWS)

    async def _review_chunk(chunk: str) -> ReviewResult:
        async with sem:
            return await provider.review(chunk)

    results = await asyncio.gather(
        *[_review_chunk(d) for d in reviewable],
        return_exceptions=True,
    )

    ok_results: list[ReviewResult] = []
    failed_chunks: list[tuple[str, Exception]] = []
    for chunk, res in zip(reviewable, results, strict=True):
        if isinstance(res, ReviewResult):
            ok_results.append(res)
        elif isinstance(res, ModelNotFoundError):
            # wrong model id, every chunk fails the same way. report it
            # instead of a pile of "file not reviewed" notices
            raise res
        elif isinstance(res, Exception):
            failed_chunks.append((chunk, res))
        else:
            # cancellation and other BaseExceptions still propagate
            raise res

    merged = _merge_results(ok_results)

    for chunk, exc in failed_chunks:
        merged.items.append(
            ReviewItem(
                severity="warning",
                file=_path_from_header(chunk.split("\n", 1)[0]),
                line=None,
                summary="file not reviewed, provider call failed",
                explanation=f"reviewing this files diff failed: {exc}",
                notice=True,
            )
        )

    for path, skipped_hunks in partial_files:
        merged.items.append(
            ReviewItem(
                severity="warning",
                file=path,
                line=None,
                summary=f"partially reviewed, {skipped_hunks} oversized hunk(s) skipped",
                explanation=(
                    "some hunks exceeded the models token limit on their own and were not reviewed."
                ),
                notice=True,
            )
        )

    # add warnings for skipped files
    for skipped in skipped_files:
        merged.items.append(
            ReviewItem(
                severity="warning",
                file=skipped,
                line=None,
                summary="file skipped, too large for context window",
                explanation="this files diff exceeded the models token limit and was not reviewed.",
                notice=True,
            )
        )

    merged.items[:0] = hidden
    return _truncate(merged, max_items)


def _merge_results(results: list[ReviewResult]) -> ReviewResult:
    all_items: list[ReviewItem] = []
    gate_items: list[ReviewItem] = []
    summaries: list[str] = []

    for r in results:
        all_items.extend(r.items)
        gate_items.extend(r.gate_items)
        if r.summary:
            summaries.append(r.summary)

    summary = " ".join(summaries) if summaries else "No issues found."
    return ReviewResult(items=all_items, summary=summary, gate_items=gate_items)


def _truncate(result: ReviewResult, max_items: int) -> ReviewResult:
    if len(result.items) <= max_items:
        return result

    # keep criticals first, then warnings, drop suggestions
    severity_order = {"critical": 0, "warning": 1, "suggestion": 2}
    sorted_items = sorted(result.items, key=lambda i: severity_order.get(i.severity, 2))
    # dropped items still count for --fail-on, so a flood of low-value
    # findings cant push a skipped-hunk notice out of the gate
    return ReviewResult(
        items=sorted_items[:max_items],
        summary=result.summary,
        gate_items=result.gate_items + sorted_items[max_items:],
    )
