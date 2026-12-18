"""Command-line entry point.

    python -m stylecast --input draft.txt --output script.txt
    python -m stylecast --input draft.txt --output prompt.txt --prompt-only
    python -m stylecast --input script.txt --output output.txt --local-only
    python -m stylecast --input draft.txt --output script.txt --ollama
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import linter
from .prompts import parse_bullets
from .style import build_profile

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STYLE = REPO_ROOT / "Sample"


def _read(path: Path, what: str) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        sys.exit(f"error: cannot read {what} {path}: {e.strerror}")
    if not text.strip():
        sys.exit(f"error: {what} {path} is empty")
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stylecast",
        description=(
            "Two-stage style transfer. Stage 1 extracts key points from a draft; "
            "stage 2 rewrites them as a spoken presentation script in the voice of a "
            "writing sample; a regex linter then cleans the result."
        ),
    )
    p.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="draft to transform (with --local-only: an already-written script to lint)",
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="where to write the result; with --prompt-only, '-' prints the prompt to stdout",
    )
    p.add_argument(
        "--style",
        "-s",
        type=Path,
        default=DEFAULT_STYLE,
        help=f"writing sample to imitate (default: {DEFAULT_STYLE.name} in the repo root)",
    )
    p.add_argument(
        "--ollama",
        action="store_true",
        help="run both stages on a local Ollama server instead of the Claude API (no API key)",
    )
    p.add_argument(
        "--model",
        default=None,
        help="model name (default: claude-opus-5-5, or qwen2.5:7b with --ollama)",
    )
    p.add_argument(
        "--ollama-host",
        default=None,
        help="Ollama server URL (default: $OLLAMA_HOST, else http://localhost:11434)",
    )
    p.add_argument(
        "--ollama-timeout",
        type=float,
        default=900,
        help="seconds to wait for each Ollama reply (default: 900)",
    )
    p.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        default="high",
        help="Claude only: reasoning effort for the rewrite stage (default: high)",
    )
    p.add_argument("--minutes", type=float, help="target speaking length in minutes")
    p.add_argument("--points-out", type=Path, help="also save the stage 1 bullet points here")
    p.add_argument(
        "--points-in",
        type=Path,
        help="skip stage 1 and read bullet points from this file instead",
    )
    p.add_argument(
        "--max-transition-repeats",
        type=int,
        default=2,
        help="times a sentence-opening transition like 'However,' may repeat (default: 2)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--points-only",
        action="store_true",
        help="run stage 1 only and write the bullet points to --output",
    )
    mode.add_argument(
        "--local-only",
        "--rewrite-file",
        "--lint-only",
        dest="local_only",
        action="store_true",
        help=(
            "no API: treat --input as an already-written script, lint it, save it to "
            "--output, and print the style comparison against the sample"
        ),
    )
    mode.add_argument(
        "--prompt-only",
        action="store_true",
        help=(
            "no API: write the exact Stage 2 prompt (style profile and sample embedded) to "
            "--output for use with any LLM; uses --points-in if given, else the draft itself"
        ),
    )
    mode.add_argument(
        "--no-lint", action="store_true", help="write the stage 2 output without linting"
    )
    p.add_argument(
        "--show-profile",
        action="store_true",
        help="print the measured style profile to stderr",
    )
    p.add_argument("--quiet", "-q", action="store_true", help="suppress progress messages")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = (lambda *_: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr))

    if args.ollama and (args.local_only or args.prompt_only):
        sys.exit("error: --ollama runs the model; it can't be combined with --local-only or --prompt-only")

    draft = _read(args.input, "input")

    if args.local_only:
        sample = _read(args.style, "style sample")
        cleaned, lint_report = linter.lint(draft, max_repeats=args.max_transition_repeats)
        args.output.write_text(cleaned, encoding="utf-8")
        log(lint_report.summary())
        log(f"Wrote {args.output} ({len(cleaned.split())} words)")
        if not args.quiet:
            _print_result(cleaned, sample)
        return 0

    if args.prompt_only:
        return _write_prompt(args, draft, log)

    if args.ollama:
        from .ollama import DEFAULT_MODEL as OLLAMA_DEFAULT

        log(f"Using Ollama model {args.model or OLLAMA_DEFAULT} (no API key needed).")
        stages, errors = _ollama_backend(args)
    else:
        stages, errors = _claude_backend(args)
    extract, rewrite = stages

    try:
        if args.points_in:
            points = parse_bullets(_read(args.points_in, "points file"))
            if not points:
                sys.exit(f"error: no bullet points found in {args.points_in}")
            log(f"Stage 1 skipped: loaded {len(points)} points from {args.points_in}")
        else:
            log("Stage 1: extracting key points...")
            points = extract(draft)
            log(f"Stage 1: {len(points)} key points")

        bullet_text = "\n".join(f"- {p}" for p in points) + "\n"
        if args.points_out:
            args.points_out.write_text(bullet_text, encoding="utf-8")
            log(f"Saved points to {args.points_out}")
        if args.points_only:
            args.output.write_text(bullet_text, encoding="utf-8")
            log(f"Wrote {args.output}")
            return 0

        sample = _read(args.style, "style sample")
        profile = build_profile(sample).render()
        if args.show_profile:
            log(profile)

        log("Stage 2: rewriting in the sample's style...")
        script = rewrite(points, profile, sample)
    except errors as e:
        sys.exit(f"error: {_describe_error(e)}")

    if not args.no_lint:
        script, report = linter.lint(script, max_repeats=args.max_transition_repeats)
        log(report.summary())

    args.output.write_text(script if script.endswith("\n") else script + "\n", encoding="utf-8")
    log(f"Wrote {args.output} ({len(script.split())} words)")
    if not args.quiet:
        _print_result(script, sample)
    return 0


def _ollama_backend(args: argparse.Namespace):
    """Stage functions that call a local Ollama server, plus the errors they raise."""
    from . import ollama

    conn = {
        "model": args.model or ollama.DEFAULT_MODEL,
        "host": args.ollama_host,
        "timeout": args.ollama_timeout,
    }

    def extract(draft: str) -> list[str]:
        return ollama.extract_points(draft, **conn)

    def rewrite(points: list[str], profile: str, sample: str) -> str:
        return ollama.rewrite_points(
            points, style_profile=profile, style_sample=sample, minutes=args.minutes, **conn
        )

    return (extract, rewrite), (RuntimeError,)


def _claude_backend(args: argparse.Namespace):
    """Stage functions that call the Claude API, plus the errors they raise."""
    # Imported here so the other modes work without the anthropic package.
    import anthropic

    from . import pipeline

    model = args.model or pipeline.DEFAULT_MODEL
    client = anthropic.Anthropic()

    def extract(draft: str) -> list[str]:
        return pipeline.extract_points(draft, model=model, client=client)

    def rewrite(points: list[str], profile: str, sample: str) -> str:
        return pipeline.rewrite_points(
            points,
            style_profile=profile,
            style_sample=sample,
            model=model,
            effort=args.effort,
            minutes=args.minutes,
            client=client,
        )

    return (extract, rewrite), (anthropic.APIError, RuntimeError)


def _describe_error(e: Exception) -> str:
    """Turn a backend failure into one actionable line."""
    try:
        import anthropic
    except ImportError:
        return str(e)
    if isinstance(e, anthropic.AuthenticationError):
        return (
            "no valid Anthropic credentials. Run `ant auth login`, set ANTHROPIC_API_KEY, "
            "or use --ollama or --prompt-only instead."
        )
    if isinstance(e, anthropic.RateLimitError):
        return "rate limited by the Anthropic API after retries; try again later."
    if isinstance(e, anthropic.APIStatusError):
        return f"Anthropic API returned {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "could not reach the Anthropic API; check your network."
    return str(e)


def _print_result(script: str, sample: str) -> None:
    """Print the script, then how its style measures against the sample."""
    from .compare import measure, report

    print("\n" + script.strip() + "\n")
    print(report(measure(script), measure(sample)))


def _write_prompt(args: argparse.Namespace, draft: str, log) -> int:
    """Write the Stage 2 prompt for use with any LLM. Needs no API key."""
    from . import prompts

    sample = _read(args.style, "style sample")
    profile = build_profile(sample).render()
    if args.show_profile:
        log(profile)

    system = prompts.rewrite_system_blocks(profile, sample)
    if args.points_in:
        points = prompts.parse_bullets(_read(args.points_in, "points file"))
        if not points:
            sys.exit(f"error: no bullet points found in {args.points_in}")
        user = prompts.rewrite_user_message(points, args.minutes)
        source = f"{len(points)} key points from {args.points_in}"
    else:
        user = prompts.rewrite_user_message_from_draft(draft, args.minutes)
        source = f"the draft in {args.input} (key-point extraction folded into the prompt)"

    text = prompts.render_prompt(system, user)
    if str(args.output) == "-":
        sys.stdout.write(text)
    else:
        args.output.write_text(text, encoding="utf-8")
        log(f"Wrote Stage 2 prompt to {args.output} ({len(text.split())} words), built from {source}.")
        log(
            "Paste it into any LLM (the SYSTEM PROMPT part as the system/instructions if the "
            "tool has that field), save the reply, then run:\n"
            f"  python -m stylecast --input <reply.txt> --output output.txt --local-only"
        )
    return 0
