"""Command-line entry point.

    python -m stylecast --input draft.txt --output script.txt
    python -m stylecast --input draft.txt --output prompt.txt --prompt-only
    python -m stylecast --input script.txt --output output.txt --local-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import linter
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
    p.add_argument("--model", default=None, help="Claude model ID (default: claude-opus-5-5)")
    p.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        default="high",
        help="reasoning effort for the rewrite stage (default: high)",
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

    # Imported here so the no-API modes work without the anthropic package.
    import anthropic

    from . import pipeline

    model = args.model or pipeline.DEFAULT_MODEL
    client = anthropic.Anthropic()

    try:
        if args.points_in:
            points = pipeline.parse_bullets(_read(args.points_in, "points file"))
            if not points:
                sys.exit(f"error: no bullet points found in {args.points_in}")
            log(f"Stage 1 skipped: loaded {len(points)} points from {args.points_in}")
        else:
            log("Stage 1: extracting key points...")
            points = pipeline.extract_points(draft, model=model, client=client)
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
        script = pipeline.rewrite_points(
            points,
            style_profile=profile,
            style_sample=sample,
            model=model,
            effort=args.effort,
            minutes=args.minutes,
            client=client,
        )
    except anthropic.AuthenticationError:
        sys.exit("error: no valid Anthropic credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        sys.exit("error: rate limited by the Anthropic API after retries; try again later.")
    except anthropic.APIStatusError as e:
        sys.exit(f"error: Anthropic API returned {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("error: could not reach the Anthropic API; check your network.")
    except RuntimeError as e:
        sys.exit(f"error: {e}")

    if not args.no_lint:
        script, report = linter.lint(script, max_repeats=args.max_transition_repeats)
        log(report.summary())

    args.output.write_text(script if script.endswith("\n") else script + "\n", encoding="utf-8")
    log(f"Wrote {args.output} ({len(script.split())} words)")
    if not args.quiet:
        _print_result(script, sample)
    return 0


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
