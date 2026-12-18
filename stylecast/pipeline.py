"""The two Claude-backed stages: key-point extraction and styled rewrite."""

from __future__ import annotations

import sys

import anthropic

from .prompts import (  # noqa: F401  (parse_bullets is re-exported)
    EXTRACT_SYSTEM,
    parse_bullets,
    rewrite_system_blocks,
    rewrite_user_message,
)

DEFAULT_MODEL = "claude-opus-5-5"
# Server-side refusal fallback: if a safety classifier declines, the API
# reruns the request on Anthropic's recommended fallback model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def _call(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: list[dict] | str,
    user: str,
    effort: str,
    max_tokens: int = 64000,
) -> str:
    """Stream one request and return its text, failing loudly on refusals."""
    with client.beta.messages.stream(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "refusal":
        detail = ""
        if message.stop_details is not None:
            detail = f" ({message.stop_details.category}: {message.stop_details.explanation})"
        raise RuntimeError(f"The model declined the request{detail}.")
    if message.stop_reason == "max_tokens":
        print("warning: output hit max_tokens and may be cut off.", file=sys.stderr)

    text = "".join(block.text for block in message.content if block.type == "text")
    if not text.strip():
        raise RuntimeError("The model returned no text.")
    return text.strip()


def extract_points(
    draft: str,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    client: anthropic.Anthropic | None = None,
) -> list[str]:
    """Stage 1: turn a draft into a list of key points."""
    client = client or _client()
    text = _call(
        client,
        model=model,
        system=EXTRACT_SYSTEM,
        user=f"<draft>\n{draft}\n</draft>",
        effort=effort,
        max_tokens=32000,
    )
    points = parse_bullets(text)
    if not points:
        raise RuntimeError("Stage 1 returned no bullet points:\n" + text)
    return points


def rewrite_points(
    points: list[str],
    *,
    style_profile: str,
    style_sample: str,
    model: str = DEFAULT_MODEL,
    effort: str = "high",
    minutes: float | None = None,
    client: anthropic.Anthropic | None = None,
) -> str:
    """Stage 2: write a spoken script from the points in the sample's style."""
    client = client or _client()
    system = rewrite_system_blocks(style_profile, style_sample)
    user = rewrite_user_message(points, minutes)
    return _call(client, model=model, system=system, user=user, effort=effort)
