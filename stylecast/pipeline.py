"""The two Claude-backed stages: key-point extraction and styled rewrite."""

from __future__ import annotations

import re
import sys

import anthropic

DEFAULT_MODEL = "claude-opus-5-5"
# Server-side refusal fallback: if a safety classifier declines, the API
# reruns the request on Anthropic's recommended fallback model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

EXTRACT_SYSTEM = """You distill drafts into their key points for a speaker.

Read the draft and list every distinct claim, argument, piece of evidence, example,
quotation, statistic, and conclusion it contains, in the order the draft presents them.

Rules:
- One idea per bullet. Start each bullet with "- ".
- Keep names, numbers, dates, quotations, and citations exactly as written.
- Do not add facts, opinions, or examples that are not in the draft.
- Write each bullet as a plain, complete statement, not a fragment.
- Output only the bullet list: no heading, preamble, or closing remark."""

REWRITE_SYSTEM = """You are a speechwriter who ghostwrites in one specific writer's voice.

Below is (1) a measured profile of that writer's style and (2) the full writing sample it
was measured from. Your job is to turn a list of key points into a spoken presentation
script that sounds as though this writer wrote it to read aloud.

Match the writer, not a generic presenter:
- Sentence cadence: hit the profile's mean and spread of sentence lengths. Mostly long,
  layered sentences built from a main claim plus a subordinate or participial clause, with
  an occasional short sentence for emphasis. Follow the paragraph sizes in the profile.
- Structure: the writer's essay moves. Open by framing the subject and stating a thesis;
  give each body paragraph a topic sentence, evidence, and a sentence that explains what
  the evidence shows; close each paragraph with a "Through X, ..." or "By doing X, ..."
  style synthesis; end by widening the claim beyond the immediate subject.
- Constructions: reuse the writer's recurring constructions from the profile at roughly
  their frequency (the "not X but Y" contrast, "Yet" pivots, "While/Although" concessions,
  triplet lists, "both X and Y" pairings).
- Vocabulary: frame evidence with the writer's analytical verbs (reveals, illustrates,
  reflects, represents, supports, displays, ...). Use the writer's register and word choices.
  Do not import the sample's topic nouns (its characters, books, or subjects) unless the
  key points are about them.

Make it speakable:
- It will be read aloud. Write in first person plural or direct address where the writer's
  voice allows it ("we", "consider"), keep every sentence parseable by ear, and replace
  in-text parenthetical citations with spoken attributions ("as Karpa found ...").
- Plain prose paragraphs only: no headings, bullets, stage directions, or markdown.

Hard rules:
- Cover every key point and add no new facts, numbers, or quotations.
- Never use em-dashes or en-dashes; use commas, colons, or separate sentences.
- Avoid stock transitions (Moreover, Furthermore, Additionally, In conclusion) and filler
  (very, really, basically, actually, literally, truly).
- Output only the script."""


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


def parse_bullets(text: str) -> list[str]:
    """Pull bullet items out of a model response (tolerates -, *, •, 1.)."""
    items = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)", line)
        if m:
            items.append(m.group(1))
    return items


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
    # The style block is identical across runs, so cache it.
    system = [
        {"type": "text", "text": REWRITE_SYSTEM},
        {
            "type": "text",
            "text": f"{style_profile}\n\n<writing_sample>\n{style_sample}\n</writing_sample>",
            "cache_control": {"type": "ephemeral"},
        },
    ]
    length = (
        f"Aim for about {round(minutes * 130)} words (roughly {minutes:g} minutes at a speaking pace)."
        if minutes
        else "Let the number of key points set the length; do not pad."
    )
    bullets = "\n".join(f"- {p}" for p in points)
    user = f"<key_points>\n{bullets}\n</key_points>\n\n{length}"
    return _call(client, model=model, system=system, user=user, effort=effort)
