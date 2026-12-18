"""Prompt text for both stages, with no dependency on the Anthropic SDK.

The CLI uses this module to send requests to Claude, and ``--prompt-only``
uses it to print the same Stage 2 prompt for any other LLM.
"""

from __future__ import annotations

import re

WORDS_PER_MINUTE = 130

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


def parse_bullets(text: str) -> list[str]:
    """Pull bullet items out of a model response (tolerates -, *, •, 1.)."""
    items = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)", line)
        if m:
            items.append(m.group(1))
    return items


def rewrite_system_blocks(style_profile: str, style_sample: str) -> list[dict]:
    """Stage 2 system prompt as API content blocks.

    The style block is identical across runs, so it carries a cache marker.
    """
    return [
        {"type": "text", "text": REWRITE_SYSTEM},
        {
            "type": "text",
            "text": f"{style_profile}\n\n<writing_sample>\n{style_sample}\n</writing_sample>",
            "cache_control": {"type": "ephemeral"},
        },
    ]


def _length_line(minutes: float | None) -> str:
    if minutes:
        return (
            f"Aim for about {round(minutes * WORDS_PER_MINUTE)} words "
            f"(roughly {minutes:g} minutes at a speaking pace)."
        )
    return "Let the number of key points set the length; do not pad."


def rewrite_user_message(points: list[str], minutes: float | None = None) -> str:
    """Stage 2 user message: the key points plus a length target."""
    bullets = "\n".join(f"- {p}" for p in points)
    return f"<key_points>\n{bullets}\n</key_points>\n\n{_length_line(minutes)}"


def rewrite_user_message_from_draft(draft: str, minutes: float | None = None) -> str:
    """Stage 2 user message for when no extracted points exist yet.

    Folds Stage 1 into the same request: the model lists the draft's key points
    for itself under the Stage 1 rules, then writes the script from them.
    """
    rules = EXTRACT_SYSTEM.split("Rules:", 1)[1].strip()
    rules = "\n".join(
        line for line in rules.splitlines() if not line.startswith("- Output only")
    )
    return (
        f"<draft>\n{draft.strip()}\n</draft>\n\n"
        "The key points have not been extracted yet. First, working silently, list every "
        "distinct claim, argument, piece of evidence, example, quotation, statistic, and "
        "conclusion in the draft, in order, following these rules:\n"
        f"{rules}\n\n"
        "Then write the script from those key points. Output only the script, not the list.\n\n"
        f"{_length_line(minutes)}"
    )


def render_prompt(system_blocks: list[dict], user: str) -> str:
    """Flatten a request into one paste-ready text document."""
    system = "\n\n".join(b["text"] for b in system_blocks)
    return (
        "===== SYSTEM PROMPT =====\n\n"
        f"{system.strip()}\n\n"
        "===== USER MESSAGE =====\n\n"
        f"{user.strip()}\n"
    )
