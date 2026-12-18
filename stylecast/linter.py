"""Regex post-processing linter for generated presentation scripts.

Three passes, applied in order:

1. Dashes: em-dashes (and en-dashes or double hyphens used as dashes) become
   commas, so asides read as ordinary clauses. Numeric ranges such as
   ``1990–1995`` keep their en-dash.
2. Transitions: stock transitions ("Moreover," "Furthermore,") are always
   removed. Other sentence-opening transitions ("However," "Also,") are kept
   until they appear more than ``max_repeats`` times, after which the extra
   occurrences are stripped.
3. Filler and clichés: hedges and intensifiers ("basically," "very") are
   deleted; stock phrases ("plays a crucial role in") are swapped for plain
   wording.

A final cleanup pass repairs the spacing, punctuation and capitalization
that removals leave behind.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Word lists
# --------------------------------------------------------------------------

# Transitions removed wherever they open a sentence or clause.
BANNED_TRANSITIONS = [
    "moreover",
    "furthermore",
    "additionally",
    "in addition",
    "in conclusion",
    "to conclude",
    "in summary",
    "to sum up",
    "all in all",
    "that being said",
    "with that being said",
    "with that said",
    "having said that",
    "it is worth noting that",
    "it's worth noting that",
    "it is important to note that",
    "it's important to note that",
    "it should be noted that",
    "needless to say",
    "it goes without saying that",
    "first and foremost",
    "last but not least",
    "at the end of the day",
    "when all is said and done",
]

# Transitions that are fine once or twice, but not on repeat.
REPEATABLE_TRANSITIONS = [
    "however",
    "also",
    "similarly",
    "likewise",
    "consequently",
    "therefore",
    "thus",
    "hence",
    "in other words",
    "on the other hand",
    "as a result",
    "for example",
    "for instance",
    "in fact",
    "indeed",
    "of course",
    "ultimately",
    "overall",
    "interestingly",
    "importantly",
    "notably",
    "essentially",
    "now",
    "so",
]

# Single filler words deleted outright. "just" is handled separately so that
# the contrast "not just X but Y" survives.
FILLER_WORDS = [
    "basically",
    "literally",
    "actually",
    "really",
    "very",
    "truly",
    "totally",
    "honestly",
    "definitely",
    "certainly",
    "absolutely",
    "incredibly",
    "extremely",
    "quite",
    "simply",
]

# Cliché phrases swapped for plain wording ("" deletes the phrase).
CLICHE_REPLACEMENTS = {
    r"in today'?s (?:fast-paced |modern |ever-changing )?(?:world|society)": "today",
    r"in this day and age": "today",
    r"in a world where": "where",
    r"plays? an? (?:crucial|pivotal|vital|key|important|significant) role in": "shapes",
    r"(?:a|an) (?:testament|tribute) to": "proof of",
    r"stands? as (?:a|an) (?:testament|tribute) to": "proves",
    r"delves? into": "examines",
    r"delving into": "examining",
    r"navigat(?:e|es|ing) the complexities of": "working through",
    r"(?:the|a) (?:rich )?tapestry of": "the mix of",
    r"in the realm of": "in",
    r"a game[- ]changer": "a turning point",
    r"(?:the )?bottom line is(?: that)?": "",
    r"when it comes to": "with",
    r"each and every": "every",
    r"at this point in time": "now",
    r"due to the fact that": "because",
    r"in order to": "to",
    r"it is clear that": "",
    r"it's clear that": "",
    r"make no mistake,?": "",
    r"let'?s be honest,?": "",
    r"believe it or not,?": "",
}


# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------

def _phrase(p: str) -> str:
    """Turn a plain phrase into a regex that tolerates curly apostrophes."""
    return re.escape(p).replace("'", "['\u2019]").replace(r"\ ", r"\s+")


# A sentence/clause boundary: start of text or line, after . ! ? : ; or
# after a quote/paren that closes a sentence.
_BOUNDARY = r"(?:^|(?<=[.!?:;][\"'\u201d\u2019)\]]\s)|(?<=[.!?:;]\s))"


def _opening(phrases: list[str]) -> re.Pattern[str]:
    alts = "|".join(sorted((_phrase(p) for p in phrases), key=len, reverse=True))
    # Matches the transition plus the comma/space after it. "so" and "now"
    # require a comma so "So many people..." is left alone.
    return re.compile(
        _BOUNDARY + r"(?P<t>" + alts + r")(?:\s*,\s*|\s+(?=\S))",
        re.IGNORECASE | re.MULTILINE,
    )


_BANNED_RE = _opening(BANNED_TRANSITIONS)
_REPEATABLE_RE = re.compile(
    _BOUNDARY
    + r"(?P<t>"
    + "|".join(
        sorted((_phrase(p) for p in REPEATABLE_TRANSITIONS if p not in ("so", "now")), key=len, reverse=True)
    )
    + r")(?:\s*,\s*|\s+(?=\S))"
    + r"|"
    + _BOUNDARY
    + r"(?P<t2>so|now)\s*,\s*",
    re.IGNORECASE | re.MULTILINE,
)
# Mid-sentence banned transitions set off by commas: "X, moreover, Y" -> "X Y"
_BANNED_MID_RE = re.compile(
    r",\s*(?:" + "|".join(_phrase(p) for p in BANNED_TRANSITIONS) + r")\s*,\s*",
    re.IGNORECASE,
)

_FILLER_RE = re.compile(
    r"(?<![\w'-])(?<!\bthe )(?<!\bthis )(?<!\bthat )(?:" + "|".join(FILLER_WORDS) + r")(?![\w'-])\s*,?\s?",
    re.IGNORECASE,
)
# "just" as filler, but not in "not just" / "just as" / "just because" / "only just".
_JUST_RE = re.compile(
    r"(?<!\bnot )(?<!\bonly )\bjust\b(?!\s+(?:as|because|like|about)\b)\s?",
    re.IGNORECASE,
)

_CLICHE_RES = [
    (re.compile(r"(?<![\w'-])" + pat + r"(?![\w'-])", re.IGNORECASE), repl)
    for pat, repl in CLICHE_REPLACEMENTS.items()
]

# Dashes. Numeric ranges (digits on both sides of an en-dash) are kept.
_EM_DASH_RE = re.compile(r"\s*(?:\u2014|\u2015|---?)\s*")
_EN_DASH_RE = re.compile(r"(?<!\d)\s*\u2013\s*|\s*\u2013\s*(?!\d)")
_SPACED_HYPHEN_RE = re.compile(r"(?<=\w)\s+-\s+(?=\w)")


# Marks a spot where a sentence-opening word was removed, so cleanup can
# capitalize whatever now starts the sentence (and nothing else).
_CAP = "\x00"
_SENTENCE_START = re.compile(r"(?:^|\n|[.!?][\"'\u201d\u2019)\]]?\s+)$")


def _at_sentence_start(m: re.Match[str]) -> bool:
    return bool(_SENTENCE_START.search(m.string, 0, m.start())) or m.start() == 0


@dataclass
class LintReport:
    dashes: int = 0
    banned_transitions: Counter = field(default_factory=Counter)
    repeated_transitions: Counter = field(default_factory=Counter)
    fillers: Counter = field(default_factory=Counter)
    cliches: Counter = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return (
            self.dashes
            + sum(self.banned_transitions.values())
            + sum(self.repeated_transitions.values())
            + sum(self.fillers.values())
            + sum(self.cliches.values())
        )

    def summary(self) -> str:
        lines = [f"Linter made {self.total} change(s):"]
        lines.append(f"  dashes replaced: {self.dashes}")

        def fmt(name: str, c: Counter) -> None:
            if c:
                items = ", ".join(f"{k} x{v}" for k, v in c.most_common())
                lines.append(f"  {name}: {items}")

        fmt("stock transitions removed", self.banned_transitions)
        fmt("repeated transitions removed", self.repeated_transitions)
        fmt("filler words removed", self.fillers)
        fmt("cliches replaced", self.cliches)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Passes
# --------------------------------------------------------------------------

def _fix_dashes(text: str, report: LintReport) -> str:
    def sub(pattern: re.Pattern[str], s: str) -> str:
        s, n = pattern.subn(", ", s)
        report.dashes += n
        return s

    text = sub(_EM_DASH_RE, text)
    text = sub(_EN_DASH_RE, text)
    text = sub(_SPACED_HYPHEN_RE, text)
    return text


def _strip_transitions(text: str, report: LintReport, max_repeats: int) -> str:
    def banned(m: re.Match[str]) -> str:
        report.banned_transitions[m.group("t").lower()] += 1
        return _CAP

    text = _BANNED_RE.sub(banned, text)

    def banned_mid(m: re.Match[str]) -> str:
        phrase = m.group(0).strip(", ").lower()
        report.banned_transitions[phrase] += 1
        return " "

    text = _BANNED_MID_RE.sub(banned_mid, text)

    seen: Counter = Counter()

    def repeatable(m: re.Match[str]) -> str:
        key = (m.group("t") or m.group("t2")).lower()
        key = re.sub(r"\s+", " ", key)
        seen[key] += 1
        if seen[key] > max_repeats:
            report.repeated_transitions[key] += 1
            return _CAP
        return m.group(0)

    return _REPEATABLE_RE.sub(repeatable, text)


def _strip_filler(text: str, report: LintReport) -> str:
    for pattern, repl in _CLICHE_RES:
        def cliche(m: re.Match[str], repl: str = repl) -> str:
            report.cliches[re.sub(r"\s+", " ", m.group(0).lower())] += 1
            if _at_sentence_start(m):
                return _CAP + repl
            return repl

        text = pattern.sub(cliche, text)

    def filler(m: re.Match[str]) -> str:
        report.fillers[m.group(0).strip(" ,").lower()] += 1
        return _CAP if _at_sentence_start(m) else ""

    text = _FILLER_RE.sub(filler, text)
    text = _JUST_RE.sub(filler, text)
    return text


def _cleanup(text: str) -> str:
    # Collapse runs of spaces/tabs (but keep newlines).
    text = re.sub(r"[ \t]{2,}", " ", text)
    # No space before punctuation.
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    # Doubled or stacked punctuation left by removals.
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r",\s*([.;:!?])", r"\1", text)
    text = re.sub(r"([.;:!?])\s+,", r"\1", text)
    # Comma at the very start of a line or sentence.
    text = re.sub(r"(^|\n)[ \t]*,\s*", r"\1", text)
    text = re.sub(r"([.!?][\"'\u201d\u2019)]?\s+),\s*", r"\1", text)
    # Comma right after an opening quote/paren.
    text = re.sub(r"([(\[\"\u201c])\s*,\s*", r"\1", text)
    # Ensure a space after commas that precede a letter.
    text = re.sub(r",(?=[A-Za-z])", ", ", text)
    # Trailing spaces on lines.
    text = re.sub(r"[ \t]+(\n|$)", r"\1", text)
    # Leading spaces on lines.
    text = re.sub(r"(^|\n)[ \t]+", r"\1", text)

    # Capitalize the word that now opens a sentence where something was removed.
    text = re.sub(
        _CAP + r"[\s,\x00]*([\"'\u201c(]?)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )
    text = text.replace(_CAP, "")
    # Removing a word can leave a space at a line start or before punctuation.
    text = re.sub(r"(^|\n)[ \t]+", r"\1", text)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    # Collapse 3+ blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def lint(text: str, max_repeats: int = 2) -> tuple[str, LintReport]:
    """Clean ``text`` and return it with a report of what changed.

    ``max_repeats`` is how many times each repeatable sentence-opening
    transition ("However," "Also,") may appear before later ones are removed.
    """
    report = LintReport()
    text = _fix_dashes(text, report)
    text = _strip_transitions(text, report, max_repeats)
    text = _strip_filler(text, report)
    text = _cleanup(text)
    return text, report
