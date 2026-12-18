"""Measure the writing style of a sample corpus.

The profile gives the rewrite stage concrete targets (sentence length,
paragraph size, favorite openers, recurring constructions, vocabulary)
in addition to the raw sample text it imitates.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass

_STOPWORDS = set(
    """
    a an the and or but nor so yet for of in on at to from by with without as is are was
    were be been being am it its it's this that these those he she they them his her their
    him we us our you your i me my not no do does did done have has had having can could
    would should will shall may might must than then there here what which who whom whose
    when where why how all any both each few more most other some such only own same too
    very s t just into over under again further once about above below up down out off
    also because while if through during before after between against one two even much
    many rather whether itself themselves himself herself ourselves upon within
    """.split()
)

# Constructions worth naming to the model if the sample leans on them.
_CONSTRUCTIONS = {
    "not X but Y contrast": r"\bnot (?:just |only |simply |merely )?[^.;]{1,60}?\bbut\b",
    "'Through X, Y' framing": r"(?:^|[.!?]\s+)Through\b",
    "'By doing X, Y' framing": r"(?:^|[.!?]\s+)By [a-z]+ing\b",
    "'While X, Y' concession": r"(?:^|[.!?]\s+)While\b",
    "'Although X, Y' concession": r"(?:^|[.!?]\s+)Although\b",
    "'Yet' pivot at sentence start": r"(?:^|[.!?]\s+)Yet\b",
    "'Beyond X' widening": r"(?:^|[.!?]\s+)Beyond\b",
    "'Both X and Y' pairing": r"\bboth [^.]{1,40}? and\b",
    "'whether X or Y' sweep": r"\bwhether [^.]{1,60}? or\b",
    "direct quotation with parenthetical cite": r"\u201c[^\u201d]{3,}\u201d\s*\([^)]+\)|\"[^\"]{3,}\"\s*\([^)]+\)",
    "'It becomes clear that' reveal": r"\bbecomes? (?:clear|apparent)\b",
    "triplet list (X, Y, and Z)": r"\b\w+(?: \w+)?, \w+(?: \w+)?, and \w+",
}

_SENT_SPLIT = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'\u201d\u2019)]))\s+(?=[\"'\u201c(]?[A-Z])"
)

# Analytical verbs an essayist uses to make claims about evidence. Whichever
# of these the sample uses become part of the target vocabulary.
_RHETORICAL_VERBS = re.compile(
    r"\b(?:reveal|illustrate|display|exemplif(?:y|ie)|depict|portray|convey|signal|"
    r"highlight|reflect|emphasi[sz]e|demonstrate|suggest|support|confirm|mirror|embod(?:y|ie)|"
    r"represent|symboli[sz]e|capture|exhibit|express|underscore|prove|show|indicate|"
    r"reinforce|expose|uncover|warn|remind|examine|argue|state|declare|announce|recall|"
    r"admit|imply|establish|frame|parallel|echo)(?:s|es|ed|d|ing)?\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Protect parenthetical citations like "(Rand 33)." from mid-split oddities.
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]


@dataclass
class StyleProfile:
    sentences: int
    words: int
    mean_sentence_len: float
    median_sentence_len: float
    stdev_sentence_len: float
    short_share: float  # <= 12 words
    long_share: float  # >= 30 words
    mean_paragraph_sentences: float
    openers: list[tuple[str, int]]
    constructions: list[tuple[str, int]]
    vocabulary: list[str]
    signature_bigrams: list[str]
    rhetorical_verbs: list[tuple[str, int]]
    sample_sentences: list[str]

    def render(self) -> str:
        """Render the profile as plain-language guidance for the model."""
        openers = ", ".join(f'"{w}" ({n})' for w, n in self.openers)
        cons = "\n".join(f"  - {name}: {n} uses" for name, n in self.constructions)
        return f"""MEASURED STYLE PROFILE (from {self.sentences} sentences, {self.words} words)

Sentence cadence:
  - Mean sentence length: {self.mean_sentence_len:.1f} words (median {self.median_sentence_len:.0f}, std dev {self.stdev_sentence_len:.1f}).
  - {self.short_share:.0%} of sentences are short (12 words or fewer); {self.long_share:.0%} are long (30+ words).
  - Paragraphs average {self.mean_paragraph_sentences:.1f} sentences.

Most frequent sentence openers: {openers}

Recurring constructions:
{cons}

Analytical verbs the writer uses to frame evidence: {", ".join(f"{w} ({n})" for w, n in self.rhetorical_verbs)}

Frequent content words (register reference only; many are topic words from the
sample essays and must NOT be imported into an unrelated script): {", ".join(self.vocabulary)}

Characteristic two-word phrases: {", ".join(self.signature_bigrams)}

Representative sentences showing the cadence:
""" + "\n".join(f"  > {s}" for s in self.sample_sentences)


def build_profile(text: str) -> StyleProfile:
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Style sample is empty.")
    lengths = [len(_WORD.findall(s)) for s in sentences]
    words = sum(lengths)

    paragraphs = split_paragraphs(text)
    para_sents = [len(split_sentences(p)) for p in paragraphs] or [len(sentences)]

    openers = Counter()
    for s in sentences:
        m = _WORD.search(s)
        if m:
            openers[m.group(0)] += 1

    constructions = []
    for name, pat in _CONSTRUCTIONS.items():
        n = len(re.findall(pat, text, flags=re.MULTILINE))
        if n >= 2:
            constructions.append((name, n))
    constructions.sort(key=lambda x: -x[1])

    tokens = [w.lower().replace("\u2019", "'") for w in _WORD.findall(text)]
    content = [w for w in tokens if w not in _STOPWORDS and len(w) > 3]
    # Prefer words that are frequent but not proper nouns tied to one essay.
    proper = {w.lower() for w in _WORD.findall(text) if w[0].isupper()}
    lower_seen = {w for w in _WORD.findall(text) if w[0].islower()}
    vocab = [
        w
        for w, _ in Counter(content).most_common(200)
        if not (w in proper and w not in {x.lower() for x in lower_seen})
    ][:40]

    bigrams = Counter(
        f"{a} {b}"
        for a, b in zip(tokens, tokens[1:])
        if not (a in _STOPWORDS and b in _STOPWORDS) and len(a) > 2 and len(b) > 2
    )
    sig_bigrams = [
        b
        for b, n in bigrams.most_common(80)
        if n >= 3 and not any(p in proper - {x.lower() for x in lower_seen} for p in b.split())
    ][:20]

    verbs = Counter(m.group(0).lower() for m in _RHETORICAL_VERBS.finditer(text))
    rhetorical = [(w, n) for w, n in verbs.most_common(25) if n >= 2]

    # Pick sentences near the median length plus a short and a long one.
    med = statistics.median(lengths)
    by_closeness = sorted(range(len(sentences)), key=lambda i: abs(lengths[i] - med))
    picks = by_closeness[:4]
    picks.append(min(range(len(sentences)), key=lambda i: lengths[i] if lengths[i] >= 6 else 999))
    picks.append(max(range(len(sentences)), key=lambda i: lengths[i] if lengths[i] <= 55 else 0))
    sample_sentences = [sentences[i] for i in sorted(set(picks))]

    return StyleProfile(
        sentences=len(sentences),
        words=words,
        mean_sentence_len=statistics.mean(lengths),
        median_sentence_len=med,
        stdev_sentence_len=statistics.pstdev(lengths),
        short_share=sum(n <= 12 for n in lengths) / len(lengths),
        long_share=sum(n >= 30 for n in lengths) / len(lengths),
        mean_paragraph_sentences=statistics.mean(para_sents),
        openers=openers.most_common(12),
        constructions=constructions,
        vocabulary=vocab,
        signature_bigrams=sig_bigrams,
        rhetorical_verbs=rhetorical,
        sample_sentences=sample_sentences,
    )
