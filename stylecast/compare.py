"""Compare a text's sentence-length spread and vocabulary diversity to a sample.

    python -m stylecast.compare output.txt [--style Sample]

Vocabulary diversity is reported two ways. Type-token ratio (unique words /
total words) falls as texts get longer, so it is unfair between a short
script and a long sample. MATTR (moving-average TTR over a fixed window of
words) does not depend on length, so it is the number to compare.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from .style import _WORD, split_sentences

MATTR_WINDOW = 50


@dataclass
class TextStats:
    sentences: int
    words: int
    mean_len: float
    variance: float
    stdev: float
    cv: float  # stdev / mean: spread relative to typical length
    ttr: float
    mattr: float


def _tokens(text: str) -> list[str]:
    return [w.lower().replace("\u2019", "'") for w in _WORD.findall(text)]


def mattr(tokens: list[str], window: int = MATTR_WINDOW) -> float:
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts: dict[str, int] = {}
    for t in tokens[:window]:
        counts[t] = counts.get(t, 0) + 1
    total = len(counts)
    for i in range(window, len(tokens)):
        new, old = tokens[i], tokens[i - window]
        counts[new] = counts.get(new, 0) + 1
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        total += len(counts)
    return total / ((len(tokens) - window + 1) * window)


def measure(text: str) -> TextStats:
    sentences = split_sentences(text)
    lengths = [len(_WORD.findall(s)) for s in sentences] or [0]
    tokens = _tokens(text)
    mean = statistics.mean(lengths)
    var = statistics.pvariance(lengths)
    sd = var**0.5
    return TextStats(
        sentences=len(sentences),
        words=len(tokens),
        mean_len=mean,
        variance=var,
        stdev=sd,
        cv=sd / mean if mean else 0.0,
        ttr=len(set(tokens)) / len(tokens) if tokens else 0.0,
        mattr=mattr(tokens),
    )


def report(text: TextStats, sample: TextStats, label: str = "Output") -> str:
    rows = [
        ("Sentences", "sentences", "{:.0f}"),
        ("Words", "words", "{:.0f}"),
        ("Mean sentence length", "mean_len", "{:.1f}"),
        ("Sentence-length variance", "variance", "{:.1f}"),
        ("Sentence-length std dev", "stdev", "{:.1f}"),
        ("Coefficient of variation", "cv", "{:.2f}"),
        ("Type-token ratio (length-sensitive)", "ttr", "{:.3f}"),
        (f"MATTR, {MATTR_WINDOW}-word window", "mattr", "{:.3f}"),
    ]
    w = max(len(r[0]) for r in rows)
    out = [f"{'Metric':<{w}}  {label:>10}  {'Sample':>10}  {'Diff':>9}"]
    out.append("-" * len(out[0]))
    for name, attr, fmt in rows:
        a, b = getattr(text, attr), getattr(sample, attr)
        diff = f"{(a - b) / b:+.0%}" if b and attr not in ("sentences", "words") else ""
        out.append(f"{name:<{w}}  {fmt.format(a):>10}  {fmt.format(b):>10}  {diff:>9}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from .cli import DEFAULT_STYLE

    p = argparse.ArgumentParser(prog="stylecast.compare", description=__doc__.split("\n\n")[0])
    p.add_argument("text", type=Path, help="text to measure, e.g. output.txt")
    p.add_argument("--style", type=Path, default=DEFAULT_STYLE, help="writing sample")
    p.add_argument("--label", default="Output", help="column heading for the text")
    a = p.parse_args(argv)
    try:
        text, sample = a.text.read_text(encoding="utf-8"), a.style.read_text(encoding="utf-8")
    except OSError as e:
        sys.exit(f"error: {e}")
    print(report(measure(text), measure(sample), a.label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
