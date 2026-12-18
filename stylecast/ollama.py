"""Run both stages against a local Ollama server, using only the standard library.

Requests go to ``POST {host}/api/chat`` with ``stream: false``. Stage 1 runs
cool and steady so the key points stay faithful to the draft. Stage 2 uses
sampling options that favor a wider vocabulary and discourage the repeated
token chains small local models fall into.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import urllib.error
import urllib.request

from .prompts import (
    EXTRACT_SYSTEM,
    parse_bullets,
    rewrite_system_blocks,
    rewrite_user_message,
)

DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_HOST = "http://localhost:11434"
# Generating a few hundred words on a CPU can take minutes.
DEFAULT_TIMEOUT = 900

# Stage 1: extraction should copy facts, not improvise.
EXTRACT_OPTIONS = {"temperature": 0.2}

# Stage 2: more lexical diversity, fewer repetitive token chains.
REWRITE_OPTIONS = {
    "temperature": 0.95,
    "min_p": 0.08,
    "top_k": 60,
    "repeat_penalty": 1.15,
}

# Ollama's default context window (2048-4096 tokens, by version) is smaller
# than the Stage 2 prompt, which embeds the whole writing sample, and Ollama
# silently drops the start of a prompt that does not fit. Each request
# therefore sets num_ctx from the prompt's size.
_MIN_CTX = 4096
_MAX_CTX = 32768
_OUTPUT_ALLOWANCE = 4096
_CHARS_PER_TOKEN = 3  # conservative: real English text runs about 4


class OllamaError(RuntimeError):
    """Raised when the Ollama server cannot be reached or rejects a request."""


def default_host() -> str:
    """Honor OLLAMA_HOST like the ollama CLI does, else localhost:11434."""
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    return host.rstrip("/")


def context_size(*texts: str) -> int:
    """Smallest power-of-two window that fits the prompt plus room for the reply."""
    needed = sum(len(t) for t in texts) // _CHARS_PER_TOKEN + _OUTPUT_ALLOWANCE
    size = 2 ** math.ceil(math.log2(max(needed, _MIN_CTX)))
    return min(size, _MAX_CTX)


def chat(
    system: str,
    user: str,
    *,
    model: str = DEFAULT_MODEL,
    options: dict | None = None,
    host: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Send one system+user exchange to /api/chat and return the reply text."""
    host = (host or default_host()).rstrip("/")
    opts = {"num_ctx": context_size(system, user), **(options or {})}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": opts,
    }
    request = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = _error_detail(e)
        if e.code == 404:
            raise OllamaError(
                f"Ollama has no model '{model}' ({detail}). Pull it first: ollama pull {model}"
            ) from None
        raise OllamaError(f"Ollama returned HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise OllamaError(
            f"could not reach Ollama at {host} ({e.reason}). Start it with `ollama serve`, "
            "or use --prompt-only to run the prompt in another tool."
        ) from None
    except TimeoutError:
        raise OllamaError(
            f"Ollama did not answer within {timeout:g} seconds; try --ollama-timeout."
        ) from None
    except json.JSONDecodeError:
        raise OllamaError("Ollama returned a response that is not JSON.") from None

    if "error" in body:
        raise OllamaError(f"Ollama error: {body['error']}")
    text = (body.get("message") or {}).get("content", "")
    # Reasoning models wrap their thinking in <think> tags; keep only the answer.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if body.get("done_reason") == "length":
        print("warning: Ollama stopped at its length limit; output may be cut off.", file=sys.stderr)
    if not text:
        raise OllamaError("Ollama returned no text.")
    return text


def _error_detail(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read().decode("utf-8")).get("error", e.reason)
    except (ValueError, AttributeError):
        return str(e.reason)


def extract_points(draft: str, **kwargs) -> list[str]:
    """Stage 1 on Ollama: list the draft's key points."""
    text = chat(EXTRACT_SYSTEM, f"<draft>\n{draft}\n</draft>", options=EXTRACT_OPTIONS, **kwargs)
    points = parse_bullets(text)
    if not points:
        raise OllamaError("Stage 1 returned no bullet points:\n" + text)
    return points


def rewrite_points(
    points: list[str],
    *,
    style_profile: str,
    style_sample: str,
    minutes: float | None = None,
    **kwargs,
) -> str:
    """Stage 2 on Ollama: the same prompt Claude gets, with diversity options."""
    system = "\n\n".join(b["text"] for b in rewrite_system_blocks(style_profile, style_sample))
    user = rewrite_user_message(points, minutes)
    return chat(system, user, options=REWRITE_OPTIONS, **kwargs)
