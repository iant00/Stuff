# Stuff

## stylecast: draft to spoken script, in your own voice

A two-stage Python CLI for stylistic transfer.

1. **Extract.** Claude reads the draft passed with `--input` and lists its key points as bullets.
2. **Rewrite.** Claude turns those bullets into a spoken presentation script modeled on the
   writing in [`Sample`](Sample): its sentence cadence, analytical vocabulary, and essay moves.
   The tool measures the sample first (sentence-length mean and spread, paragraph size,
   favorite sentence openers, recurring constructions such as "not X but Y", the verbs it uses
   to frame evidence) and sends that profile along with the full sample text.
3. **Lint.** A regex post-processor removes em-dashes, stock and over-repeated transitions,
   filler words, and clichés, then writes the result to `--output`.

### Setup

```bash
pip install -r requirements.txt
```

Credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`.

### Usage

```bash
python -m stylecast --input examples/draft.txt --output script.txt
```

Useful options:

| Option | What it does |
|---|---|
| `--style PATH` | Writing sample to imitate (default: `Sample`) |
| `--ollama` | Run both stages on a local Ollama server (no API key) |
| `--model NAME` | Model to use (default `claude-opus-5-5`, or `qwen2.5:7b` with `--ollama`) |
| `--minutes N` | Target speaking length (about 130 words a minute) |
| `--points-out PATH` | Also save the stage 1 bullets |
| `--points-in PATH` | Skip stage 1 and use your own (edited) bullets |
| `--points-only` | Run stage 1 only |
| `--local-only` | No API: lint an already-written script, save it, print the comparison |
| `--prompt-only` | No API: write the Stage 2 prompt for any LLM |
| `--no-lint` | Keep the raw stage 2 output |
| `--max-transition-repeats N` | How often "However," / "Also," etc. may open a sentence (default 2) |
| `--effort {low..max}` | Claude only: reasoning effort for the rewrite (default `high`) |
| `--show-profile` | Print the measured style profile |

After a run the CLI prints the script and a table comparing its sentence-length
variance and vocabulary diversity (type-token ratio and the length-independent MATTR)
with the sample. To measure any file on its own:

```bash
python -m stylecast.compare output.txt
```

A handy loop: run with `--points-only`, edit the bullets, then rerun with `--points-in`.

### No API key? Run it locally with Ollama

With [Ollama](https://ollama.com) installed, both stages run on your own machine.
Nothing extra to install: the client uses Python's built-in `urllib`, and the
`anthropic` package isn't needed.

```bash
ollama pull qwen2.5:7b
```
```bash
python -m stylecast --input examples/draft.txt --output output.txt --ollama
```

- `--model` picks another Ollama model (default `qwen2.5:7b`).
- `--ollama-host` points at another server (default: `$OLLAMA_HOST`, else
  `http://localhost:11434`). `--ollama-timeout` sets the wait per reply (default 900 s).
- Stage 1 runs at `temperature: 0.2` so the key points stay faithful to the draft.
- Stage 2 sends the same prompt Claude gets, with sampling options that widen the
  vocabulary and break repetitive token chains: `temperature: 0.95`, `min_p: 0.08`,
  `top_k: 60`, `repeat_penalty: 1.15`.
- Each request also sets `num_ctx` from the prompt's size (Stage 2 gets 16,384 tokens).
  Ollama's default window is smaller than the Stage 2 prompt, and Ollama silently
  drops the start of a prompt that doesn't fit, which would cut off the style instructions.
- The linter and comparison table run on the local model's output as usual.
- If Ollama isn't running, or the model isn't pulled, the CLI says so and suggests
  `ollama serve`, `ollama pull`, or `--prompt-only`.

### No Ollama either? Use any LLM

These two modes never call the API and don't need the `anthropic` package:

```bash
python -m stylecast --input examples/draft.txt --output prompt.txt --prompt-only
```

`--prompt-only` writes the exact Stage 2 prompt: the rewrite instructions, the measured
style profile, the full `Sample` text, and your content. Paste it into any chatbot (if
it has a system or instructions field, the `SYSTEM PROMPT` part goes there). With
`--points-in bullets.md`, the prompt holds your bullets, the same request the CLI would
send to Claude. Without it, the draft goes in and key-point extraction is folded into
the prompt. Use `--output -` to print it instead.

Save the chatbot's reply, then clean it and measure it:

```bash
python -m stylecast --input reply.txt --output output.txt --local-only
```

`--local-only` (alias `--rewrite-file`; the old `--lint-only` still works) runs the
linter on an already-written script, saves it to `--output`, and prints the script and
the comparison table against the sample.

### Notes

- Model: `claude-opus-5-5`, streamed, with adaptive thinking. Requests opt into the API's
  server-side refusal fallback, so a request a safety classifier declines is retried on
  Anthropic's recommended fallback model; if it is still declined the CLI exits with an error.
- The sample and style profile are prompt-cached, so repeat runs within a few minutes cost less.
- The linter keeps numeric ranges (`1990–1995`), the "not just X but Y" contrast, and
  abbreviations such as "et al." intact. Word lists live at the top of `stylecast/linter.py`.

### Tests

```bash
python -m unittest
```

The tests cover the linter, the style profiler, the Claude request shape (with a fake
client), and the Ollama backend against a fake `/api/chat` server on a local port, so they
need neither an API key nor Ollama.
