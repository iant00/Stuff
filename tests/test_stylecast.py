import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from stylecast import pipeline
from stylecast.cli import main
from stylecast.linter import lint
from stylecast.style import build_profile, split_sentences

SAMPLE = Path(__file__).resolve().parent.parent / "Sample"


class LinterTests(unittest.TestCase):
    def test_em_dash_becomes_comma(self):
        out, r = lint("The Council fears him \u2014 not his light.")
        self.assertEqual(out, "The Council fears him, not his light.\n")
        self.assertEqual(r.dashes, 1)

    def test_unspaced_en_dash_and_double_hyphen(self):
        out, _ = lint("It is not about security\u2013the suit works. Also -- fine.")
        self.assertNotIn("\u2013", out)
        self.assertNotIn("--", out)
        self.assertIn("security, the suit", out)

    def test_numeric_range_kept(self):
        out, r = lint("Between 1990\u20131995 it grew.")
        self.assertIn("1990\u20131995", out)
        self.assertEqual(r.dashes, 0)

    def test_stock_transitions_removed_and_capitalized(self):
        out, _ = lint("Moreover, the light works. Furthermore, it is rejected.")
        self.assertEqual(out, "The light works. It is rejected.\n")

    def test_mid_sentence_stock_transition(self):
        out, _ = lint("The data, moreover, confirms it.")
        self.assertEqual(out, "The data confirms it.\n")

    def test_repeated_transition_capped(self):
        text = "However, a. However, b. However, c. However, d."
        out, r = lint(text, max_repeats=2)
        self.assertEqual(out.count("However"), 2)
        self.assertEqual(r.repeated_transitions["however"], 2)
        self.assertIn("C.", out)

    def test_so_without_comma_kept(self):
        out, _ = lint("So many citizens watched.")
        self.assertEqual(out, "So many citizens watched.\n")

    def test_fillers_removed(self):
        out, _ = lint("This is really very important and basically true.")
        self.assertEqual(out, "This is important and true.\n")

    def test_not_just_survives(self):
        out, _ = lint("It was not just a punishment but a tool. He just left.")
        self.assertIn("not just a punishment", out)
        self.assertIn("He left.", out)

    def test_cliche_replacements(self):
        out, _ = lint("In today's world, surveillance plays a crucial role in control.")
        self.assertEqual(out, "Today, surveillance shapes control.\n")

    def test_paragraphs_preserved(self):
        out, _ = lint("First paragraph.\n\nSecond paragraph.")
        self.assertEqual(out, "First paragraph.\n\nSecond paragraph.\n")

    def test_abbreviations_left_alone(self):
        text = "As Xu et al. illustrates, support fell. Lichter et al., in their study, agree.\n"
        out, _ = lint(text)
        self.assertEqual(out, text)

    def test_very_as_adjective_kept(self):
        out, _ = lint("They faced the very societies they served.")
        self.assertIn("the very societies", out)

    def test_filler_at_sentence_start_recapitalizes(self):
        out, _ = lint("He left. Basically, nobody noticed.")
        self.assertEqual(out, "He left. Nobody noticed.\n")

    def test_clean_text_unchanged(self):
        text = "Through Anthem, Rand reveals that control is not force but habit.\n"
        out, r = lint(text)
        self.assertEqual(out, text)
        self.assertEqual(r.total, 0)


class StyleTests(unittest.TestCase):
    def test_split_keeps_quote_with_sentence(self):
        s = split_sentences("He said \u201cI.\u201d Then he left.")
        self.assertEqual(s, ["He said \u201cI.\u201d", "Then he left."])

    def test_profile_from_sample(self):
        prof = build_profile(SAMPLE.read_text(encoding="utf-8"))
        self.assertGreater(prof.sentences, 50)
        self.assertTrue(20 < prof.mean_sentence_len < 40)
        names = [n for n, _ in prof.constructions]
        self.assertIn("not X but Y contrast", names)
        self.assertIn("MEASURED STYLE PROFILE", prof.render())


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Stands in for anthropic.Anthropic; returns canned replies in order."""

    def __init__(self, *replies, stop_reason="end_turn"):
        self.replies = list(replies)
        self.calls = []
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        text = self.replies.pop(0)
        msg = SimpleNamespace(
            stop_reason=self.stop_reason,
            stop_details=SimpleNamespace(category="cyber", explanation="x"),
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        )
        return FakeStream(msg)


class PipelineTests(unittest.TestCase):
    def test_parse_bullets(self):
        text = "Here:\n- one\n* two\n\u2022 three\n1. four\nnot a bullet"
        self.assertEqual(pipeline.parse_bullets(text), ["one", "two", "three", "four"])

    def test_extract_and_rewrite_requests(self):
        client = FakeClient("- A claim.\n- Evidence.", "Script text.")
        pts = pipeline.extract_points("draft", client=client)
        self.assertEqual(pts, ["A claim.", "Evidence."])
        out = pipeline.rewrite_points(
            pts, style_profile="P", style_sample="S", client=client, minutes=2
        )
        self.assertEqual(out, "Script text.")
        req = client.calls[1]
        self.assertEqual(req["model"], "claude-opus-5-5")
        self.assertEqual(req["fallbacks"], "default")
        self.assertIn("cache_control", req["system"][1])
        self.assertIn("260 words", req["messages"][0]["content"])

    def test_refusal_raises(self):
        client = FakeClient("", stop_reason="refusal")
        with self.assertRaises(RuntimeError):
            pipeline.extract_points("draft", client=client)


class CompareTests(unittest.TestCase):
    def test_mattr_bounds(self):
        from stylecast.compare import mattr

        self.assertEqual(mattr(["a"] * 120), 1 / 50)
        self.assertEqual(mattr([str(i) for i in range(120)]), 1.0)
        self.assertEqual(mattr(["a", "b", "a"]), 2 / 3)

    def test_variance(self):
        from stylecast.compare import measure

        st = measure("One two three. One two three four five six seven.")
        self.assertEqual(st.sentences, 2)
        self.assertEqual(st.mean_len, 5)
        self.assertEqual(st.variance, 4)


class CliTests(unittest.TestCase):
    def test_lint_only_needs_no_api(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "in.txt"), Path(d, "out.txt")
            src.write_text("Moreover, it is \u2014 basically \u2014 done.", encoding="utf-8")
            self.assertEqual(main(["-i", str(src), "-o", str(dst), "--lint-only", "-q"]), 0)
            self.assertEqual(dst.read_text(encoding="utf-8"), "It is, done.\n")


class NoApiModeTests(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = main(list(args))
        return code, buf.getvalue()

    def test_local_only_lints_saves_and_compares(self):
        for flag in ("--local-only", "--rewrite-file"):
            with tempfile.TemporaryDirectory() as d:
                src, dst = Path(d, "in.txt"), Path(d, "out.txt")
                src.write_text("Moreover, the light works \u2014 truly. Yet they reject it.")
                code, out = self.run_cli("-i", str(src), "-o", str(dst), flag)
                self.assertEqual(code, 0)
                self.assertEqual(dst.read_text(), "The light works. Yet they reject it.\n")
                self.assertIn("The light works.", out)
                self.assertIn("Sentence-length variance", out)
                self.assertIn("MATTR", out)

    def test_prompt_only_from_points_matches_api_request(self):
        from stylecast import prompts

        with tempfile.TemporaryDirectory() as d:
            draft, pts, dst = Path(d, "d.txt"), Path(d, "p.md"), Path(d, "prompt.txt")
            draft.write_text("ignored draft")
            pts.write_text("- First claim.\n- Second claim.\n")
            code, _ = self.run_cli(
                "-i", str(draft), "-o", str(dst), "--prompt-only", "--points-in", str(pts),
                "--minutes", "3",
            )
            self.assertEqual(code, 0)
            text = dst.read_text()
        sample = SAMPLE.read_text(encoding="utf-8")
        profile = build_profile(sample).render()
        expected = prompts.render_prompt(
            prompts.rewrite_system_blocks(profile, sample),
            prompts.rewrite_user_message(["First claim.", "Second claim."], 3),
        )
        self.assertEqual(text, expected)
        self.assertIn(prompts.REWRITE_SYSTEM, text)
        self.assertIn("MEASURED STYLE PROFILE", text)
        self.assertIn(sample.strip()[:200], text)
        self.assertIn("about 390 words", text)
        self.assertNotIn("ignored draft", text)

    def test_prompt_only_from_draft_to_stdout(self):
        with tempfile.TemporaryDirectory() as d:
            draft = Path(d, "d.txt")
            draft.write_text("Remote work changed trust.")
            code, out = self.run_cli("-i", str(draft), "-o", "-", "--prompt-only")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("===== SYSTEM PROMPT ====="))
        self.assertIn("<draft>\nRemote work changed trust.\n</draft>", out)
        self.assertIn("One idea per bullet", out)
        self.assertIn("Output only the script, not the list.", out)

    def test_no_api_modes_run_without_anthropic_installed(self):
        code = (
            "import sys; sys.modules['anthropic'] = None\n"
            "from stylecast.cli import main\n"
            f"main(['-i', {str(SAMPLE)!r}, '-o', '-', '--prompt-only'])\n"
            "import tempfile, os\n"
            "out = os.path.join(tempfile.mkdtemp(), 'o.txt')\n"
            f"main(['-i', {str(SAMPLE)!r}, '-o', out, '--local-only', '-q'])\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            cwd=SAMPLE.parent,
        )
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
