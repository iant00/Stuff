"""Tests for the Ollama backend against a fake /api/chat server.

The fake server is a real HTTP server on a free local port, so these tests
exercise the actual urllib request, JSON encoding and error handling.
"""

import contextlib
import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from stylecast import ollama
from stylecast.cli import main

SAMPLE = Path(__file__).resolve().parent.parent / "Sample"


class FakeOllama:
    """Answers POST /api/chat with queued replies and records each request."""

    def __init__(self):
        self.requests = []
        self.replies = []  # (status, body dict)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                fake.requests.append(
                    {
                        "path": self.path,
                        "content_type": self.headers["Content-Type"],
                        "json": json.loads(self.rfile.read(length)),
                    }
                )
                status, body = fake.replies.pop(0)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, content, done_reason="stop", status=200):
        self.replies.append(
            (status, {"message": {"role": "assistant", "content": content}, "done": True,
                      "done_reason": done_reason})
        )

    def error(self, status, message):
        self.replies.append((status, {"error": message}))

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def free_port_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


class OllamaTestCase(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOllama()
        self.addCleanup(self.fake.close)


class ChatTests(OllamaTestCase):
    def test_request_shape(self):
        self.fake.reply("Hello.")
        out = ollama.chat("SYS", "USER", model="m:1", options={"temperature": 0.5},
                          host=self.fake.url)
        self.assertEqual(out, "Hello.")
        req = self.fake.requests[0]
        self.assertEqual(req["path"], "/api/chat")
        self.assertEqual(req["content_type"], "application/json")
        body = req["json"]
        self.assertEqual(body["model"], "m:1")
        self.assertIs(body["stream"], False)
        self.assertEqual(
            body["messages"],
            [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
        )
        self.assertEqual(body["options"]["temperature"], 0.5)
        self.assertEqual(body["options"]["num_ctx"], 8192)

    def test_default_model_is_qwen(self):
        self.fake.reply("ok")
        ollama.chat("s", "u", host=self.fake.url)
        self.assertEqual(self.fake.requests[0]["json"]["model"], "qwen2.5:7b")

    def test_think_tags_stripped(self):
        self.fake.reply("<think>planning...</think>\nThe answer.")
        self.assertEqual(ollama.chat("s", "u", host=self.fake.url), "The answer.")

    def test_length_cutoff_warns(self):
        self.fake.reply("Partial", done_reason="length")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(ollama.chat("s", "u", host=self.fake.url), "Partial")
        self.assertIn("length limit", err.getvalue())

    def test_missing_model_suggests_pull(self):
        self.fake.error(404, "model 'qwen2.5:7b' not found")
        with self.assertRaisesRegex(ollama.OllamaError, "ollama pull qwen2.5:7b"):
            ollama.chat("s", "u", host=self.fake.url)

    def test_server_error(self):
        self.fake.error(500, "out of memory")
        with self.assertRaisesRegex(ollama.OllamaError, "HTTP 500: out of memory"):
            ollama.chat("s", "u", host=self.fake.url)

    def test_empty_reply(self):
        self.fake.reply("   ")
        with self.assertRaisesRegex(ollama.OllamaError, "no text"):
            ollama.chat("s", "u", host=self.fake.url)

    def test_server_not_running(self):
        with self.assertRaisesRegex(ollama.OllamaError, "ollama serve"):
            ollama.chat("s", "u", host=free_port_url(), timeout=5)


class ContextAndHostTests(unittest.TestCase):
    def test_context_grows_with_prompt(self):
        # A short prompt still gets room for a 4,096-token reply.
        self.assertEqual(ollama.context_size("short"), 8192)
        sample = SAMPLE.read_text(encoding="utf-8")
        # The Stage 2 prompt embeds the whole sample; it must fit, untruncated.
        self.assertGreaterEqual(ollama.context_size(sample), len(sample) // 3 + 4096)
        self.assertEqual(ollama.context_size("x" * 10**7), 32768)

    def test_host_from_environment(self):
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": "gpu-box:11434"}):
            self.assertEqual(ollama.default_host(), "http://gpu-box:11434")
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": ""}):
            self.assertEqual(ollama.default_host(), "http://localhost:11434")


class StageTests(OllamaTestCase):
    def test_stage1_low_temperature_and_bullets(self):
        self.fake.reply("Key points:\n- One.\n- Two.")
        pts = ollama.extract_points("draft text", host=self.fake.url)
        self.assertEqual(pts, ["One.", "Two."])
        body = self.fake.requests[0]["json"]
        self.assertEqual(body["options"]["temperature"], 0.2)
        self.assertIn("<draft>\ndraft text\n</draft>", body["messages"][1]["content"])

    def test_stage1_without_bullets_fails(self):
        self.fake.reply("I could not find any points.")
        with self.assertRaises(ollama.OllamaError):
            ollama.extract_points("draft", host=self.fake.url)

    def test_stage2_diversity_options_and_prompt(self):
        from stylecast import prompts

        self.fake.reply("A styled script.")
        out = ollama.rewrite_points(["A.", "B."], style_profile="PROFILE",
                                    style_sample="SAMPLE TEXT", minutes=2, host=self.fake.url)
        self.assertEqual(out, "A styled script.")
        body = self.fake.requests[0]["json"]
        opts = body["options"]
        self.assertEqual(opts["temperature"], 0.95)
        self.assertEqual(opts["min_p"], 0.08)
        self.assertEqual(opts["top_k"], 60)
        self.assertEqual(opts["repeat_penalty"], 1.15)
        self.assertIn("num_ctx", opts)
        system = body["messages"][0]["content"]
        self.assertTrue(system.startswith(prompts.REWRITE_SYSTEM))
        self.assertIn("PROFILE", system)
        self.assertIn("<writing_sample>\nSAMPLE TEXT\n</writing_sample>", system)
        self.assertEqual(body["messages"][1]["content"],
                         prompts.rewrite_user_message(["A.", "B."], 2))


class CliOllamaTests(OllamaTestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_end_to_end(self):
        self.fake.reply("- Remote work grew.\n- Trust matters.")
        self.fake.reply("Moreover, remote work grew \u2014 basically everywhere. Trust matters.")
        with tempfile.TemporaryDirectory() as d:
            src, dst, pts = Path(d, "draft.txt"), Path(d, "out.txt"), Path(d, "p.md")
            src.write_text("Remote work grew. Trust matters.")
            code, out, err = self.run_cli(
                "-i", str(src), "-o", str(dst), "--ollama", "--ollama-host", self.fake.url,
                "--points-out", str(pts),
            )
            self.assertEqual(code, 0, err)
            # The linter still runs on the local model's output.
            self.assertEqual(dst.read_text(), "Remote work grew, everywhere. Trust matters.\n")
            self.assertEqual(pts.read_text(), "- Remote work grew.\n- Trust matters.\n")
        self.assertEqual(len(self.fake.requests), 2)
        stage1, stage2 = (r["json"] for r in self.fake.requests)
        self.assertEqual(stage1["model"], "qwen2.5:7b")
        self.assertEqual(stage1["options"]["temperature"], 0.2)
        self.assertEqual(stage2["options"]["repeat_penalty"], 1.15)
        self.assertIn("MEASURED STYLE PROFILE", stage2["messages"][0]["content"])
        self.assertIn("Sentence-length variance", out)

    def test_model_flag_and_points_in_skip_stage1(self):
        self.fake.reply("Script.")
        with tempfile.TemporaryDirectory() as d:
            src, dst, pts = Path(d, "d.txt"), Path(d, "o.txt"), Path(d, "p.md")
            src.write_text("draft")
            pts.write_text("- Only point.\n")
            code, _, err = self.run_cli(
                "-i", str(src), "-o", str(dst), "--ollama", "--ollama-host", self.fake.url,
                "--model", "llama3.1:8b", "--points-in", str(pts), "-q",
            )
            self.assertEqual(code, 0, err)
        self.assertEqual(len(self.fake.requests), 1)
        self.assertEqual(self.fake.requests[0]["json"]["model"], "llama3.1:8b")

    def test_unreachable_server_exits_with_hint(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "d.txt")
            src.write_text("draft")
            code, _, _ = self.run_cli(
                "-i", str(src), "-o", str(Path(d, "o.txt")), "--ollama",
                "--ollama-host", free_port_url(), "--ollama-timeout", "5",
            )
        self.assertIn("ollama serve", str(code))
        self.assertIn("--prompt-only", str(code))

    def test_cannot_combine_with_no_api_modes(self):
        for flag in ("--local-only", "--prompt-only"):
            code, _, _ = self.run_cli("-i", str(SAMPLE), "-o", "-", "--ollama", flag)
            self.assertIn("can't be combined", str(code))

    def test_ollama_path_does_not_need_anthropic(self):
        self.fake.reply("- P.")
        self.fake.reply("Script text.")
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "d.txt"), Path(d, "o.txt")
            src.write_text("draft")
            code = (
                "import sys; sys.modules['anthropic'] = None\n"
                "from stylecast.cli import main\n"
                f"sys.exit(main(['-i', {str(src)!r}, '-o', {str(dst)!r}, '--ollama', "
                f"'--ollama-host', {self.fake.url!r}, '-q']))\n"
            )
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               cwd=SAMPLE.parent)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(dst.read_text(), "Script text.\n")


if __name__ == "__main__":
    unittest.main()
