import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gaeclip.curation import GeminiCurator, curate_with_fallback
from gaeclip.errors import AiCurationError, ValidationError
from test_curation_v2 import FakeCurator, block_lines


class _Response:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = None


class StrictAiTests(unittest.TestCase):
    def setUp(self):
        self.lines = block_lines(20, 10)

    def test_strict_fails_immediately_when_ai_response_rejected(self):
        curator = FakeCurator(error=ValidationError("LLM returned no usable candidates"))
        events = []
        with self.assertRaises(AiCurationError) as ctx:
            curate_with_fallback(
                self.lines, curator, min_duration=30, max_duration=60,
                max_clips=3, strict_ai=True,
                on_event=lambda *args: events.append(args),
            )
        self.assertIn("no usable candidates", str(ctx.exception))
        self.assertTrue(events)
        self.assertEqual(events[0][1], "AI ditolak")

    def test_strict_fails_when_ai_not_configured(self):
        with self.assertRaises(AiCurationError):
            curate_with_fallback(
                self.lines, None, min_duration=30, max_duration=60,
                max_clips=3, strict_ai=True,
                skipped_reason="AI tidak dicoba (GEMINI_API_KEY kosong)",
            )

    def test_default_keeps_heuristic_fallback(self):
        curator = FakeCurator(error=ValidationError("LLM returned no usable candidates"))
        result = curate_with_fallback(
            self.lines, curator, min_duration=30, max_duration=60, max_clips=3
        )
        self.assertEqual(result.curation_method, "heuristic")

    def test_invalid_response_gets_one_strict_retry(self):
        payload = {"candidates": [{
            "candidate_id": "c000001", "start_line_id": "l000001",
            "end_line_id": "l000005", "title": "Hook yang kuat",
            "reason": "Setup dan payoff lengkap", "score": 0.9,
            "hook_strength": 0.9, "payoff_strength": 0.9,
            "context_completeness": 0.8, "standalone_clarity": 0.8,
            "information_density": 0.7, "novelty": 0.7, "clipability": 0.8,
        }]}
        ctx = SimpleNamespace(providers=[object()], config=object(), health=object(), job_id="job_x")
        curator = GeminiCurator(
            "key", model="m", min_duration=30, max_duration=60,
            max_clips=3, pool_ctx=ctx,
        )
        calls = []
        responses = [
            (_Response("not json"), {}),
            (_Response(json.dumps(payload)), {"model_used": "m"}),
        ]

        def fake_pool(*args, **kwargs):
            calls.append(kwargs)
            return responses[len(calls) - 1]

        with patch("gaeclip.gemini_pool.generate_via_pool", side_effect=fake_pool):
            result = curator.curate(self.lines)
        self.assertEqual(len(calls), 2)
        self.assertIn("OUTPUT CONTRACT (retry)", calls[1]["contents"])
        self.assertEqual(result.curation_method, "ai")
        self.assertEqual(len(result.candidates), 1)


if __name__ == "__main__":
    unittest.main()
