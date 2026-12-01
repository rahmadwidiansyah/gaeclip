"""Tests for resilient parsing and reporting of Gemini curation responses."""

import json
import unittest

from gaeclip.curation import (
    _diagnose_response,
    classify_gemini_error,
    curate_with_fallback,
    parse_discovery_pool,
)
from gaeclip.errors import AiCurationError, ExternalCommandError
from gaeclip.schemas import TranscriptLine


def _lines():
    return [
        TranscriptLine(
            line_id=f"l{i + 1:06d}", start=i * 10, end=(i + 1) * 10,
            text=f"Kalimat {i}.", language="id", source="youtube_auto",
        )
        for i in range(6)
    ]


def _candidate():
    return {
        "candidate_id": "c000001",
        "start_line_id": "l000001",
        "end_line_id": "l000004",
        "title": "Judul menarik",
        "reason": "Alasan lengkap",
        "score": 0.9,
        "hook_strength": 0.9,
        "payoff_strength": 0.8,
        "context_completeness": 0.8,
        "standalone_clarity": 0.9,
        "information_density": 0.7,
        "novelty": 0.6,
        "clipability": 0.8,
    }


class ParseLeniencyTests(unittest.TestCase):
    def test_bare_array_is_accepted(self):
        raw = json.dumps([_candidate()])
        valid, invalid = parse_discovery_pool(raw, _lines(), 30, 60)
        self.assertEqual(len(valid), 1)
        self.assertEqual(invalid, [])

    def test_clips_alias_is_accepted(self):
        raw = json.dumps({"clips": [_candidate()]})
        valid, invalid = parse_discovery_pool(raw, _lines(), 30, 60)
        self.assertEqual(len(valid), 1)
        self.assertEqual(invalid, [])

    def test_unknown_object_still_rejected(self):
        with self.assertRaises(Exception):
            parse_discovery_pool(json.dumps({"foo": [_candidate()]}), _lines(), 30, 60)

    def test_diagnosis_reports_top_level_shape(self):
        self.assertIn("json=array candidates=1", _diagnose_response(json.dumps([_candidate()])))
        self.assertIn("json=object candidates=1",
                      _diagnose_response(json.dumps({"clips": [_candidate()]})))
        self.assertIn("json=object candidates=invalid",
                      _diagnose_response(json.dumps({"foo": []})))


class AggregatedFailureTests(unittest.TestCase):
    def test_report_survives_strict_ai_failure(self):
        err = ExternalCommandError(
            "504 DEADLINE_EXCEEDED | Gemini failed after 18 attempts "
            "(503x8, 504x8, 404x2). No provider succeeded."
        )
        err.code = 504

        class Curator:
            provider_name = "gemini"

            def curate(self, transcript):
                raise err

        with self.assertRaises(AiCurationError) as ctx:
            curate_with_fallback(_lines(), Curator(), 30, 60, 3, strict_ai=True)
        message = str(ctx.exception)
        self.assertIn("503x8", message)
        self.assertIn("Gemini failed after 18 attempts", message)

    def test_status_code_still_drives_failure_kind(self):
        err = ExternalCommandError("deadline expired | 503x8 504x8 404x2")
        err.code = 504
        self.assertEqual(classify_gemini_error(err), "gemini_timeout")


if __name__ == "__main__":
    unittest.main()
