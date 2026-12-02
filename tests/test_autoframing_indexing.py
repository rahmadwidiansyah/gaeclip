"""Regression tests for the bisect/dict-index refactors in autoframing.

These compare the new helpers against the original scan-based reference
implementations so the optimization cannot silently change framing output.
"""

import random
import unittest
from bisect import bisect_right, bisect_left

from gaeclip.autoframing import _continuity_from_sorted, _series_stamps
from gaeclip.speaker_score import (av_correlation, continuity_from_boxes,
                                   window_median)


class ContinuityIndexTests(unittest.TestCase):
    def test_matches_reference_scan(self):
        rng = random.Random(7)
        for _ in range(300):
            stamps = sorted(round(rng.uniform(0, 20), 3)
                            for _ in range(rng.randint(0, 40)))
            for _ in range(10):
                stamp = round(rng.uniform(-1, 22), 3)
                self.assertEqual(
                    _continuity_from_sorted(stamps, stamp, 0.5),
                    continuity_from_boxes(stamps, stamp, 0.5),
                    (stamps, stamp),
                )


class WindowMedianIndexTests(unittest.TestCase):
    def test_end_index_matches_reference(self):
        rng = random.Random(11)
        for _ in range(200):
            series = sorted(
                (round(rng.uniform(0, 20), 3), round(rng.uniform(0, 1), 3))
                for _ in range(rng.randint(0, 60))
            )
            stamps = _series_stamps(series)
            for _ in range(10):
                now = round(rng.uniform(0, 22), 3)
                end = bisect_right(stamps, now + 1e-9)
                for window_ms in (150, 500, 1000):
                    self.assertEqual(
                        window_median(series, now, window_ms, end=end),
                        window_median(series, now, window_ms),
                        (series, now, window_ms),
                    )


class AVCorrelationTailTests(unittest.TestCase):
    def test_tail_slice_matches_full_series(self):
        rng = random.Random(17)
        for _ in range(200):
            lip = sorted(
                (round(rng.uniform(0, 20), 3), round(rng.uniform(0, 1), 3))
                for _ in range(rng.randint(0, 60))
            )
            vad = [(round(i * 0.1, 3), round(rng.uniform(0, 1), 3))
                   for i in range(200)]
            lip_stamps = _series_stamps(lip)
            vad_stamps = _series_stamps(vad)
            for _ in range(5):
                window_end = round(rng.uniform(0, 20), 3)
                lip_end = bisect_right(lip_stamps, window_end + 1e-9)
                lip_upto = lip[lip_end - 1][0] if lip_end else 0.0
                av_now = max(lip_upto, vad_stamps[-1])
                cutoff = av_now - 1.2 - 1e-9
                start = bisect_left(lip_stamps, cutoff)
                vad_start = bisect_left(vad_stamps, cutoff)
                self.assertEqual(
                    av_correlation(lip[start:lip_end], vad[vad_start:],
                                   window_ms=1200, min_samples=3),
                    av_correlation(lip[:lip_end], vad,
                                   window_ms=1200, min_samples=3),
                )


class BoxWindowIndexTests(unittest.TestCase):
    def test_last_box_selection_matches_scan(self):
        rng = random.Random(13)
        for _ in range(300):
            boxes = sorted(
                (round(rng.uniform(0, 20), 3), (0, 0, 1, 1))
                for _ in range(rng.randint(0, 40))
            )
            stamps = _series_stamps(boxes)
            step = 0.5
            for _ in range(10):
                now = round(rng.uniform(0, 20), 3)
                scan = [(stamp, box) for stamp, box in boxes
                        if now - step - 1e-6 <= stamp <= now + 1e-6]
                idx = bisect_right(stamps, now + 1e-6) - 1
                indexed = None
                if idx >= 0 and stamps[idx] >= now - step - 1e-6:
                    indexed = boxes[idx][1]
                expected = scan[-1][1] if scan else None
                self.assertEqual(indexed, expected, (boxes, now))


if __name__ == "__main__":
    unittest.main()
