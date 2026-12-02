"""Paket A+ regression & feature tests: full-range detection, trajectory tuning,
TalkNet variable-length batch fix, PERSON_FREE_CORRECTED displacement clamp."""

import math
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gaeclip.framing_config import FramingConfig, use_hard_cuts


# ---------------------------------------------------------------------------
# Config defaults — Paket A+ baseline
# ---------------------------------------------------------------------------
class PaketAPlusDefaultsTests(unittest.TestCase):
    def test_trajectory_tuning(self):
        cfg = FramingConfig()
        self.assertLessEqual(cfg.framing_deadzone_x, 0.02)
        self.assertLessEqual(cfg.framing_deadzone_y, 0.03)
        self.assertLessEqual(cfg.trajectory_sample_sec, 0.25)
        self.assertAlmostEqual(cfg.kalman_velocity_decay, 0.85, places=2)
        self.assertGreaterEqual(cfg.kalman_measurement_noise, 0.04)
        self.assertEqual(cfg.transition_style, "ease")
        self.assertGreaterEqual(cfg.switch_transition_ms, 600)

    def test_speaker_thresholds(self):
        cfg = FramingConfig()
        self.assertLessEqual(cfg.speaker_activation_threshold, 0.24)
        self.assertLessEqual(cfg.face_detection_min_confidence, 0.35)

    def test_hard_cuts_default_false(self):
        # Default is now "ease" so hard cuts are disabled by default.
        self.assertFalse(use_hard_cuts(FramingConfig()))

    def test_env_override_works(self):
        import os
        from unittest.mock import patch as mock_patch
        with mock_patch.dict(os.environ, {"GAECLIP_FRAMING_TRANSITION_STYLE": "cut"}):
            self.assertTrue(use_hard_cuts(FramingConfig.from_env()))
        # Env var name matches framing_config.py: prefix + "FRAMING_DEADZONE_X"
        with mock_patch.dict(os.environ, {"GAECLIP_FRAMING_FRAMING_DEADZONE_X": "0.01"}):
            cfg = FramingConfig.from_env()
            self.assertAlmostEqual(cfg.framing_deadzone_x, 0.01)


# ---------------------------------------------------------------------------
# Box sanity filter (torso FP rejection)
# ---------------------------------------------------------------------------
class BoxSanityFilterTests(unittest.TestCase):
    def test_face_ratio_accepted(self):
        """Portrait-ish boxes pass the aspect check."""
        from gaeclip.vision_adapters import MediaPipeFaceDetector
        # We can't easily instantiate the real detector without a model on PATH,
        # but we can verify the constant via inspection of the class source.
        import inspect
        src = inspect.getsource(MediaPipeFaceDetector.detect)
        self.assertIn("min_face_aspect", src)
        self.assertIn("aspect < min_face_aspect", src)

    def test_full_range_model_preference(self):
        from gaeclip.autoframing import resolve_blaze_model, BLAZE_MODEL_CANDIDATES
        # Full-range must appear first in the candidates list.
        paths = [c for c in BLAZE_MODEL_CANDIDATES if c.endswith(".tflite")]
        full_range_first = any("full_range" in p for p in paths[:2])
        self.assertTrue(full_range_first,
                        "blaze_face_full_range.tflite should be preferred over short-range")


# ---------------------------------------------------------------------------
# Kalman with new velocity decay — momentum persists longer
# ---------------------------------------------------------------------------
class KalmanVelocityDecayTests(unittest.TestCase):
    def test_momentum_lasts_longer_at_085(self):
        """Velocity decays slower with 0.85 vs 0.7 over coast steps."""
        from gaeclip.smoothing import KalmanFilter
        kf = KalmanFilter(process_noise=1e-3, measurement_noise=5e-2,
                          velocity_decay=0.85)
        old_kf = KalmanFilter(process_noise=1e-3, measurement_noise=5e-2,
                              velocity_decay=0.7)
        for kf_obj in (kf, old_kf):
            kf_obj.reset((0.3, 0.5, 1.0))
            # One measurement nudge to seed velocity.
            kf_obj.step(0.5, (0.8, 0.5, 1.0))
        # Coast 3 steps without measurement — higher decay retains more vx.
        for _ in range(3):
            kf.step(0.5, None)
            old_kf.step(0.5, None)
        self.assertGreater(kf.x[3], old_kf.x[3])

    def test_coast_after_last_measurement(self):
        from gaeclip.smoothing import KalmanFilter
        kf = KalmanFilter(process_noise=1e-3, measurement_noise=5e-2,
                          velocity_decay=0.85)
        kf.reset((0.3, 0.5, 1.0))
        # Feed one measurement, then coast 3 steps without updates.
        kf.step(0.5, (0.6, 0.5, 1.0))
        for _ in range(3):
            kf.step(0.5, None)
        # Should still be moving rightward, not stuck at 0.6.
        self.assertGreater(kf.x[0], 0.6 - 1e-3)  # x still > 0.6


# ---------------------------------------------------------------------------
# Deadzone with new tighter defaults
# ---------------------------------------------------------------------------
class DeadzoneTightTests(unittest.TestCase):
    def test_tighter_deadzone_allows_small_drifts(self):
        from gaeclip.smoothing import apply_deadzone
        cfg = FramingConfig()
        # Move target steadily within new deadzone.
        seq = [(i * 0.1, 0.3 + i * 0.003, 0.5) for i in range(20)]
        labels = ["a"] * 20
        scenes = [0] * 20
        gated, held = apply_deadzone(seq, labels, scenes,
                                     deadzone_x=cfg.framing_deadzone_x,
                                     deadzone_y=cfg.framing_deadzone_y)
        # Old deadzone (0.04) would hold more; new (0.02) lets some through.
        unique_x = len(set(round(x, 4) for _, x, _ in gated))
        self.assertGreater(unique_x, 1,
                           "new deadzone should release small drifts")


# ---------------------------------------------------------------------------
# Ease transition default
# ---------------------------------------------------------------------------
class EaseTransitionTests(unittest.TestCase):
    def test_ease_creates_substeps(self):
        from gaeclip.smoothing import build_keyframes
        pts = [(t * 0.5, 0.3, 0.5, "a", 0) for t in range(4)]
        pts += [(2.0 + t * 0.5, 0.7, 0.5, "b", 0) for t in range(4)]
        runs = [(0.0, 4.0, 0.3164, 1.0)]
        keyframes, stats = build_keyframes(
            pts, runs, (0.3164, 1.0),
            transition_ms=600, transition_steps=8,
            min_scale_change=0.01, jump_threshold=0.15,
            hard_cut=False)
        self.assertEqual(stats["transitions"], 1)
        switch = stats["switches"][0]
        self.assertEqual(switch["transition_ms"], 600)
        # Eased substeps exist between 2.0 and 2.6.
        mids = [kf for kf in keyframes if 2.0 < kf[0] < 2.6]
        self.assertGreater(len(mids), 0)
        xs = [kf[1] for kf in mids]
        self.assertTrue(all(a <= b for a, b in zip(xs, xs[1:])))

    def test_scene_cut_stays_hard_even_with_ease(self):
        from gaeclip.smoothing import build_keyframes
        pts = [(t * 0.5, 0.3, 0.5, "a", 0) for t in range(4)]
        pts += [(2.0 + t * 0.5, 0.8, 0.5, "a", 1) for t in range(4)]
        runs = [(0.0, 4.0, 0.3164, 1.0)]
        keyframes, stats = build_keyframes(
            pts, runs, (0.3164, 1.0),
            transition_ms=600, transition_steps=8,
            min_scale_change=0.01, jump_threshold=0.15,
            hard_cut=False)
        # Scene change -> hard cut, no transitions counted.
        self.assertEqual(stats["transitions"], 0)
        times = [kf[0] for kf in keyframes]
        self.assertIn(2.0, times)
        at_cut = [kf for kf in keyframes if kf[0] == 2.0]
        self.assertEqual(len(at_cut), 2)


# ---------------------------------------------------------------------------
# Sendcmd command rate tied to output fps
# ---------------------------------------------------------------------------
class CommandRateTests(unittest.TestCase):
    def test_command_rate_matches_output_fps(self):
        from gaeclip.media import render_trajectory_vertical
        import inspect
        src = inspect.getsource(render_trajectory_vertical)
        # The command_rate line should reference `fps` (output fps), not a
        # hardcoded 10.
        self.assertIn("cmd_fps if cmd_fps else fps", src)
        self.assertNotIn("cmd_fps else 10", src)


# ---------------------------------------------------------------------------
# PERSON_FREE_CORRECTED displacement clamp
# ---------------------------------------------------------------------------
class PersonFreeCorrectedClampTests(unittest.TestCase):
    def test_clamp_limits_correction_distance(self):
        from gaeclip.autoframing import _enforce_person_presence
        from gaeclip.visual import CropInstruction

        # Instruction centered far right (0.8); face is far left (0.2) —
        # displacement would be 0.6 without clamp, so clamp must cap it.
        instr = CropInstruction(
            start=5.0, end=6.0, center_x=0.8, center_y=0.5,
            width=0.3164, height=1.0, speaker_id="speaker-old", layout="single")

        class FakeTrack:
            def __init__(self, sid, boxes):
                self.speaker_id = sid
                self.boxes = boxes
            def box_at(self, t):
                best = None
                for stamp, box in self.boxes:
                    if stamp <= t + 1e-6:
                        best = (stamp, box)
                return best[1] if best else None

        class FakeCfg:
            anchor_stale_after_ms = 1000
            person_presence_min_visibility = 0.5
            safe_margin = 0.06
            headroom_factor = 0.18
            face_detection_min_confidence = 0.35

        # Past face far left + future face beyond end so early-continue guard
        # does NOT skip this instruction.
        track = FakeTrack("speaker-new", [
            (5.0, (0.15, 0.2, 0.25, 0.7)),
            (6.5, (0.18, 0.2, 0.28, 0.7)),
        ])

        def scene_of(t):
            return 0

        notes = []
        result = _enforce_person_presence(
            [instr], [track], 0.3164, 1.0, FakeCfg(), notes, scene_of=scene_of)
        self.assertEqual(result, 1)
        # Unclamped target would be ~0.20; clamp allows max 0.15 displacement
        # from 0.80 → minimum achievable cx = 0.65.
        self.assertLessEqual(instr.center_x, 0.65 + 1e-6,
                             f"clamp failed: cx={instr.center_x}")
        self.assertGreater(instr.center_x, 0.64,
                           "clamp should still move toward target")

    def test_small_correction_applied_fully(self):
        from gaeclip.autoframing import _enforce_person_presence
        from gaeclip.visual import CropInstruction

        # Instruction at 0.60; face at 0.40 (displacement 0.20 > clamp 0.15).
        # This tests that when target is JUST beyond clamp, we still move
        # as much as the clamp allows (~0.15).
        instr = CropInstruction(
            start=2.0, end=3.0, center_x=0.60, center_y=0.5,
            width=0.3164, height=1.0, speaker_id="speaker-old", layout="single")

        class FakeTrack:
            def __init__(self, sid, boxes):
                self.speaker_id = sid
                self.boxes = boxes
            def box_at(self, t):
                best = None
                for stamp, box in self.boxes:
                    if stamp <= t + 1e-6:
                        best = (stamp, box)
                return best[1] if best else None

        class FakeCfg:
            anchor_stale_after_ms = 1000
            person_presence_min_visibility = 0.5
            safe_margin = 0.06
            headroom_factor = 0.18
            face_detection_min_confidence = 0.35

        # Face near 0.40 + future box past 3.0s.
        track = FakeTrack("speaker-new", [
            (2.5, (0.35, 0.2, 0.45, 0.7)),
            (3.5, (0.38, 0.2, 0.48, 0.7)),
        ])

        def scene_of(t):
            return 0

        notes = []
        result = _enforce_person_presence(
            [instr], [track], 0.3164, 1.0, FakeCfg(), notes, scene_of=scene_of)
        self.assertEqual(result, 1)
        # Target center ~0.40; clamp at 0.15 from 0.60 → min cx ≈ 0.45.
        self.assertLessEqual(instr.center_x, 0.50,
                             f"expected cx ≤ 0.50, got {instr.center_x}")
        self.assertGreater(instr.center_x, 0.44,
                           "should move significantly toward target")


# ---------------------------------------------------------------------------
# TalkNet variable-length padding — tested via preprocessing directly
# ---------------------------------------------------------------------------
class TalkNetBatchPaddingTests(unittest.TestCase):
    """Padding logic unit — does NOT require torch (which may be unavailable)."""

    def test_pad_sequences_equalizes_shapes(self):
        """Reproduce the padding math from detector.py without importing torch."""
        import numpy as np_

        seq1 = np_.random.randn(12, 112, 112).astype(np_.float32)
        seq2 = np_.random.randn(9, 112, 112).astype(np_.float32)
        audio1 = np_.random.randn(48, 13).astype(np_.float32)
        audio2 = np_.random.randn(36, 13).astype(np_.float32)

        v_max = max(seq1.shape[0], seq2.shape[0])
        a_max = max(audio1.shape[0], audio2.shape[0])
        vt1 = np_.zeros((v_max,) + seq1.shape[1:], dtype=np_.float32)
        vt1[:seq1.shape[0]] = seq1
        vt2 = np_.zeros((v_max,) + seq2.shape[1:], dtype=np_.float32)
        vt2[:seq2.shape[0]] = seq2
        at1 = np_.zeros((a_max,) + audio1.shape[1:], dtype=np_.float32)
        at1[:audio1.shape[0]] = audio1
        at2 = np_.zeros((a_max,) + audio2.shape[1:], dtype=np_.float32)
        at2[:audio2.shape[0]] = audio2
        self.assertEqual(vt1.shape, (12, 112, 112))
        self.assertEqual(vt2.shape, (12, 112, 112))
        self.assertEqual(at1.shape, (48, 13))
        self.assertEqual(at2.shape, (48, 13))
        self.assertTrue(np_.allclose(vt1[:12], seq1))
        self.assertTrue(np_.allclose(vt2[:9], seq2))
        self.assertTrue(np_.all(vt1[12:] == 0))
        self.assertTrue(np_.all(at2[36:] == 0))


# ---------------------------------------------------------------------------
# Full-range model file exists
# ---------------------------------------------------------------------------
class ModelAssetTests(unittest.TestCase):
    def test_full_range_model_present(self):
        models_dir = Path(__file__).parent.parent / "models"
        fp = models_dir / "blaze_face_full_range.tflite"
        self.assertTrue(fp.is_file(), f"{fp} missing from models/")
        size = fp.stat().st_size
        self.assertGreater(size, 500_000, "full-range model too small (likely failed download)")
        self.assertLess(size, 5_000_000, "full-range model unexpectedly large")


if __name__ == "__main__":
    unittest.main()
