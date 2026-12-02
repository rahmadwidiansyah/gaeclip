"""Parallel clip-pipeline regression tests (ordering, caps, cleanup)."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_roadmap import _make_vtt


class ParallelClipPipelineTests(unittest.TestCase):
    def _run(self, *, clips=3, burn_subtitles=True):
        from gaeclip import pipeline as pipe_mod
        from gaeclip.config import Settings

        state = {
            "download_active": 0,
            "download_max": 0,
            "render_active": 0,
            "render_max": 0,
            "order": [],
        }
        lock = threading.Lock()

        def fake_section(url, output_dir, start, end, name, yt_dlp="yt-dlp"):
            with lock:
                state["download_active"] += 1
                state["download_max"] = max(state["download_max"],
                                            state["download_active"])
            try:
                time.sleep(0.15)
                path = Path(output_dir) / f"{name}.mp4"
                path.write_bytes(b"x" * 1000)
                return path
            finally:
                with lock:
                    state["download_active"] -= 1

        def fake_render(source, output, start=0, duration=0, subtitles=None,
                        **kwargs):
            with lock:
                state["render_active"] += 1
                state["render_max"] = max(state["render_max"],
                                          state["render_active"])
            try:
                time.sleep(0.1)
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_bytes(b"x" * 200_000)
                Path(output).with_name(f"{Path(output).stem}_crop.txt").write_text("crop")
                state["order"].append(Path(output).stem)
                return Path(output)
            finally:
                with lock:
                    state["render_active"] -= 1

        def fake_metadata(*args, **kwargs):
            return {"description": "", "hashtags": [], "source": "failed",
                    "provider": None, "model": None, "updated_at": 0.0}

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env()
            object.__setattr__(settings, "storage_root", Path(directory))
            object.__setattr__(settings, "clip_download_concurrency", 2)
            object.__setattr__(settings, "clip_process_concurrency", 1)
            object.__setattr__(settings, "cleanup_intermediate_on_complete", True)
            with (
                patch.object(pipe_mod, "video_metadata",
                             lambda url, yt_dlp="yt-dlp": {"duration": 400}),
                patch.object(pipe_mod, "download_subtitles",
                             lambda url, source_dir, language="id", yt_dlp="yt-dlp":
                             self._subtitles(source_dir)),
                patch.object(pipe_mod, "download_video_section", fake_section),
                patch.object(pipe_mod, "render_static_vertical", fake_render),
                patch.object(pipe_mod, "_clip_metadata_best_effort", fake_metadata),
            ):
                result = pipe_mod.generate_from_url(
                    "https://www.youtube.com/watch?v=test",
                    settings=settings, min_duration=30, max_duration=60,
                    max_clips=clips, burn_subtitles=burn_subtitles,
                )
        return result, state

    @staticmethod
    def _subtitles(source_dir):
        Path(source_dir).mkdir(parents=True, exist_ok=True)
        subtitle_file = Path(source_dir) / "subtitles.id.vtt"
        _make_vtt(subtitle_file, cues=40, step=10)
        return subtitle_file

    def test_parallel_caps_and_deterministic_order(self):
        result, state = self._run(clips=3)
        expected = [c.candidate_id for c in result.curation.candidates]
        actual = [c.candidate_id for c in result.clips]
        self.assertEqual(actual, expected[:len(actual)])
        self.assertEqual([t.clip_id for t in result.clip_tasks],
                         [c.candidate_id for c in result.curation.candidates])
        self.assertEqual(state["render_max"], 1)
        self.assertGreaterEqual(state["download_max"], 2)

    def test_temp_artifacts_removed(self):
        result, _ = self._run(clips=2)
        self.assertTrue(result.clips)
        job_root = result.source.parent
        self.assertEqual(list((job_root / "source").glob("*.mp4")), [])
        self.assertEqual(list((job_root / "clips").glob("*.ass")), [])
        self.assertEqual(list((job_root / "clips").glob("*_crop.txt")), [])

    def test_audio_removed_after_transcription(self):
        from gaeclip import pipeline as pipe_mod
        from gaeclip.config import Settings
        from gaeclip.schemas import TranscriptLine

        audio_paths = []

        def fake_audio(url, source_dir, yt_dlp="yt-dlp"):
            Path(source_dir).mkdir(parents=True, exist_ok=True)
            path = Path(source_dir) / "audio.wav"
            path.write_bytes(b"a" * 1000)
            audio_paths.append(path)
            return path

        def fake_transcribe(path, **kwargs):
            return [
                TranscriptLine(line_id="l000001", start=0.0, end=20.0,
                               text="Halo dunia ini contoh", source="faster_whisper"),
                TranscriptLine(line_id="l000002", start=20.0, end=40.0,
                               text="Pembahasan yang cukup lengkap", source="faster_whisper"),
            ]

        def fake_section(url, output_dir, start, end, name, yt_dlp="yt-dlp"):
            return Path(output_dir) / f"{name}.mp4"

        def fake_render(source, output, **kwargs):
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_bytes(b"x" * 200_000)
            return Path(output)

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings.from_env()
            object.__setattr__(settings, "storage_root", Path(directory))
            object.__setattr__(settings, "transcript_source", "whisper_only")
            with (
                patch.object(pipe_mod, "video_metadata",
                             lambda url, yt_dlp="yt-dlp": {"duration": 60}),
                patch.object(pipe_mod, "download_audio", fake_audio),
                patch.object(pipe_mod, "transcribe_with_whisper", fake_transcribe),
                patch.object(pipe_mod, "download_video_section", fake_section),
                patch.object(pipe_mod, "render_static_vertical", fake_render),
                patch.object(pipe_mod, "_clip_metadata_best_effort",
                             lambda **kwargs: {"description": "", "hashtags": [],
                                               "source": "failed", "updated_at": 0.0}),
            ):
                result = pipe_mod.generate_from_url(
                    "https://www.youtube.com/watch?v=test",
                    settings=settings, min_duration=30, max_duration=60,
                    max_clips=1, burn_subtitles=False,
                )
        self.assertTrue(audio_paths)
        self.assertFalse(audio_paths[0].exists())
        self.assertTrue(result.clips)


if __name__ == "__main__":
    unittest.main()
