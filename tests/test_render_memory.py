import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gaeclip import media
from gaeclip.branding import BrandPlan, build_brand_chains
from gaeclip.errors import ExternalCommandError, ValidationError
from gaeclip.jobs import JobRecord, JobRepository
from gaeclip.storage import JobStorage
from test_settings_api import FakeRedis as FullFakeRedis


def _plan(bg_blur: bool = True) -> BrandPlan:
    return BrandPlan(
        template="creator_outro", window=(8.0, 10.0), bg_blur=bg_blur,
        blur_sigma=20, dim=0.35, avatar_path=None, show_avatar=False,
        show_name=True, channel_name="Channel", avatar_size=258,
        avatar_xy=None, font_size=58, text_x="(w-text_w)/2", text_y=508,
        box=None, additional_text=None, additional_fs=34,
        additional_xy=None, animation="fade", width=608, height=1080,
        fps=50.0,
    )


class CommandErrorTests(unittest.TestCase):
    def test_signal_and_both_stderr_ends_reported(self):
        error = subprocess.CalledProcessError(
            -9, ["ffmpeg"], stderr="FATAL first line\n" + "x" * 2000 + "\nQUEUE last line"
        )
        with patch.object(media.subprocess, "run", side_effect=error):
            with self.assertRaises(ExternalCommandError) as ctx:
                media.run_command(["ffmpeg"])
        text = str(ctx.exception)
        self.assertIn("signal=9", text)
        self.assertIn("FATAL first line", text)
        self.assertIn("QUEUE last line", text)


class BrandingGraphTests(unittest.TestCase):
    def test_short_bg_input_replaces_full_frame_split(self):
        graph = build_brand_chains(
            "crop=608:1080:0:0", _plan(), "", "fontfile='x'", 10.0,
            bg_input="[2:v]",
        )
        self.assertNotIn("split=2", graph)
        self.assertIn("[2:v]setpts=PTS-STARTPTS", graph)
        self.assertIn("setpts=PTS+8.000/TB[bend]", graph)

    def test_legacy_graph_unchanged(self):
        graph = build_brand_chains("crop=608:1080:0:0", _plan(), "", "fontfile='x'", 10.0)
        self.assertIn("split=2", graph)


class RenderMemoryTests(unittest.TestCase):
    def test_trajectory_render_caps_threads_and_sendcmd_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src.mp4"
            source.write_bytes(b"x")
            output = Path(tmp) / "out.mp4"
            keyframes = [
                (0.0, 0.5, 0.5, 0.4, 0.8, 0),
                (30.0, 0.5, 0.5, 0.4, 0.8, 0),
                (60.0, 0.5, 0.5, 0.4, 0.8, 0),
            ]
            with patch.object(media, "probe_dimensions", return_value=(1920, 1080)), \
                 patch.object(media, "verify_clip"), \
                 patch.object(media, "run_command") as run:
                media.render_trajectory_vertical(
                    source, output, keyframes, fps=50.0, duration=60.0
                )
            cmd = run.call_args[0][0]
            self.assertEqual(cmd[cmd.index("-filter_threads") + 1], "2")
            self.assertEqual(cmd[cmd.index("-threads") + 1], "4")
            filter_arg = cmd[cmd.index("-vf") + 1]
            cmdfile = Path(re.search(r"sendcmd=f='([^']+)'", filter_arg).group(1))
            # 60 s at output fps (50 Hz) x 4 axes = 12000 lines; previously
            # capped at 10 Hz yielding only 2400. The new default matches fps.
            self.assertLessEqual(len(cmdfile.read_text().splitlines()), 12001)


class StorageGuardTests(unittest.TestCase):
    def test_existing_job_folder_has_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = JobStorage(root, "job_x")
            storage.create()
            with self.assertRaises(ValidationError) as ctx:
                storage.create()
            self.assertIn("sudah ada", str(ctx.exception))


class WorkerDuplicateTests(unittest.TestCase):
    def test_terminal_job_is_not_reprocessed(self):
        import gaeclip.worker as worker_mod

        client = FullFakeRedis()
        repository = JobRepository(client)
        record = JobRecord("job_terminal", "https://youtu.be/x", "id")
        record.status = "failed"
        record.stage = "failed"
        record.error = {"code": "ORIGINAL", "message": "cause asli"}
        repository.save(record)

        with patch.object(worker_mod, "_redis", return_value=client), \
             patch.object(worker_mod, "generate_from_url") as generate:
            worker_mod.process_job("job_terminal")
        generate.assert_not_called()
        self.assertEqual(repository.get("job_terminal").error["code"], "ORIGINAL")


if __name__ == "__main__":
    unittest.main()
