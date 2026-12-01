import os
import threading
import unittest
from unittest.mock import patch

from gaeclip import notifications
from gaeclip.app_settings import AppSettings
from gaeclip.errors import GaeclipError, ValidationError
from test_app_settings import FakeRedis


TOKEN = "123456789:AAabcdefghijklmnop"


class SettingsValidationTests(unittest.TestCase):
    def setUp(self):
        self.redis = FakeRedis()
        self.service = AppSettings(self.redis)

    def test_enabling_requires_token_and_chat_id(self):
        with self.assertRaises(ValidationError):
            self.service.set("TELEGRAM_ENABLED", True)
        with self.assertRaises(ValidationError):
            self.service.set_many({
                "TELEGRAM_ENABLED": True,
                "TELEGRAM_CHAT_ID": "12345",
            })
        self.service.set_many({
            "TELEGRAM_ENABLED": True,
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_CHAT_ID": "12345",
        })
        self.assertTrue(self.service.get("TELEGRAM_ENABLED"))

    def test_invalid_token_and_chat_id_rejected(self):
        with self.assertRaises(ValidationError):
            self.service.set("TELEGRAM_BOT_TOKEN", "not-a-token")
        with self.assertRaises(ValidationError):
            self.service.set("TELEGRAM_CHAT_ID", "not a chat")
        with self.assertRaises(ValidationError):
            self.service.set("TELEGRAM_CHAT_ID", "@ab")
        self.service.set("TELEGRAM_CHAT_ID", "@channel_name")
        self.service.set("TELEGRAM_CHAT_ID", "-100123456")

    def test_credentials_cannot_be_removed_while_enabled(self):
        self.service.set_many({
            "TELEGRAM_ENABLED": True,
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_CHAT_ID": "12345",
        })
        with self.assertRaises(ValidationError):
            self.service.reset("TELEGRAM_BOT_TOKEN")
        with self.assertRaises(ValidationError):
            self.service.reset("TELEGRAM_CHAT_ID")
        self.service.set("TELEGRAM_ENABLED", False)
        self.service.reset("TELEGRAM_BOT_TOKEN")
        self.assertEqual(self.service.get("TELEGRAM_BOT_TOKEN"), "")

    def test_bot_token_is_encrypted_and_masked(self):
        with patch.dict(os.environ, {}, clear=False):
            self.service.set("TELEGRAM_BOT_TOKEN", TOKEN)
            stored = self.redis.hashes["gaeclip:settings"]["TELEGRAM_BOT_TOKEN"]
            self.assertTrue(stored.startswith("enc:v1:"))
            self.assertNotIn(TOKEN, stored)
            status = notifications.get_public_status(self.redis)
            self.assertTrue(status["token_configured"])
            self.assertEqual(status["token_suffix"], TOKEN[-4:])
            self.assertNotIn(TOKEN, str(status))


class MessageFormatTests(unittest.TestCase):
    def test_finished_contains_summary_and_clips(self):
        job = {
            "job_id": "job_1",
            "status": "partial",
            "source_url": "https://youtu.be/abc",
            "video": {"title": "Video *penting*", "channel_name": "Channel"},
            "clips": [
                {"clip_id": "c1", "title": "Klip [1]", "score": 0.87, "duration_seconds": 42},
                {"clip_id": "c2", "title": "Klip dua", "score": 0.5},
            ],
            "clip_tasks": [
                {"clip_id": "c1", "status": "done"},
                {"clip_id": "c2", "status": "failed",
                 "error": {"message": "render gagal"}},
            ],
            "curation": {"curation_method": "ai", "provider_name": "Google",
                         "model": "gemini-flash"},
        }
        text = notifications._format_finished(job)
        self.assertIn("Sebagian Gagal", text)
        self.assertIn("`Video *penting*`", text)
        self.assertIn("Klip \\[1]", text)
        self.assertIn("Skor: 87%", text)
        self.assertIn("Durasi: 42 detik", text)
        self.assertIn("Google / gemini-flash", text)
        self.assertIn("render gagal", text)

    def test_failed_contains_stage_and_error(self):
        job = {"job_id": "job_2", "stage": "rendering",
               "source_url": "https://youtu.be/xyz"}
        text = notifications._format_failed(job, "boom *error*")
        self.assertIn("Pemrosesan Gagal", text)
        self.assertIn("rendering", text)
        self.assertIn("job\\_2", text)
        self.assertIn("boom \\*error\\*", text)

    def test_long_message_is_truncated(self):
        text = notifications._truncate("a" * 5000)
        self.assertLessEqual(len(text), notifications.MAX_MESSAGE_LENGTH + 2)
        self.assertTrue(text.endswith("…"))


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.redis = FakeRedis()
        self.job = {"job_id": "job_1", "status": "completed", "source_url": "url"}

    def test_send_test_records_success(self):
        sent = []
        with patch.object(notifications, "_send_text", lambda *args, **kwargs: sent.append(args)):
            result = notifications.send_test(
                self.redis, bot_token=TOKEN, chat_id="12345"
            )
        self.assertTrue(result["sent"])
        self.assertEqual(sent[0][0], TOKEN)
        status = notifications.get_public_status(self.redis)
        self.assertIsNotNone(status["last_sent_at"])
        self.assertEqual(status["last_error"], "")

    def test_send_test_records_failure(self):
        def fail(*args, **kwargs):
            raise GaeclipError("Telegram API 400: Bad Request")

        with patch.object(notifications, "_send_text", fail):
            with self.assertRaises(GaeclipError):
                notifications.send_test(self.redis, bot_token=TOKEN, chat_id="12345")
        status = notifications.get_public_status(self.redis)
        self.assertIn("Bad Request", status["last_error"])

    def test_dispatch_respects_enabled_and_event_flags(self):
        class ImmediateThread:
            def __init__(self, target, **kwargs):
                self.target = target

            def start(self):
                self.target()

        calls = []
        service = AppSettings(self.redis)
        with patch.object(notifications.threading, "Thread", ImmediateThread), \
             patch.object(notifications, "_send_text", lambda *args: calls.append(args)):
            notifications.notify_finished(self.redis, self.job)
            self.assertEqual(calls, [])

            service.set_many({
                "TELEGRAM_ENABLED": True,
                "TELEGRAM_BOT_TOKEN": TOKEN,
                "TELEGRAM_CHAT_ID": "12345",
                "TELEGRAM_NOTIFY_FINISHED": False,
            })
            notifications.notify_finished(self.redis, self.job)
            self.assertEqual(calls, [])

            service.set("TELEGRAM_NOTIFY_FINISHED", True)
            notifications.notify_finished(self.redis, self.job)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "12345")

            notifications.notify_failed(self.redis, self.job, "boom")
            self.assertEqual(len(calls), 2)

    def test_changing_settings_clears_old_error(self):
        client = FakeRedis()
        service = AppSettings(client)
        service.set_many({
            "TELEGRAM_ENABLED": True,
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_CHAT_ID": "12345",
        })
        notifications._record_result(client, "error lama")
        self.assertTrue(notifications.get_public_status(client)["last_error"])
        service.set("TELEGRAM_NOTIFY_FAILED", False)
        self.assertEqual(notifications.get_public_status(client)["last_error"], "")

    def test_error_text_never_contains_token(self):
        url = f"{notifications.TELEGRAM_API}/bot{TOKEN}/sendMessage"
        message = notifications._safe_detail(f"HTTP error from {url}", TOKEN)
        self.assertNotIn(TOKEN, message)
        self.assertIn("***", message)


class WorkerHookTests(unittest.TestCase):
    def test_sends_finished_and_failed_from_worker(self):
        from pathlib import Path

        import gaeclip.worker as worker_mod
        from gaeclip.curation import CurationResult
        from gaeclip.jobs import JobRecord, JobRepository
        from gaeclip.pipeline import GenerationResult
        from test_settings_api import FakeRedis as FullFakeRedis

        class ImmediateThread:
            def __init__(self, target, **kwargs):
                self.target = target

            def start(self):
                self.target()

        client = FullFakeRedis()
        AppSettings(client).set_many({
            "TELEGRAM_ENABLED": True,
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_CHAT_ID": "12345",
        })
        repository = JobRepository(client)
        repository.save(JobRecord("job_ok", "https://youtu.be/abc", "id"))
        repository.save(JobRecord("job_bad", "https://youtu.be/xyz", "id"))
        result = GenerationResult(
            job_id="job_ok",
            source=Path("/tmp"),
            curation=CurationResult(candidates=[], source="fallback", usage=None),
            clips=[],
        )
        calls = []
        with patch.object(worker_mod, "_redis", return_value=client), \
             patch.object(worker_mod, "generate_from_url", return_value=result) as generate, \
             patch.object(notifications.threading, "Thread", ImmediateThread), \
             patch.object(notifications, "_send_text", lambda *args, **kwargs: calls.append(args)):
            worker_mod.process_job("job_ok")
            generate.side_effect = RuntimeError("boom")
            worker_mod.process_job("job_bad")

        self.assertEqual(len(calls), 2)
        self.assertIn("Pemrosesan Selesai", calls[0][2])
        self.assertIn("Pemrosesan Gagal", calls[1][2])
        self.assertEqual(repository.get("job_bad").status, "failed")


if __name__ == "__main__":
    unittest.main()
