import unittest

from gaeclip import job_events
from gaeclip.jobs import JobRecord, JobRepository
from test_app_settings import FakeRedis
from test_settings_api import make_client


class JobEventStoreTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeRedis()

    def test_append_list_and_dedupe(self):
        job_events.append_event(self.client, "job_1", "accepted", "accepted", "Job dibuat")
        job_events.append_event(self.client, "job_1", "accepted", "accepted", "Job dibuat")
        job_events.append_event(self.client, "job_1", "curating", "AI ditolak", "gemini_invalid_response")
        events = job_events.list_events(self.client, "job_1")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["status"], "accepted")
        self.assertEqual(events[1]["status"], "AI ditolak")
        self.assertIn("created_at", events[0])

    def test_cap_and_clear(self):
        for i in range(250):
            job_events.append_event(self.client, "job_2", "rendering", "running", f"clip {i}")
        events = job_events.list_events(self.client, "job_2")
        self.assertEqual(len(events), job_events.MAX_EVENTS)
        self.assertEqual(events[-1]["detail"], "clip 249")
        job_events.clear_events(self.client, "job_2")
        self.assertEqual(job_events.list_events(self.client, "job_2"), [])

    def test_corrupt_payload_is_ignored(self):
        self.client.hset(job_events.EVENTS_HASH, "job_3", "not-json")
        self.assertEqual(job_events.list_events(self.client, "job_3"), [])


class JobEventsApiTests(unittest.TestCase):
    def test_detail_includes_events_and_delete_clears(self):
        client, fake = make_client()
        repository = JobRepository(fake)
        record = JobRecord("job_events_api", "https://youtu.be/x", "id")
        repository.create(record, None, "fingerprint")
        repository.transition("job_events_api", "completed", "completed", 100)

        res = client.get("/api/v1/jobs/job_events_api")
        self.assertEqual(res.status_code, 200)
        events = res.json().get("events") or []
        self.assertTrue(events)
        self.assertEqual(events[-1]["status"], "completed")

        res = client.delete("/api/v1/jobs/job_events_api")
        self.assertEqual(res.status_code, 204)
        self.assertEqual(job_events.list_events(fake, "job_events_api"), [])

    def test_cancel_appends_event(self):
        client, fake = make_client()
        repository = JobRepository(fake)
        repository.save(JobRecord("job_cancel_events", "https://youtu.be/x", "id"))
        res = client.post("/api/v1/jobs/job_cancel_events/cancel")
        self.assertEqual(res.status_code, 200)
        events = job_events.list_events(fake, "job_cancel_events")
        self.assertTrue(any(e["detail"] == "Dibatalkan pengguna" for e in events))


if __name__ == "__main__":
    unittest.main()
