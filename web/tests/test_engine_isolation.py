"""
A session only ever runs on its own engine slot or on the slot the server loaded
at startup (server_config.yaml) -- never on whatever another session loaded last.
Batch jobs hold the slot they were submitted with.

Run with:
    source htr_gui/bin/activate
    POLYSCRIPTOR_API_KEYS_FILE=/nonexistent/keys.yaml pytest web/tests/test_engine_isolation.py -v
"""

import asyncio
import io
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import web.polyscriptor_server as server_mod
from web.polyscriptor_server import app


class _FakeEngine:
    """Page-level engine that records every call."""

    def __init__(self, text):
        self.text = text
        self.calls = 0
        self.unloaded = False

    def is_model_loaded(self):
        return not self.unloaded

    def requires_line_segmentation(self):
        return False

    def transcribe_line(self, _img, _config=None):
        self.calls += 1
        return SimpleNamespace(text=self.text, confidence=0.9)

    def unload_model(self):
        self.unloaded = True


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (120, 40), "white").save(buf, format="PNG")
    return buf.getvalue()


def _new_client():
    return TestClient(app)


def _session_of(client):
    client.get("/api/session")
    return server_mod.sessions[client.cookies.get("polyscriptor_session")]


def _upload(client):
    resp = client.post("/api/image/upload",
                       files={"file": ("t.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    return resp.json()["image_id"]


@pytest.fixture
def pool(monkeypatch):
    """Empty engine pool and compat shims, restored after the test."""
    monkeypatch.setattr(server_mod, "engine_pool", {}, raising=False)
    monkeypatch.setattr(server_mod, "default_pool_key", None, raising=False)
    monkeypatch.setattr(server_mod, "loaded_engine", None, raising=False)
    monkeypatch.setattr(server_mod, "loaded_engine_name", "", raising=False)
    monkeypatch.setattr(server_mod, "loaded_config", {}, raising=False)
    return server_mod.engine_pool


def _add_slot(pool, key, engine, name="Fake", config=None, ref_count=1):
    slot = server_mod.EngineSlot(engine=engine, engine_name=name,
                                 config=config or {}, pool_key=key,
                                 ref_count=ref_count)
    pool[key] = slot
    return slot


def _load_as(monkeypatch, client, pool, key, engine, name="Fake", config=None):
    """What /api/engine/load leaves behind: the session's slot plus the
    module-wide compat shims pointing at it."""
    slot = _add_slot(pool, key, engine, name, config)
    _session_of(client).pool_key = key
    monkeypatch.setattr(server_mod, "loaded_engine", engine, raising=False)
    monkeypatch.setattr(server_mod, "loaded_engine_name", name, raising=False)
    monkeypatch.setattr(server_mod, "loaded_config", slot.config, raising=False)
    return slot


# -- Interactive use ---------------------------------------------------------

def test_fresh_session_does_not_run_on_another_sessions_engine(monkeypatch, pool):
    alice, bob = _new_client(), _new_client()
    alice_engine = _FakeEngine("alice")
    _load_as(monkeypatch, alice, pool, "alice-slot", alice_engine)

    image_id = _upload(bob)
    resp = bob.post("/api/transcribe", json={"image_id": image_id})

    assert resp.status_code == 400
    assert "no engine loaded" in resp.json()["detail"].lower()
    assert alice_engine.calls == 0


def test_engine_status_does_not_show_another_sessions_config(monkeypatch, pool):
    alice, bob = _new_client(), _new_client()
    _load_as(monkeypatch, alice, pool, "alice-slot", _FakeEngine("alice"),
             name="Commercial APIs",
             config={"provider": "Gemini", "api_key": "alice-secret-key"})

    resp = bob.get("/api/engine/status")

    assert resp.status_code == 200
    assert resp.json()["loaded"] is False
    assert "alice-secret-key" not in resp.text
    assert "Commercial APIs" not in resp.text


def test_engine_status_never_returns_an_api_key(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "alice-slot", _FakeEngine("alice"),
             name="Commercial APIs",
             config={"provider": "Gemini", "api_key": "alice-secret-key"})

    resp = alice.get("/api/engine/status")

    assert resp.json()["loaded"] is True
    assert resp.json()["config"]["provider"] == "Gemini"
    assert "alice-secret-key" not in resp.text


def test_startup_default_slot_serves_a_fresh_session(pool):
    default_engine = _FakeEngine("default")
    _add_slot(pool, "default-slot", default_engine, name="Default", ref_count=0)
    server_mod.default_pool_key = "default-slot"
    bob = _new_client()

    status = bob.get("/api/engine/status").json()
    slot, engine, _cfg, name, _key = server_mod._resolve_effective_engine(_session_of(bob))

    assert status["loaded"] is True and status["engine_name"] == "Default"
    assert engine is default_engine and name == "Default"


def test_own_slot_wins_over_the_startup_default(monkeypatch, pool):
    _add_slot(pool, "default-slot", _FakeEngine("default"), name="Default", ref_count=0)
    server_mod.default_pool_key = "default-slot"
    alice = _new_client()
    own = _FakeEngine("own")
    _load_as(monkeypatch, alice, pool, "alice-slot", own, name="Own")

    _slot, engine, _cfg, name, _key = server_mod._resolve_effective_engine(_session_of(alice))

    assert engine is own and name == "Own"


# -- Batch jobs ---------------------------------------------------------------

def test_job_submit_without_own_engine_is_refused(monkeypatch, pool):
    alice, bob = _new_client(), _new_client()
    _load_as(monkeypatch, alice, pool, "alice-slot", _FakeEngine("alice"))
    image_id = _upload(bob)

    resp = bob.post("/api/v1/jobs", json={"image_id": image_id})

    assert resp.status_code == 400
    assert "no engine loaded" in resp.json()["detail"].lower()


def test_job_submit_does_not_fall_back_to_the_startup_default(pool):
    _add_slot(pool, "default-slot", _FakeEngine("default"), ref_count=0)
    server_mod.default_pool_key = "default-slot"
    bob = _new_client()
    image_id = _upload(bob)

    resp = bob.post("/api/v1/jobs", json={"image_id": image_id})

    assert resp.status_code == 400


def _submit(client, image_id):
    resp = client.post("/api/v1/jobs", json={"image_id": image_id})
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    return server_mod.jobs[job_id]


def _run(job):
    asyncio.run(server_mod._run_job(job))


def test_job_runs_on_the_slot_it_was_submitted_with(monkeypatch, pool):
    alice = _new_client()
    first, second = _FakeEngine("first"), _FakeEngine("second")
    _load_as(monkeypatch, alice, pool, "first-slot", first, name="First")
    job = _submit(alice, _upload(alice))
    # The session switches models while the job waits in the queue
    _load_as(monkeypatch, alice, pool, "second-slot", second, name="Second")

    _run(job)

    assert job.status == "done", job.error
    assert job.results[0]["text"] == "first"
    assert job.engine_name == "First"
    assert second.calls == 0


def test_job_holds_its_slot_until_it_finishes(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))
    assert slot.ref_count == 2

    _run(job)

    assert slot.ref_count == 1
    assert "a-slot" in pool


def test_cancelled_queued_job_releases_its_slot(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))
    alice.delete(f"/api/v1/jobs/{job.job_id}")

    _run(job)  # the worker still dequeues it

    assert job.status == "cancelled"
    assert slot.ref_count == 1


def test_job_fails_clearly_when_its_slot_was_evicted(monkeypatch, pool):
    alice, bob = _new_client(), _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))
    pool.pop("a-slot")  # idle eviction or admin evict-all
    other = _FakeEngine("someone else")
    _load_as(monkeypatch, bob, pool, "b-slot", other)

    _run(job)

    assert job.status == "error"
    assert "no longer loaded" in job.error.lower()
    assert other.calls == 0


def test_finished_job_does_not_release_a_reloaded_slot_with_the_same_key(monkeypatch, pool):
    alice, bob = _new_client(), _new_client()
    _load_as(monkeypatch, alice, pool, "same-key", _FakeEngine("old"))
    job = _submit(alice, _upload(alice))
    pool.pop("same-key")
    newer_engine = _FakeEngine("new")
    newer = _load_as(monkeypatch, bob, pool, "same-key", newer_engine)

    _run(job)

    assert job.status == "error"
    assert newer.ref_count == 1
    assert not newer_engine.unloaded
    assert newer_engine.calls == 0
