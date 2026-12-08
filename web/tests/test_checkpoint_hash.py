"""
A job can be tied to the files a model was loaded from (GitHub issue #19,
parts 2 and 3): at load the server hashes the files the engine says it read
(checkpoint_sha256), reports them in engine/status and in every job record,
and a client can require a slot or a checkpoint hash when it submits a job.

Run with:
    source htr_gui/bin/activate
    POLYSCRIPTOR_API_KEYS_FILE=/nonexistent/keys.yaml pytest web/tests/test_checkpoint_hash.py -v
"""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import web.polyscriptor_server as server_mod
from web.tests.test_engine_isolation import (  # noqa: F401  (pool is a fixture)
    _FakeEngine, _load_as, _new_client, _run, _submit, _upload, pool,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _combined(*file_hashes: str) -> str:
    """The documented rule: SHA-256 over the sorted per-file hex digests,
    joined by newlines."""
    return _sha("\n".join(sorted(file_hashes)).encode())


@pytest.fixture
def model_files(tmp_path):
    d = tmp_path / "models" / "ru_v3"
    d.mkdir(parents=True)
    ckpt, syms = d / "best_model.pt", d / "symbols.txt"
    ckpt.write_bytes(b"weights-v3")
    syms.write_bytes(b"a\nb\n")
    return ckpt, syms


class _FileEngine(_FakeEngine):
    """Fake engine that reports the files it was loaded from."""

    def __init__(self, text, files):
        super().__init__(text)
        self.files = files

    def load_model(self, _config):
        return True

    def get_model_files(self):
        return [str(f) for f in self.files]


# -- Hashing --------------------------------------------------------------------

def test_record_hashes_each_file_and_combines_them(model_files):
    ckpt, syms = model_files
    combined, files = server_mod._checkpoint_record(_FileEngine("x", [ckpt, syms]))

    assert combined == _combined(_sha(b"weights-v3"), _sha(b"a\nb\n"))
    assert files == [
        {"file": "ru_v3/best_model.pt", "sha256": _sha(b"weights-v3")},
        {"file": "ru_v3/symbols.txt", "sha256": _sha(b"a\nb\n")},
    ]


def test_record_does_not_depend_on_file_order(model_files):
    ckpt, syms = model_files
    a, _ = server_mod._checkpoint_record(_FileEngine("x", [ckpt, syms]))
    b, _ = server_mod._checkpoint_record(_FileEngine("x", [syms, ckpt]))
    assert a == b


def test_record_changes_when_a_file_changes(model_files):
    ckpt, syms = model_files
    before, _ = server_mod._checkpoint_record(_FileEngine("x", [ckpt, syms]))
    syms.write_bytes(b"a\nc\n")
    after, _ = server_mod._checkpoint_record(_FileEngine("x", [ckpt, syms]))
    assert before != after


def test_record_follows_symlinks_but_names_the_link(tmp_path, model_files):
    ckpt, _ = model_files
    snap = tmp_path / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    link = snap / "model.safetensors"
    link.symlink_to(ckpt)

    combined, files = server_mod._checkpoint_record(_FileEngine("x", [link]))

    assert files == [{"file": "abc123/model.safetensors", "sha256": _sha(b"weights-v3")}]
    assert combined == _combined(_sha(b"weights-v3"))


def test_engine_without_file_report_gives_none():
    assert server_mod._checkpoint_record(_FakeEngine("x")) == (None, None)


def test_missing_file_gives_none(tmp_path):
    engine = _FileEngine("x", [tmp_path / "gone.pt"])
    assert server_mod._checkpoint_record(engine) == (None, None)


def test_failing_engine_report_gives_none():
    engine = _FakeEngine("x")
    engine.get_model_files = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    assert server_mod._checkpoint_record(engine) == (None, None)


# -- At load, in status and job record -------------------------------------------

@pytest.fixture
def loadable(monkeypatch, pool, model_files):
    """/api/engine/load for a fake engine named 'Fake' that reads model_files."""
    engine = _FileEngine("ok", list(model_files))
    reg = SimpleNamespace(get_engine_by_name=lambda name: SimpleNamespace(
        is_available=lambda: True, get_unavailable_reason=lambda: ""))
    monkeypatch.setattr(server_mod, "get_global_registry", lambda: reg)
    monkeypatch.setattr(server_mod, "_create_engine_instance", lambda name: engine)

    async def _no_evict(_name):
        return None
    monkeypatch.setattr(server_mod, "_maybe_evict", _no_evict)
    return engine


def test_load_stores_checkpoint_hash_on_the_slot(loadable, model_files):
    alice = _new_client()
    resp = alice.post("/api/engine/load", json={"engine_name": "Fake", "config": {}})
    assert resp.status_code == 200, resp.text

    slot = server_mod.engine_pool[resp.json()["pool_key"]]
    expected = _combined(*(_sha(f.read_bytes()) for f in model_files))
    assert slot.checkpoint_sha256 == expected
    assert resp.json()["checkpoint_sha256"] == expected


def test_engine_status_reports_checkpoint_hash(loadable, model_files):
    alice = _new_client()
    alice.post("/api/engine/load", json={"engine_name": "Fake", "config": {}})

    status = alice.get("/api/engine/status").json()

    assert status["checkpoint_sha256"] == _combined(*(_sha(f.read_bytes()) for f in model_files))
    assert [f["file"] for f in status["checkpoint_files"]] == [
        "ru_v3/best_model.pt", "ru_v3/symbols.txt"]


def test_job_record_carries_checkpoint_hash(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    slot.checkpoint_sha256 = "f" * 64
    slot.checkpoint_files = [{"file": "x/y.pt", "sha256": "f" * 64}]
    job = _submit(alice, _upload(alice))

    _run(job)
    model = alice.get(f"/api/v1/jobs/{job.job_id}").json()["model"]

    assert model["checkpoint_sha256"] == "f" * 64
    assert model["checkpoint_files"] == [{"file": "x/y.pt", "sha256": "f" * 64}]


def test_job_record_without_hash_says_null(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))

    _run(job)
    model = alice.get(f"/api/v1/jobs/{job.job_id}").json()["model"]

    assert model["checkpoint_sha256"] is None
    assert model["checkpoint_files"] is None


# -- Requiring a model at submit --------------------------------------------------

def _post_job(client, image_id, **extra):
    return client.post("/api/v1/jobs", json={"image_id": image_id, **extra})


def test_submit_with_matching_expectations_is_accepted(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    slot.checkpoint_sha256 = "a" * 64

    resp = _post_job(alice, _upload(alice), expected_slot=slot.slot_id,
                     expected_checkpoint_sha256="A" * 64)  # case does not matter

    assert resp.status_code == 202, resp.text


def test_submit_with_other_slot_is_refused(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))

    image_id = _upload(alice)
    n_jobs = len(server_mod.jobs)

    resp = _post_job(alice, image_id, expected_slot="0123456789abcdef")

    assert resp.status_code == 409
    assert slot.slot_id in resp.json()["detail"]
    assert slot.ref_count == 1  # the refused job holds no reference
    assert len(server_mod.jobs) == n_jobs


def test_submit_with_other_checkpoint_is_refused(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    slot.checkpoint_sha256 = "a" * 64

    resp = _post_job(alice, _upload(alice), expected_checkpoint_sha256="b" * 64)

    assert resp.status_code == 409
    assert "a" * 64 in resp.json()["detail"]
    assert slot.ref_count == 1


def test_expected_checkpoint_needs_a_hash_on_the_slot(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    assert slot.checkpoint_sha256 is None

    resp = _post_job(alice, _upload(alice), expected_checkpoint_sha256="a" * 64)

    assert resp.status_code == 409
    assert "no checkpoint hash" in resp.json()["detail"].lower()

