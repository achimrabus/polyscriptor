"""
A job record says which model read which image (GitHub issue #19, part 2):
opaque slot id, engine, config without secrets or local paths, the SHA-256 of
the uploaded bytes, the server revision, and a per-line error flag.

Run with:
    source htr_gui/bin/activate
    POLYSCRIPTOR_API_KEYS_FILE=/nonexistent/keys.yaml pytest web/tests/test_job_provenance.py -v
"""

import hashlib
import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import fitz  # PyMuPDF
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import web.polyscriptor_server as server_mod
from web.tests.test_engine_isolation import (  # noqa: F401  (pool is a fixture)
    _FakeEngine, _load_as, _new_client, _png_bytes, _run, _submit, _upload, pool,
)

REPO = Path(__file__).resolve().parents[2]


def _get_job(client, job):
    resp = client.get(f"/api/v1/jobs/{job.job_id}")
    assert resp.status_code == 200
    return resp.json()


# -- Which model ---------------------------------------------------------------

def test_every_slot_gets_its_own_opaque_id():
    a = server_mod.EngineSlot(engine=None, engine_name="E", config={}, pool_key="CRNN|/models/x")
    b = server_mod.EngineSlot(engine=None, engine_name="E", config={}, pool_key="CRNN|/models/x")
    assert a.slot_id and b.slot_id and a.slot_id != b.slot_id
    assert "/" not in a.slot_id and "models" not in a.slot_id


def test_submit_response_names_the_slot(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"), name="First")

    resp = alice.post("/api/v1/jobs", json={"image_id": _upload(alice)})

    assert resp.status_code == 202
    assert resp.json()["slot_id"] == slot.slot_id
    assert resp.json()["engine"] == "First"


def test_engine_status_names_the_slot(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))

    assert alice.get("/api/engine/status").json()["slot_id"] == slot.slot_id


def test_job_record_names_slot_engine_and_cleaned_config(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"), name="First",
                    config={"model_path": "/srv/private/models/ru_v3/best_model.pt",
                            "api_key": "sk-secret", "num_beams": 4})
    job = _submit(alice, _upload(alice))

    _run(job)
    model = _get_job(alice, job)["model"]

    assert model["slot_id"] == slot.slot_id
    assert model["engine"] == "First"
    assert model["config"]["num_beams"] == 4
    assert model["config"]["model_path"] == "ru_v3/best_model.pt"
    assert "api_key" not in model["config"]
    assert "/srv/private" not in str(model)
    assert model["loaded_at"] == slot.loaded_at


def test_job_record_keeps_the_model_after_the_slot_is_gone(monkeypatch, pool):
    alice = _new_client()
    slot = _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))
    _run(job)
    pool.clear()

    assert _get_job(alice, job)["model"]["slot_id"] == slot.slot_id


# -- Which image ---------------------------------------------------------------

def test_upload_returns_sha256_of_the_uploaded_bytes():
    data = _png_bytes()
    resp = _new_client().post("/api/image/upload",
                              files={"file": ("p.png", data, "image/png")})
    assert resp.json()["image_sha256"] == hashlib.sha256(data).hexdigest()


def test_pdf_pages_carry_the_sha256_of_the_pdf_and_their_page():
    doc = fitz.open()
    doc.new_page()
    doc.new_page()
    data = doc.tobytes()
    resp = _new_client().post("/api/image/upload",
                              files={"file": ("d.pdf", data, "application/pdf")})
    pages = resp.json()["pages"]
    assert [p["source_sha256"] for p in pages] == [hashlib.sha256(data).hexdigest()] * 2
    assert [p["page"] for p in pages] == [1, 2]


def test_job_record_names_the_image(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    data = _png_bytes()
    up = alice.post("/api/image/upload", files={"file": ("scan-07.png", data, "image/png")}).json()
    job = _submit(alice, up["image_id"])

    _run(job)
    image = _get_job(alice, job)["image"]

    assert image == {"image_id": up["image_id"], "filename": "scan-07.png",
                     "sha256": hashlib.sha256(data).hexdigest(), "page": None,
                     "width": up["width"], "height": up["height"]}


# -- Which server ---------------------------------------------------------------

def test_version_reports_the_git_revision():
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    body = _new_client().get("/api/version").json()
    assert head.startswith(body["git_revision"]) and len(body["git_revision"]) >= 7
    assert isinstance(body["git_dirty"], bool)


def test_job_record_names_the_server_revision(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    job = _submit(alice, _upload(alice))
    _run(job)
    assert _get_job(alice, job)["server"] == alice.get("/api/version").json()


# -- Failed lines ----------------------------------------------------------------

class _FailingEngine(_FakeEngine):
    def transcribe_line(self, _img, _config=None):
        self.calls += 1
        return SimpleNamespace(text="", confidence=0.0, metadata={"error": "CUDA out of memory"})


def test_a_failed_line_is_flagged(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FailingEngine("x"))
    job = _submit(alice, _upload(alice))
    _run(job)
    line = _get_job(alice, job)["lines"][0]
    assert line["error"] == "CUDA out of memory"


def test_a_good_line_has_no_error(monkeypatch, pool):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("ok"))
    job = _submit(alice, _upload(alice))
    _run(job)
    assert _get_job(alice, job)["lines"][0]["error"] is None


# -- PyLaia reports its failures instead of an empty line -------------------------

def _bare_pylaia(preprocess):
    from inference_pylaia_native import PyLaiaInference
    inf = object.__new__(PyLaiaInference)
    inf.preprocess_image = preprocess
    inf.device = "cpu"
    return inf


def test_pylaia_inference_records_its_last_error():
    def boom(_img):
        raise ValueError("bad image")
    inf = _bare_pylaia(boom)

    assert inf.transcribe(Image.new("L", (10, 10))) == ("", 0.0)
    assert "bad image" in inf.last_error


def test_pylaia_engine_flags_a_failed_line():
    from engines.pylaia_engine import PyLaiaEngine

    class _Model:
        last_error = None

        def transcribe(self, _img):
            self.last_error = "bad image"
            return "", 0.0

    eng = object.__new__(PyLaiaEngine)
    eng.model, eng.model_lm = _Model(), None
    result = eng.transcribe_line(Image.new("RGB", (10, 10)))

    assert result.text == ""
    assert result.metadata["error"] == "bad image"


def test_pylaia_engine_flags_an_exception():
    from engines.pylaia_engine import PyLaiaEngine

    class _Model:
        def transcribe(self, _img):
            raise RuntimeError("weights gone")

    eng = object.__new__(PyLaiaEngine)
    eng.model, eng.model_lm = _Model(), None
    result = eng.transcribe_line(Image.new("RGB", (10, 10)))

    assert "weights gone" in result.metadata["error"]
