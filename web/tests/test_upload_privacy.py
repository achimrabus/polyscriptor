"""
Uploaded pages stay private and short-lived (GitHub issue #19, part 6):
upload files and the upload directory are readable by the server's own user
only, and deleting a finished job removes the page it read.

Run with:
    source htr_gui/bin/activate
    POLYSCRIPTOR_API_KEYS_FILE=/nonexistent/keys.yaml pytest web/tests/test_upload_privacy.py -v
"""

import io
import stat
import sys
from pathlib import Path

import fitz  # PyMuPDF
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import web.polyscriptor_server as server_mod
from web.tests.test_engine_isolation import (  # noqa: F401  (pool is a fixture)
    _FakeEngine, _load_as, _new_client, _session_of, _submit, _upload, _run, pool,
)


@pytest.fixture
def upload_dir(monkeypatch, tmp_path):
    d = tmp_path / "uploads"
    server_mod._ensure_private_dir(d)
    monkeypatch.setattr(server_mod, "UPLOAD_DIR", d)
    return d


def _mode(path):
    return stat.S_IMODE(Path(path).stat().st_mode)


def _pdf_bytes(pages=2):
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page(width=200, height=100)
    data = doc.tobytes()
    doc.close()
    return data


# -- Owner-only files ------------------------------------------------------------

def test_upload_dir_is_owner_only(tmp_path):
    d = tmp_path / "uploads"
    d.mkdir(mode=0o775)
    d.chmod(0o775)

    server_mod._ensure_private_dir(d)

    assert _mode(d) == 0o700


def test_uploaded_image_is_owner_only(upload_dir):
    alice = _new_client()
    image_id = _upload(alice)

    path = _session_of(alice).image_cache[image_id]["path"]
    assert _mode(path) == 0o600


def test_resized_upload_stays_owner_only(upload_dir):
    alice = _new_client()
    resp = alice.post("/api/image/upload?max_dim=100",
                      files={"file": ("t.png", _png_bytes_large(), "image/png")})
    assert resp.status_code == 200

    path = _session_of(alice).image_cache[resp.json()["image_id"]]["path"]
    assert _mode(path) == 0o600


def _png_bytes_large():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (400, 200), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_pages_are_owner_only(upload_dir):
    alice = _new_client()
    resp = alice.post("/api/image/upload",
                      files={"file": ("p.pdf", _pdf_bytes(), "application/pdf")})
    assert resp.status_code == 200

    cache = _session_of(alice).image_cache
    for page in resp.json()["pages"]:
        assert _mode(cache[page["image_id"]]["path"]) == 0o600


def test_page_xml_is_owner_only(upload_dir):
    alice = _new_client()
    image_id = _upload(alice)
    resp = alice.post(f"/api/image/{image_id}/xml",
                      files={"file": ("p.xml", b"<PcGts/>", "application/xml")})
    assert resp.status_code == 200

    assert _mode(_session_of(alice).image_cache[image_id]["xml_path"]) == 0o600


# -- Delete a finished job, delete its page -------------------------------------

def _finished_job(monkeypatch, pool, client):
    _load_as(monkeypatch, client, pool, "a-slot", _FakeEngine("a"))
    job = _submit(client, _upload(client))
    _run(job)
    assert job.status == "done", job.error
    return job


def test_delete_finished_job_removes_page_and_record(monkeypatch, pool, upload_dir):
    alice = _new_client()
    job = _finished_job(monkeypatch, pool, alice)
    image_id = job.image["image_id"]
    path = _session_of(alice).image_cache[image_id]["path"]

    resp = alice.delete(f"/api/v1/jobs/{job.job_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] is True
    assert body["image_removed"] is True
    assert not Path(path).exists()
    assert image_id not in _session_of(alice).image_cache
    assert alice.get(f"/api/v1/jobs/{job.job_id}").status_code == 404


def test_delete_finished_job_also_removes_page_xml(monkeypatch, pool, upload_dir):
    alice = _new_client()
    job = _finished_job(monkeypatch, pool, alice)
    image_id = job.image["image_id"]
    alice.post(f"/api/image/{image_id}/xml",
               files={"file": ("p.xml", b"<PcGts/>", "application/xml")})
    xml_path = _session_of(alice).image_cache[image_id]["xml_path"]

    alice.delete(f"/api/v1/jobs/{job.job_id}")

    assert not Path(xml_path).exists()


def test_delete_keeps_page_another_active_job_still_needs(monkeypatch, pool, upload_dir):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    image_id = _upload(alice)
    first = _submit(alice, image_id)
    _run(first)
    second = _submit(alice, image_id)  # still queued
    path = _session_of(alice).image_cache[image_id]["path"]

    resp = alice.delete(f"/api/v1/jobs/{first.job_id}")

    assert resp.json()["deleted"] is True
    assert resp.json()["image_removed"] is False
    assert Path(path).exists()
    assert image_id in _session_of(alice).image_cache
    assert second.status == "queued"


def test_delete_running_or_queued_job_only_cancels(monkeypatch, pool, upload_dir):
    alice = _new_client()
    _load_as(monkeypatch, alice, pool, "a-slot", _FakeEngine("a"))
    image_id = _upload(alice)
    job = _submit(alice, image_id)
    path = _session_of(alice).image_cache[image_id]["path"]

    resp = alice.delete(f"/api/v1/jobs/{job.job_id}")

    assert resp.json()["status"] == "cancelled"
    assert Path(path).exists()
    # A second DELETE, now that it has ended, removes record and page
    resp = alice.delete(f"/api/v1/jobs/{job.job_id}")
    assert resp.json()["deleted"] is True
    assert not Path(path).exists()


def test_cannot_delete_someone_elses_job(monkeypatch, pool, upload_dir):
    alice, mallory = _new_client(), _new_client()
    job = _finished_job(monkeypatch, pool, alice)
    path = _session_of(alice).image_cache[job.image["image_id"]]["path"]

    resp = mallory.delete(f"/api/v1/jobs/{job.job_id}")

    assert resp.status_code == 403
    assert Path(path).exists()
    assert job.job_id in server_mod.jobs
