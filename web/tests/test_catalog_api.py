"""Per-model line crop in the web pipeline, catalog and recommend endpoints."""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import web.polyscriptor_server as server_mod  # noqa: E402
from web.polyscriptor_server import app  # noqa: E402
from model_catalog import CatalogEntry  # noqa: E402

client = TestClient(app)

CRNN = "CRNN-CTC (PyLaia-inspired)"
UKR = "Ukrainian (4.76% CER)"


# ── resolve_line_crop ────────────────────────────────────────────────────────

def test_resolve_explicit_wins():
    assert server_mod.resolve_line_crop("TrOCR", {"line_crop": "polygon"}) == "polygon"
    assert server_mod.resolve_line_crop(CRNN, {"model_path": UKR, "line_crop": "bbox"}) == "bbox"


def test_resolve_auto_uses_catalog():
    assert server_mod.resolve_line_crop(CRNN, {"model_path": UKR}) == "polygon"
    assert server_mod.resolve_line_crop(CRNN, {"model_path": UKR, "line_crop": "auto"}) == "polygon"


def test_resolve_auto_bbox_model():
    assert server_mod.resolve_line_crop(CRNN, {"model_path": "Church Slavonic (2.89% CER)"}) == "bbox"


def test_resolve_auto_unknown_model_is_bbox():
    assert server_mod.resolve_line_crop(CRNN, {"model_path": "/some/local/model.pt"}) == "bbox"
    assert server_mod.resolve_line_crop("FakeEngine", {}) == "bbox"
    assert server_mod.resolve_line_crop(None, None) == "bbox"


# ── schema field ─────────────────────────────────────────────────────────────

def test_line_crop_field_on_line_engines():
    for name in (CRNN, "TrOCR", "Kraken", "Kraken 7 (PP-OCR)"):
        keys = [f["key"] for f in server_mod.ENGINE_SCHEMAS[name]()["fields"]]
        assert "line_crop" in keys, name
    field = server_mod._line_crop_field()
    assert field["default"] == "auto"
    assert [o["value"] for o in field["options"]] == ["auto", "bbox", "polygon"]


def test_line_crop_not_part_of_pool_key():
    for name, cfg in ((CRNN, {"model_path": UKR}), ("Chandra", {"prompt_mode": "ocr"})):
        a = server_mod._make_pool_key(name, dict(cfg, line_crop="bbox"))
        b = server_mod._make_pool_key(name, dict(cfg, line_crop="polygon"))
        assert a == b == server_mod._make_pool_key(name, cfg)


def test_line_crop_is_a_live_override():
    slot = SimpleNamespace(engine=_RecordingEngine(), config={"model_path": UKR},
                           engine_name=CRNN, pool_key="k")
    session = SimpleNamespace(pool_key="k")
    pool = {"k": slot}
    orig = server_mod.engine_pool
    server_mod.engine_pool = pool
    try:
        _, _, eff_config, _, _ = server_mod._resolve_effective_engine(
            session, {"line_crop": "bbox"})
    finally:
        server_mod.engine_pool = orig
    assert eff_config["line_crop"] == "bbox"
    assert "line_crop" not in slot.config    # shared slot stays untouched


def test_changing_line_crop_does_not_reload(monkeypatch):
    loads = []

    class _Eng(_RecordingEngine):
        def load_model(self, config):
            loads.append(dict(config))
            return True

    fake_reg = SimpleNamespace(get_engine_by_name=lambda name: SimpleNamespace(
        is_available=lambda: True, get_unavailable_reason=lambda: ""))
    monkeypatch.setattr(server_mod, "get_global_registry", lambda: fake_reg)
    monkeypatch.setattr(server_mod, "engine_pool", {})
    monkeypatch.setattr(server_mod, "_create_engine_instance", lambda name: _Eng())
    for name in ("loaded_engine", "loaded_engine_name", "loaded_config"):
        monkeypatch.setattr(server_mod, name, getattr(server_mod, name), raising=False)
    try:
        for crop in ("polygon", "bbox"):
            resp = client.post("/api/engine/load", json={
                "engine_name": "Chandra", "config": {"prompt_mode": "ocr", "line_crop": crop}})
            assert resp.status_code == 200, resp.text
        assert len(loads) == 1
        assert resp.json()["reused"] is True
    finally:
        session = server_mod.sessions.get(client.cookies.get("polyscriptor_session"))
        if session is not None:
            session.pool_key = None


# ── crop actually applied at transcription time ──────────────────────────────

class _RecordingEngine:
    def __init__(self):
        self.seen = []

    def is_model_loaded(self):
        return True

    def requires_line_segmentation(self):
        return True

    def transcribe_line(self, img_array, _config=None):
        self.seen.append(np.asarray(img_array))
        return SimpleNamespace(text="x", confidence=0.9)

    def unload_model(self):
        pass


def _upload_grey():
    buf = io.BytesIO()
    Image.new("RGB", (100, 40), (128, 128, 128)).save(buf, format="PNG")
    resp = client.post("/api/image/upload", files={"file": ("g.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200
    return resp.json()["image_id"]


def _prepare(monkeypatch, engine_name, config):
    image_id = _upload_grey()
    session = server_mod.sessions[client.cookies.get("polyscriptor_session")]
    img_data = session.image_cache[image_id]
    pil = img_data["pil_image"]
    bbox = (10, 10, 90, 30)
    img_data["seg_source"] = "kraken-blla"
    img_data["lines"] = [SimpleNamespace(image=pil.crop(bbox), bbox=bbox,
                                         boundary=[(10, 30), (90, 30), (50, 10)])]
    img_data["line_regions"] = [0]
    eng = _RecordingEngine()
    # The session's own slot (what /api/engine/load leaves behind)
    slot = server_mod.EngineSlot(engine=eng, engine_name=engine_name, config=config,
                                 pool_key="catalog-own-slot", ref_count=1)
    monkeypatch.setattr(server_mod, "engine_pool", {"catalog-own-slot": slot}, raising=False)
    monkeypatch.setattr(session, "pool_key", "catalog-own-slot", raising=False)
    return image_id, eng


def _corner(eng):
    return tuple(int(v) for v in eng.seen[-1][1, 1])


def test_transcribe_uses_polygon_crop_for_polygon_model(monkeypatch):
    image_id, eng = _prepare(monkeypatch, CRNN, {"model_path": UKR})
    resp = client.post("/api/transcribe", json={"image_id": image_id, "seg_method": "kraken-blla",
                                                "use_pagexml": False})
    assert resp.status_code == 200 and "event: complete" in resp.text, resp.text[-500:]
    assert _corner(eng) == (255, 255, 255)


def test_transcribe_keeps_bbox_for_bbox_model_and_honours_override(monkeypatch):
    image_id, eng = _prepare(monkeypatch, CRNN, {"model_path": "Church Slavonic (2.89% CER)"})
    client.post("/api/transcribe", json={"image_id": image_id, "seg_method": "kraken-blla",
                                         "use_pagexml": False})
    assert _corner(eng) == (128, 128, 128)
    client.post("/api/transcribe", json={"image_id": image_id, "seg_method": "kraken-blla",
                                         "use_pagexml": False,
                                         "engine_config_overrides": {"line_crop": "polygon"}})
    assert _corner(eng) == (255, 255, 255)


def test_call_sites_use_cut_line():
    src = Path(server_mod.__file__).read_text(encoding="utf-8")
    assert "pil_image.crop(line.bbox)" not in src and src.count("cut_line(") >= 3


# ── catalog and recommend endpoints ──────────────────────────────────────────

def _fake_catalog(monkeypatch):
    cat = [CatalogEntry.from_dict(d) for d in (
        {"id": "ukr", "engine": CRNN, "config": {"model_path": UKR}, "scripts": ["Cyrillic"],
         "languages": ["Ukrainian"], "kind": "handwritten", "crop": "polygon", "note": "n"},
        {"id": "cyr", "engine": "TrOCR", "config": {"model_path": "x/cyr"}, "scripts": ["Cyrillic"],
         "kind": "handwritten", "crop": "bbox"},
        {"id": "gone", "engine": "NoSuchEngine", "config": {}, "scripts": ["Cyrillic"],
         "kind": "handwritten", "crop": "bbox"},
        {"id": "generic", "engine": "Chandra", "config": {}, "scripts": ["*"],
         "kind": "both", "crop": "bbox"},
    )]
    monkeypatch.setattr(server_mod, "MODEL_CATALOG", cat)
    monkeypatch.setattr(server_mod, "_catalog_entry_loadable",
                        lambda e, _schemas=None: e.engine != "NoSuchEngine")
    return cat


def test_recommend_endpoint_returns_ordered_suggestions(monkeypatch):
    _fake_catalog(monkeypatch)
    resp = client.post("/api/recommend", json={"script": "Cyrillic", "kind": "handwritten",
                                               "language": "Ukrainian"})
    assert resp.status_code == 200
    assert [s["id"] for s in resp.json()["suggestions"]] == ["ukr", "cyr", "generic"]
    assert resp.json()["suggestions"][0]["crop"] == "polygon"


def test_recommend_unknown_script_gives_generic(monkeypatch):
    _fake_catalog(monkeypatch)
    resp = client.post("/api/recommend", json={"script": "unknown", "kind": "handwritten"})
    assert [s["id"] for s in resp.json()["suggestions"]] == ["generic"]


def test_catalog_endpoint_marks_loadable(monkeypatch):
    _fake_catalog(monkeypatch)
    resp = client.get("/api/catalog")
    assert resp.status_code == 200
    models = {m["id"]: m for m in resp.json()["models"]}
    assert models["ukr"]["loadable"] is True and models["gone"]["loadable"] is False


def test_catalog_paths_skip_session_activity():
    assert {"/api/catalog", "/api/recommend"} <= server_mod._SESSION_PASSTHROUGH_PATHS


def test_real_loadability_check_rejects_unknown_option():
    e = CatalogEntry.from_dict({"id": "t", "engine": CRNN, "config": {"model_path": "nope"},
                                "scripts": ["Cyrillic"], "kind": "handwritten", "crop": "bbox"})
    assert server_mod._catalog_entry_loadable(e) is False
    e2 = CatalogEntry.from_dict({"id": "t2", "engine": "NoSuchEngine", "config": {},
                                 "scripts": ["Cyrillic"], "kind": "handwritten", "crop": "bbox"})
    assert server_mod._catalog_entry_loadable(e2) is False


def test_line_crop_set_at_load_is_not_stored_in_shared_slot(monkeypatch):
    fake_reg = SimpleNamespace(get_engine_by_name=lambda name: SimpleNamespace(
        is_available=lambda: True, get_unavailable_reason=lambda: ""))
    monkeypatch.setattr(server_mod, "get_global_registry", lambda: fake_reg)
    monkeypatch.setattr(server_mod, "engine_pool", {})
    monkeypatch.setattr(server_mod, "_create_engine_instance", lambda name: _RecordingEngine())
    monkeypatch.setattr(_RecordingEngine, "load_model", lambda self, c: True, raising=False)
    for name in ("loaded_engine", "loaded_engine_name", "loaded_config"):
        monkeypatch.setattr(server_mod, name, getattr(server_mod, name), raising=False)
    try:
        resp = client.post("/api/engine/load", json={
            "engine_name": "Chandra", "config": {"prompt_mode": "ocr", "line_crop": "polygon"}})
        assert resp.status_code == 200, resp.text
        slot = server_mod.engine_pool[resp.json()["pool_key"]]
        assert "line_crop" not in slot.config
    finally:
        session = server_mod.sessions.get(client.cookies.get("polyscriptor_session"))
        if session is not None:
            session.pool_key = None
