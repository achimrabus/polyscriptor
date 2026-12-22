"""Curated model catalog: which model to suggest for which material.

The catalog is a plain, ordered list. ``model_catalog.yaml`` ships with the
code; ``model_catalog.private.yaml`` (optional, not published) replaces
entries by ``id`` or adds new ones. The order of entries is the priority:
the first entry that fits the material is the suggestion, the next ones are
alternatives. There is no scoring beyond that order.

Entry fields:
    id, engine (exact registry name), config (values the engine schema
    understands), label, scripts (list, ``"*"`` = any script), languages
    (empty = any language of that script), kind (handwritten | printed |
    both), crop (bbox | polygon), note (free text).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import yaml

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
PUBLIC_PATH = _HERE / "model_catalog.yaml"
PRIVATE_PATH = _HERE / "model_catalog.private.yaml"

KINDS = ("handwritten", "printed", "both")
CROPS = ("bbox", "polygon")
ANY_SCRIPT = "*"
UNKNOWN_SCRIPT = "unknown"


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    engine: str
    config: dict = field(hash=False, compare=True)
    label: str = ""
    scripts: tuple = ()
    languages: tuple = ()
    kind: str = "handwritten"
    crop: str = "bbox"
    note: str = ""

    @property
    def is_generic(self) -> bool:
        return ANY_SCRIPT in self.scripts

    @classmethod
    def from_dict(cls, d: dict) -> "CatalogEntry":
        if not isinstance(d, dict):
            raise ValueError(f"catalog entry is not a mapping: {d!r}")
        eid = str(d.get("id") or "").strip()
        if not eid:
            raise ValueError(f"catalog entry without id: {d!r}")
        engine = str(d.get("engine") or "").strip()
        if not engine:
            raise ValueError(f"catalog entry {eid}: missing engine")
        config = d.get("config") or {}
        if not isinstance(config, dict):
            raise ValueError(f"catalog entry {eid}: config must be a mapping")
        scripts = tuple(str(s) for s in (d.get("scripts") or ()))
        if not scripts:
            raise ValueError(f"catalog entry {eid}: scripts must not be empty")
        languages = tuple(str(s) for s in (d.get("languages") or ()))
        kind = str(d.get("kind") or "")
        if kind not in KINDS:
            raise ValueError(f"catalog entry {eid}: kind {kind!r} not in {KINDS}")
        crop = str(d.get("crop") or "")
        if crop not in CROPS:
            raise ValueError(f"catalog entry {eid}: crop {crop!r} not in {CROPS}")
        return cls(id=eid, engine=engine, config=dict(config),
                   label=str(d.get("label") or eid), scripts=scripts,
                   languages=languages, kind=kind, crop=crop,
                   note=str(d.get("note") or ""))

    def to_dict(self) -> dict:
        return {
            "id": self.id, "engine": self.engine, "config": dict(self.config),
            "label": self.label, "scripts": list(self.scripts),
            "languages": list(self.languages), "kind": self.kind,
            "crop": self.crop, "note": self.note,
        }


def _read_entries(path: Path) -> List[CatalogEntry]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping with 'models'")
    raw = data.get("models") or []
    if not isinstance(raw, list):
        raise ValueError(f"{path}: 'models' must be a list")
    entries = [CatalogEntry.from_dict(d) for d in raw]
    seen = set()
    for e in entries:
        if e.id in seen:
            raise ValueError(f"{path}: duplicate id {e.id}")
        seen.add(e.id)
    return entries


def load_catalog(public: Path = PUBLIC_PATH,
                 private: Optional[Path] = PRIVATE_PATH) -> List[CatalogEntry]:
    """Load the public catalog and merge the optional private overlay.

    A broken public catalog raises (it ships with the code and is tested).
    A broken private catalog only logs a warning.
    """
    entries = _read_entries(Path(public))
    if private is None or not Path(private).exists():
        return entries
    try:
        extra = _read_entries(Path(private))
    except Exception as exc:  # noqa: BLE001 - any problem: ignore the overlay
        log.warning("model catalog: ignoring private catalog %s: %s", private, exc)
        return entries

    index = {e.id: i for i, e in enumerate(entries)}
    new: List[CatalogEntry] = []
    for e in extra:
        if e.id in index:
            entries[index[e.id]] = e
        else:
            new.append(e)
    if new:
        pos = next((i for i, e in enumerate(entries) if e.is_generic), len(entries))
        entries[pos:pos] = new
    return entries


def _matches(e: CatalogEntry, script: str, kind: str, language: Optional[str]) -> bool:
    if script == UNKNOWN_SCRIPT or not script:
        if not e.is_generic:
            return False
    elif not (script in e.scripts or e.is_generic):
        return False
    if not (kind == e.kind or e.kind == "both" or kind == "both"):
        return False
    if language and e.languages and language not in e.languages:
        return False
    return True


def recommend(entries: Iterable[CatalogEntry], script: str, kind: str,
              language: Optional[str] = None,
              is_loadable: Callable[[CatalogEntry], bool] = lambda e: True,
              limit: int = 3) -> List[CatalogEntry]:
    """Entries that fit the material, in catalog order, at most ``limit``."""
    out: List[CatalogEntry] = []
    for e in entries:
        if _matches(e, script, kind, language) and is_loadable(e):
            out.append(e)
            if len(out) >= limit:
                break
    return out


def find_entry(entries: Iterable[CatalogEntry], engine: str,
               config: dict) -> Optional[CatalogEntry]:
    """First entry of this engine whose config is a subset of ``config``."""
    config = config or {}
    for e in entries:
        if e.engine != engine:
            continue
        if all(k in config and config[k] == v for k, v in e.config.items()):
            return e
    return None
