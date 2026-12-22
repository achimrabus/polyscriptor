"""Cut a text line out of a page image, as a rectangle or a white-masked polygon.

Which cut a model needs depends on how its training lines were extracted
(see MODEL_CROP_CONVENTIONS.md): only the mismatch costs accuracy. The
polygon cut matches the training extraction in ``transkribus_parser.py`` and
``prepare_ru_uk_combined.py``: cut the line's rectangle, set everything
outside the polygon to white (255).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from PIL import Image, ImageDraw

CROP_MODES = ("bbox", "polygon")


def line_polygon(line) -> Optional[List[Tuple[int, int]]]:
    """Polygon of a line in page coordinates, or None.

    ``inference_page.LineSegment`` keeps it in ``coords``,
    ``kraken_segmenter.LineSegment`` in ``boundary``.
    """
    for attr in ("coords", "boundary"):
        pts = getattr(line, attr, None)
        if pts:
            return [(int(p[0]), int(p[1])) for p in pts]
    return None


def _bbox_cut(page: Image.Image, line) -> Image.Image:
    img = getattr(line, "image", None)
    if img is not None:
        return img
    return page.crop(tuple(int(v) for v in line.bbox))


def _area(pts) -> float:
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def cut_line(page: Image.Image, line, mode: str) -> Image.Image:
    """Line image for recognition.

    bbox: the segmenter's own crop (``line.image``), else ``page.crop(bbox)``.
    polygon: RGB crop of the bbox, outside the polygon white. Without a usable
    polygon (fewer than 3 points, no area, nothing inside the bbox) this falls
    back to the bbox cut.
    """
    if mode not in CROP_MODES:
        raise ValueError(f"unknown line crop mode {mode!r}, expected one of {CROP_MODES}")
    if mode == "bbox":
        return _bbox_cut(page, line)

    pts = line_polygon(line)
    if not pts or len(pts) < 3 or _area(pts) <= 0:
        return _bbox_cut(page, line)

    x1, y1, x2, y2 = (int(v) for v in line.bbox)
    if x2 <= x1 or y2 <= y1:
        return _bbox_cut(page, line)
    crop = page.crop((x1, y1, x2, y2)).convert("RGB")   # crop first: no full-page copy
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon([(x - x1, y - y1) for x, y in pts], fill=255)
    if mask.getbbox() is None:
        # polygon does not reach into the rectangle at all
        return _bbox_cut(page, line)
    white = Image.new("RGB", crop.size, (255, 255, 255))
    return Image.composite(crop, white, mask)
