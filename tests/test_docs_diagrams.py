"""The docs /architecture/ diagrams: editable Excalidraw sources, rendered PNGs and their links."""
from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "docs" / "public" / "architecture"
PAGES = {
    "overview": ROOT / "docs" / "src" / "content" / "docs" / "diagrams" / "overview.mdx",
    "technical": ROOT / "docs" / "src" / "content" / "docs" / "diagrams" / "technical.mdx",
}
ARCH_PAGE = ROOT / "docs" / "src" / "content" / "docs" / "architecture.mdx"


def _scene(name: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads((ARCH / f"architecture-{name}.excalidraw").read_text(encoding="utf-8"))
    assert data["type"] == "excalidraw" and data["version"] == 2
    assert isinstance(data["elements"], list) and data["elements"]
    els = data["elements"]
    ids = [e["id"] for e in els]
    assert len(ids) == len(set(ids))
    boxes = {e["id"]: e for e in els if e["type"] == "rectangle"}
    texts = [e for e in els if e["type"] == "text"]
    arrows = [e for e in els if e["type"] == "arrow"]
    assert boxes and texts and arrows, "a diagram needs boxes, labels and arrows"
    return els, boxes, texts, arrows


def _words(texts: list[dict[str, Any]]) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/']*", " ".join(t["text"] for t in texts))


def _decode_png(path: Path) -> tuple[int, int, np.ndarray]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, bytearray(), None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        assert zlib.crc32(ctype + chunk) & 0xFFFFFFFF == crc
        if ctype == b"IHDR":
            width, height, bits, color, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
            header = (width, height, bits, color, interlace)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
        pos += 12 + length
    assert header and header[2] == 8 and header[3] == 6 and header[4] == 0
    width, height, _, _, _ = header
    bpp = 4
    stride = width * bpp
    raw = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8).reshape(height, stride + 1)
    filters, rows = raw[:, 0], raw[:, 1:]
    assert set(filters.tolist()) <= {0, 1, 2, 3, 4}, "PNG scanline filter must be 0 to 4"
    pixels = np.zeros((height, width, bpp), dtype=np.uint8)
    for y in range(height):
        row, f = rows[y], int(filters[y])
        if f == 0:
            line = row.reshape(width, bpp)
        elif f == 1:  # Sub: cumulative sum per channel
            line = (np.cumsum(row.reshape(width, bpp), axis=0, dtype=np.uint64) & 0xFF).astype(np.uint8)
        elif f == 2:  # Up
            line = ((row.reshape(width, bpp).astype(np.uint16) + pixels[y - 1]) & 0xFF).astype(np.uint8) if y else row.reshape(width, bpp)
        else:
            # Average and Paeth predict from already reconstructed left and upper pixels.
            above = pixels[y - 1].reshape(-1).tobytes() if y else bytes(stride)
            src = row.tobytes()
            out = bytearray(stride)
            for i in range(bpp):
                left = 0
                if f == 3:
                    out[i] = (src[i] + ((left + above[i]) >> 1)) & 0xFF
                else:
                    out[i] = (src[i] + above[i]) & 0xFF
            for i in range(bpp, stride):
                a, b, c = out[i - bpp], above[i], above[i - bpp]
                if f == 3:
                    pred = (a + b) >> 1
                else:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                out[i] = (src[i] + pred) & 0xFF
            line = np.frombuffer(out, dtype=np.uint8).reshape(width, bpp)
        pixels[y] = line
    return width, height, pixels


def _test_handdrawn_scene(name: str) -> None:
    els, boxes, texts, arrows = _scene(name)
    by_id = {e["id"]: e for e in els}
    for e in els:
        if e["type"] == "text":
            assert e["fontFamily"] == 5, "Excalifont is the Excalidraw hand-drawn font"
            assert e["containerId"] in boxes
            box = boxes[e["containerId"]]
            assert any(b["id"] == e["id"] for b in box["boundElements"] or [])
            assert e["width"] <= box["width"] - 20 and e["height"] <= box["height"] - 16, e["text"]
        elif e["type"] in ("rectangle", "arrow") and e["id"] != "background":
            assert e["roughness"] >= 1, "the hand-drawn roughness must stay on"
    real_boxes = [b for b in boxes.values() if b["id"] != "background"]
    assert len([t for t in texts]) == len(real_boxes), "one label per box"
    for i, a in enumerate(real_boxes):
        for b in real_boxes[i + 1:]:
            overlap = (a["x"] < b["x"] + b["width"] and a["x"] + a["width"] > b["x"]
                       and a["y"] < b["y"] + b["height"] and a["y"] + a["height"] > b["y"])
            assert not overlap, f"{a['id']} overlaps {b['id']}"
    for a in arrows:
        assert a["endArrowhead"] == "arrow" and len(a["points"]) >= 2
        start, end = a["startBinding"], a["endBinding"]
        assert start and end and start["elementId"] in boxes and end["elementId"] in boxes
        p0 = (a["x"], a["y"])
        p1 = (a["x"] + a["points"][-1][0], a["y"] + a["points"][-1][1])
        for pt, box_id in ((p0, start["elementId"]), (p1, end["elementId"])):
            b = by_id[box_id]
            near_x = b["x"] - 4 <= pt[0] <= b["x"] + b["width"] + 4
            near_y = b["y"] - 4 <= pt[1] <= b["y"] + b["height"] + 4
            assert near_x and near_y, f"arrow {a['id']} leaves its bound box {box_id}"
            dist = min(abs(pt[0] - b["x"]), abs(pt[0] - b["x"] - b["width"]),
                       abs(pt[1] - b["y"]), abs(pt[1] - b["y"] - b["height"]))
            assert dist <= 4, f"arrow {a['id']} endpoint is not on box {box_id}"


def _box_put(pixels: np.ndarray, scale: float, box: dict[str, Any]) -> int:
    margin = 8
    x0 = round((box["x"] + 10 + margin) * scale)
    y0 = round((box["y"] + 10 + margin) * scale)
    x1 = round((box["x"] + box["width"] + 10 - margin) * scale)
    y1 = round((box["y"] + box["height"] + 10 - margin) * scale)
    patch = pixels[y0:y1, x0:x1, :3]
    return int((patch.sum(axis=2) < 360).sum())


def _test_rendered_png(name: str) -> None:
    els, boxes, texts, _ = _scene(name)
    path = ARCH / f"architecture-{name}.png"
    width, height, pixels = _decode_png(path)
    bg = boxes["background"]
    scale = width / (bg["width"] + 20)
    assert abs(height - (bg["height"] + 20) * scale) <= 1, "PNG does not match its Excalidraw canvas"
    assert width >= 1600 and height >= 1000, "the page needs a crisp 2x export"
    nonwhite = int((pixels[:, :, :3].sum(axis=2) < 745).sum())
    assert nonwhite > 10_000, "rendered diagram looks blank"
    for b in boxes.values():
        if b["id"] != "background":
            assert _box_put(pixels, scale, b) > 50, f"no rendered label inside {b['id']}"


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def test_png_decoder_handles_all_five_scanline_filters(tmp_path: Path) -> None:
    width, height, bpp = 9, 10, 4
    pixels = ((np.arange(height * width * bpp).reshape(height, width, bpp) * 37 + 11) % 256).astype(np.uint8)
    rows = pixels.reshape(height, width * bpp)
    encoded = bytearray()
    prev = np.zeros(width * bpp, dtype=np.uint8)
    for y, row in enumerate(rows):
        f = y % 5
        filtered = bytearray()
        for i, value in enumerate(row.tolist()):
            a = int(row[i - bpp]) if i >= bpp else 0
            b = int(prev[i])
            c = int(prev[i - bpp]) if i >= bpp else 0
            if f == 0:
                pred = 0
            elif f == 1:
                pred = a
            elif f == 2:
                pred = b
            elif f == 3:
                pred = (a + b) >> 1
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
            filtered.append((value - pred) & 0xFF)
        encoded.append(f)
        encoded.extend(filtered)
        prev = row
    png = (b"\x89PNG\r\n\x1a\n"
           + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + _png_chunk(b"IDAT", zlib.compress(bytes(encoded)))
           + _png_chunk(b"IEND", b""))
    path = tmp_path / "filters.png"
    path.write_bytes(png)
    got_w, got_h, decoded = _decode_png(path)
    assert (got_w, got_h) == (width, height)
    np.testing.assert_array_equal(decoded, pixels)


def test_excalidraw_sources_are_handdrawn_and_editable() -> None:
    for name in PAGES:
        _test_handdrawn_scene(name)


def test_rendered_pngs_show_the_excalidraw_scenes() -> None:
    for name in PAGES:
        _test_rendered_png(name)


def test_overview_is_plainer_and_simpler() -> None:
    _, boxes, texts, _ = _scene("overview")
    content = " ".join(t["text"] for t in texts)
    for fact in ("1799", "federal archives", "2,250 school records", "2,819", "Cited answers",
                 "Guided tour", "Dashboards", "Researchers", "citizens", "archivists"):
        assert fact in content, fact
    assert not re.search(r"archai\.|/api/|\.py\b|\.parquet|\.jsonl|\.duckdb|\.csv\b|https?://", content)
    real = [b for b in boxes.values() if b["id"] != "background"]
    assert len(real) <= 8 and len(_words(texts)) <= 70  # was 10 boxes / 118 words in Mermaid


def test_technical_map_keeps_the_engineering_facts_and_is_simpler() -> None:
    _, boxes, texts, _ = _scene("technical")
    content = " ".join(t["text"] for t in texts)
    for fact in ("archai.pipeline", "ingest", "clean", "link", "enrich", "agent", "export",
                 "archai.tools", "Apertus LLM", "archai.qa", "archai.dataq", "answer path",
                 "app.py", "HTTP API", "/api/ask", "/api/stats", "/api/site",
                 "Data stores", "stapfer_answers.parquet", "records.jsonl",
                 "archai.stats", "stapfer_stats.duckdb", "Apache Superset 6.1"):
        assert fact in content, fact
    real = [b for b in boxes.values() if b["id"] != "background"]
    assert len(real) <= 12 and len(_words(texts)) <= 110  # was 17 boxes / 177 words in Mermaid


def test_docs_pages_link_the_excalidraw_sources_and_existing_images() -> None:
    pages = [ARCH_PAGE, *PAGES.values()]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        targets = re.findall(r"!?\[[^\]]*\]\((/[^)\s]+)\)", text)
        assets = [t for t in targets if t.endswith((".png", ".excalidraw", ".mmd"))]
        assert assets, page
        for target in assets:
            assert not target.endswith(".mmd"), f"{page.name} still links a Mermaid source"
            assert (ROOT / "docs" / "public" / target.lstrip("/")).is_file(), f"broken docs asset link {target}"
    arch = ARCH_PAGE.read_text(encoding="utf-8")
    for name in PAGES:
        assert f"/architecture/architecture-{name}.png" in arch
        assert f"/architecture/architecture-{name}.excalidraw" in arch
        diagram = PAGES[name].read_text(encoding="utf-8")
        assert f"/architecture/architecture-{name}.png" in diagram
        assert f"/architecture/architecture-{name}.excalidraw" in diagram
        assert (ARCH / f"architecture-{name}.excalidraw").is_file()
    assert not list(ARCH.glob("*.mmd"))
