"""Build Binder's search index from the documents in source_docs/.

Run this on your own computer whenever the documents change:

    pip install -r requirements-dev.txt
    python scripts/build_index.py

It writes data/index.json (text passages) and public/figures/*.jpg
(pictures cropped from the PDFs) and public/pages/*.jpg (page previews). Both get deployed; the original
documents do not.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import docx  # python-docx
import openpyxl
import pymupdf

from reference_pages import render

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "source_docs"
OUT_INDEX = ROOT / "data" / "index.json"
OUT_FIG = ROOT / "public" / "figures"
OUT_PAGES = ROOT / "public" / "pages"     # whole-page previews

# Who wrote each document. Binder tells the model which source to trust
# when two documents disagree.
AUTHORITY = {
    "MK4_Handbook_1.02.pdf": "manufacturer manual",
    "PrusaMK4_SOP.pdf": "site SOP (Penn State Abington, USA)",
    "MK4_Quick_Guide_Derived.docx": "team-made extract of the handbook",
    "MK4_Maintenance_Extract.xlsx": "team-made extract of the handbook",
    "Prusa_KB_Regular_Maintenance_MK4.pdf": "manufacturer help article (Prusa Knowledge Base)",
    "Prusa_KB_Layer_Shifting.pdf": "manufacturer help article (Prusa Knowledge Base, several printer models)",
}

CHUNK_CHARS = 1100
MIN_FIG_PT = 70          # ignore pictures smaller than this (icons, bullets)
MAX_FIG_PAGES = 3        # a picture repeated on more pages is a logo
MAX_FIGS_PER_PAGE = 4


def clean(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # join hyphen-wrapped words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split page text into passages of about `size` characters, on paragraph
    or line breaks, so a passage never spans two pages."""
    parts, cur = [], ""
    for para in re.split(r"\n(?=\S)", text):
        if cur and len(cur) + len(para) > size:
            parts.append(cur.strip())
            tail = cur[-200:] if len(cur) > 200 else ""   # small overlap,
            cur = tail[tail.find(" ") + 1:] if " " in tail else ""  # from a word start
        cur += para + "\n"
    if cur.strip():
        parts.append(cur.strip())
    return [p for p in parts if len(p) > 40]


def page_lines(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
    """Text lines in reading order, each with its position on the page."""
    lines = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((text, pymupdf.Rect(line["bbox"])))
    return lines


def split_lines(lines, page_rect, size: int = CHUNK_CHARS):
    """Group lines into passages of about `size` characters (two lines of
    overlap). Returns (text, boxes); boxes are line rectangles as fractions
    of the page width and height, so the page image can be highlighted."""
    out, start = [], 0
    while start < len(lines):
        end, length = start, 0
        while end < len(lines) and (length < size or end == start):
            length += len(lines[end][0]) + 1
            end += 1
        chunk = lines[start:end]
        text = clean("\n".join(t for t, _ in chunk))
        if len(text) > 40:
            W, H = page_rect.width, page_rect.height
            boxes = [[round(r.x0 / W, 4), round(r.y0 / H, 4), round(r.x1 / W, 4), round(r.y1 / H, 4)]
                     for _, r in chunk]
            out.append((text, boxes))
        if end >= len(lines):
            break
        start = max(end - 2, start + 1)
    return out


def manifest_urls() -> dict[str, str]:
    path = SRC / "source_manifest.json"
    if not path.exists():
        return {}
    return {d["filename"]: d["url"] for d in json.loads(path.read_text(encoding="utf-8"))}


def page_heading(page: pymupdf.Page) -> str:
    for block in page.get_text("blocks"):
        line = block[4].strip().split("\n")[0].strip()
        if 4 < len(line) < 90 and not line.isdigit():
            return line
    return ""


def load_pdf(path: Path, url: str | None):
    doc = pymupdf.open(path)
    passages, figures = [], []

    # Pictures that appear on many pages are logos or decorations.
    seen = collections.Counter()
    page_images = []
    for page in doc:
        # Hash the embedded bytes once instead of repeatedly decoding full pixmaps.
        images = [(hashlib.sha256(block["image"]).digest(), block["bbox"])
                  for block in page.get_text("dict")["blocks"] if block["type"] == 1]
        page_images.append(images)
        seen.update({digest for digest, _ in images})

    for page in doc:
        n = page.number + 1
        heading = page_heading(page)
        zoom = 1000 / page.rect.width                      # 1000 px wide preview
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(
            OUT_PAGES / f"{path.stem}-p{n}.jpg", jpg_quality=70)
        for i, (text, boxes) in enumerate(split_lines(page_lines(page), page.rect)):
            passages.append({
                "id": f"{path.stem}-p{n}-{i}",
                "file": path.name,
                "page": n,
                "where": f"p. {n}",
                "text": text,
                "boxes": boxes,   # where the passage sits on the page, for highlighting
                "url": f"{url}#page={n}" if url else None,
            })

        kept = 0
        for digest, bounds in page_images[page.number]:
            box = pymupdf.Rect(bounds) & page.rect
            if kept >= MAX_FIGS_PER_PAGE or box.is_empty:
                continue
            if box.width < MIN_FIG_PT or box.height < MIN_FIG_PT:
                continue
            if seen[digest] > MAX_FIG_PAGES:
                continue
            kept += 1
            fid = f"{path.stem}-p{n}-f{kept}"
            zoom = min(2.0, 900 / box.width)
            pix = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(zoom, zoom))
            pix.save(OUT_FIG / f"{fid}.jpg", jpg_quality=80)
            figures.append({
                "id": fid,
                "file": path.name,
                "page": n,
                "caption": heading or f"{path.name}, page {n}",
                "src": f"/figures/{fid}.jpg",
                "w": pix.width,
                "h": pix.height,
            })
    doc.close()
    return passages, figures


def load_docx(path: Path):
    """A Word file has no fixed pages, so each passage is located by its
    section heading instead."""
    d = docx.Document(path)
    passages, section, buf = [], "Introduction", []

    def flush():
        text = clean("\n".join(buf))
        if text:
            passages.append({
                "id": f"{path.stem}-s{len(passages)}",
                "file": path.name,
                "page": None,
                "where": f"section “{section}”",
                "text": f"{section}\n{text}",
                "url": None,
            })

    for p in d.paragraphs:
        if p.style.name.startswith(("Heading", "Title")):
            flush()
            section, buf = p.text.strip() or section, []
        elif p.text.strip():
            buf.append(p.text.strip())
    flush()
    for t, table in enumerate(d.tables):
        rows = [" | ".join(c.text.strip() for c in r.cells) for r in table.rows]
        passages.append({
            "id": f"{path.stem}-t{t}",
            "file": path.name,
            "page": None,
            "where": f"table {t + 1}",
            "text": "\n".join(rows),
            "url": None,
        })
    return passages


def load_xlsx(path: Path):
    """One passage per spreadsheet row, written as 'header: value' pairs."""
    wb = openpyxl.load_workbook(path, data_only=True)
    passages = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = [str(h).strip() if h is not None else "" for h in rows[0]]
        last_col = openpyxl.utils.get_column_letter(len(header))
        for r, row in enumerate(rows[1:], start=2):
            pairs = [f"{h}: {v}" for h, v in zip(header, row) if v not in (None, "")]
            if not pairs:
                continue
            passages.append({
                "id": f"{path.stem}-{ws.title}-r{r}",
                "file": path.name,
                "page": None,
                "where": f"sheet “{ws.title}”, cells A{r}:{last_col}{r}",
                "text": "\n".join(pairs),
                "url": None,
            })
    return passages


def main() -> int:
    labels_path = ROOT / "data" / "figure_labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    for name, digest in labels["sources"].items():
        if hashlib.sha256((SRC / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"Review figure labels and source manifest before replacing {name}.")
    for folder in (OUT_FIG, OUT_PAGES):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
    urls = manifest_urls()
    passages, figures = [], []
    for path in sorted(SRC.iterdir(), key=lambda p: p.name):
        ext = path.suffix.lower()
        if ext == ".pdf":
            p, f = load_pdf(path, urls.get(path.name))
            passages += p
            figures += f
        elif ext == ".docx":
            passages += load_docx(path)
        elif ext == ".xlsx":
            passages += load_xlsx(path)
        else:
            continue
        print(f"  {path.name}")

    for p in passages:
        p["authority"] = AUTHORITY.get(p["file"], "other document")

    for name in sorted({p["file"] for p in passages if not p["page"]}):
        render([p for p in passages if p["file"] == name], OUT_PAGES)
    OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_INDEX.write_text(json.dumps(
        {"passages": passages, "figures": figures}, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT_FIG.glob("*.jpg")) / 1e6
    print(f"{len(passages)} passages, {len(figures)} figures ({size:.1f} MB) -> {OUT_INDEX.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
