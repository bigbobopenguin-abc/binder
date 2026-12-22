"""Stable, numbered reading copies for reflowable Word and Excel extracts."""
from pathlib import Path
import pymupdf

INK = (.10, .16, .22)
ACCENT = (.63, .15, .10)


def wrap(text, width, size):
    for line in text.splitlines():
        line = line.strip()
        while line:
            n = len(line)
            while pymupdf.get_text_length(line[:n], fontsize=size) > width:
                n -= 1
            if n < len(line):
                cut = line.rfind(" ", 0, n + 1)
                if cut > 0:
                    n = cut
            yield line[:n]
            line = line[n:].strip()


def render(records, out):
    """Original section and cell addresses stay intact. No native pagination assumed."""
    doc = pymupdf.open()
    name = records[0]["file"]
    y = 1000
    previous_sheet = None
    for item in records:
        sheet = item["where"].split(", cells")[0] if name.lower().endswith(".xlsx") else None
        if sheet != previous_sheet:
            y = 1000
            previous_sheet = sheet
        ascii_map = str.maketrans({'“':'"', '”':'"', '–':'-', '—':'-', '’':"'"})
        lines = list(wrap(item["text"].translate(ascii_map), 495, 11))
        height = 37 + len(lines)*15
        if height > 700:
            raise ValueError(f"Split long source record before pagination: {item['id']}")
        if y + height > 798:
            page = doc.new_page(width=595, height=842)
            page.insert_text((44, 40), "BINDER    /    REFERENCE COPY", fontname="hebo", fontsize=10, color=ACCENT)
            page.insert_text((44, 67), name, fontname="hebo", fontsize=18, color=INK)
            page.insert_text((44, 819), f"Generated from {Path(name).suffix.upper()[1:]}    /    Reference page {len(doc)}", fontsize=10, color=INK)
            y = 94
        page.draw_line((44,y), (551,y), color=(.78,.81,.84))
        page.insert_text((48,y+18), item["where"].translate(ascii_map), fontname="hebo", fontsize=11, color=ACCENT)
        for j,line in enumerate(lines):
            page.insert_text((48,y+36+15*j),line,fontsize=11,color=INK)
        item["reference_page"] = len(doc)
        item["boxes"] = [[44/595, (y+2)/842, 551/595, (y+height-4)/842]]
        y += height + 7
    for page in doc:
        path = out / f"{Path(name).stem}-p{page.number+1}.jpg"
        page.get_pixmap(matrix=pymupdf.Matrix(2,2)).save(path, jpg_quality=88)
    doc.close()
