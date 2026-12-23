from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSET_PDF = HERE / "figure1_assets" / "Figure_1_Workflow_and_Cohort_base.pdf"

SYSTEM_FONT_FILES = {
    "regular": "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "bold": "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "bolditalic": "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
}
SYSTEM_SIMPLE_NAMES = {
    "regular": "TNRsimple",
    "bold": "TNRsimpleBold",
    "bolditalic": "TNRsimpleBoldItalic",
}
SYSTEM_NORMAL_NAMES = {
    "regular": "TNRnormal",
    "bold": "TNRnormalBold",
    "bolditalic": "TNRnormalBoldItalic",
}

REPLACEMENTS = [
    ("92.20% retained", "92.18% retained", "left"),
    (" = 969", " = 971", "left"),
    ("(7.80%)", "(7.82%)", "left"),
    ("318", "320", "left"),
    (" = 11,452", " = 11,450", "left"),
    (" = 6,583)", " = 6,581)", "left"),
    ("801", "799", "left"),
    ("608 single · 193 multiple", "606 single · 193 multiple", "left"),
    ("TCM Formulas: 88", "TCM content: 259", "left"),
    ("W. Pharmacotherapy: 76", "Western content: 515", "left"),
    ("11,452 items × 20 models", "11,450 items × 20 models", "left"),
    ("229,040 raw responses", "229,000 raw responses", "left"),
    ("197,371", "197,337", "left"),
    ("31,669", "31,663", "left"),
    ("31,482 unique", "31,476 unique", "left"),
    ("20 × 11,452 Scoring Matrix", "20 × 11,450 Scoring Matrix", "left"),
    ("11,452", "11,450", "left"),
    ("Correct: 119,058", "Correct: 119,054", "left"),
    ("(51.98%, net +2,545)", "(51.99%, Stage 2 +10,801)", "center"),
    ("Unextractable: 8,435", "Unextractable: 8,434", "left"),
    ("No model inference", "Correct: 108,253 (47.27%)", "center"),
    ("Spearman ρ = −0.042 (P = 0.859)", "Spearman ρ = −0.039 (P = 0.870)", "left"),
    ("CN-15: ρ = −0.160 (P = 0.569)", "CN-15: ρ = −0.154 (P = 0.585)", "left"),
    ("Primary 801 Accuracy (%)", "Primary 799 Accuracy (%)", "left"),
    ("Primary size ρ = −0.042", "Primary size ρ = −0.039", "left"),
    ("Cross-bank W = 0.9234", "Cross-bank W = 0.9232", "left"),
    ("All-6 accuracy: 76.55%", "All-6 accuracy: 76.57%", "left"),
    ("−0.4 pp Prim; −2.4 pp All-6***", "−0.38 pp Prim; −2.40 pp All-6***", "center"),
    ("+1.0 pp Prim; +1.6 pp All-6***", "+1.00 pp Prim; +1.56 pp All-6***", "center"),
    ("+9.9 pp***", "+9.89 pp Prim***", "left"),
    ("(0.042 s, 73.0%)", "(0.042 s, 73.1%)", "left"),
    ("(0.062 s, 74.4%)", "(0.062 s, 74.6%)", "left"),
    ("(0.129 s, 74.0%)", "(0.129 s, 74.2%)", "left"),
    ("Primary 801 Median Latency (s, log scale; 48 GB GPU)",
     "Primary 799 Median Latency (s, log scale; 48 GB GPU)", "left"),
    ("0.0416 s · 73.03%", "0.0416 s · 73.09%", "left"),
    ("0.0619 s · 74.41%", "0.0619 s · 74.59%", "left"),
    ("3. TCM vs. Western Pharmacotherapy", "3. TCM vs. Western Content", "left"),
    ("Fig. 4B", None, "left"),
    ("Primary 801 (n = 801)", "Primary 799 (n = 799)", "left"),
    ("9.9% (79)", "9.8% (78)", "left"),
    ("Tie (19.7% disc.), P = 1.00", "592 vs 593, P = 1.00", "left"),
    ("TCM Syndrome & Principles (n = 103)", None, "left"),
    ("0.0% (0)", None, "left"),
    ("8.7% (9)", None, "left"),
    ("InternLM +8.7 pp, P = 0.0039**", None, "left"),
    ("TCM Formulas & Materia Medica (n = 88)", "TCM content (n = 259)", "right"),
    ("5.7% (5)", "7.7% (20)", "right", {"dx": -14.8}),
    ("8.0% (7)", "8.9% (23)", "left", {"dx": 6.6}),
    ("InternLM +2.3 pp, P = 0.77", "InternLM +1.2 pp, P = 0.761", "left"),
    ("Audited Western Pharmacotherapy (n = 76)", None, "left"),
    ("13.2% (10)", None, "right"),
    ("7.9% (6)", None, "left"),
    ("Qwen +5.3 pp, P = 0.45", None, "left"),
    ("General TCM (n = 5,782)", "Western content (n = 515)", "right"),
    ("7.1% (408)", "10.7% (55)", "right", {"dx": -26.3}),
    ("9.3% (535)", "10.1% (52)", "left", {"dx": 5.9}),
    ("InternLM +2.2 pp, P < 0.001***", "Qwen +0.6 pp, P = 0.847", "left",
     {"bold": False, "color": "#64748B"}),
    ("Pooled Western-4 (n = 4,869)", None, "left"),
    ("12.5% (608)", None, "right"),
    ("12.1% (588)", None, "left"),
    ("Qwen +0.4 pp, P = 0.58", None, "left"),
    ("TCM Formulas & Materia", "TCM content", "left"),
    ("Medica (n = 88)", "(n = 259)", "left"),
    ("Audited Western Oncology", "Western content", "left"),
    ("Pharmacotherapy (n = 76)", "(n = 515)", "left"),
    ("Primary tie: 74.03%", "Near-tie: 592 vs 593", "left"),
    ("19.73% item discordance", "19.65% correctness disc.", "left"),
    ("4. Multiple-Response & Shared Traps", "4. Multiple-Response & Consensus Errors", "left",
     {"size": 17.8}),
    ("Across all 801 Primary", "Across all 799 Primary", "left"),
    ("items, 22 were missed", "items, 22 missed by all 20", "left"),
    ("by all 20 models.", "78 missed by ≥18/20.", "left"),
    ("Accuracy (%, N=10,038)", "Accuracy (%, N=10,036)", "left"),
    ("Pre-Dedup All-6 Accuracy (%, N=11,452)",
     "Pre-Dedup All-6 Accuracy (%, N=11,450)", "left"),
    ("CMB dedup (N=10,038):", "CMB dedup (N=10,036):", "left"),
    ("Internal dedup (N=11,028):", "Internal dedup (N=11,026):", "left"),
    ("CMB-clean: 10,038", "CMB-clean: 10,036", "left"),
    ("Internal: 11,028", "Internal: 11,026", "left"),
    ("Post-CMB Year ρ = +0.468 (P = 0.038)",
     "Post-CMB Year ρ = +0.468 (P = 0.0375)", "left"),
]

FILTERS = {
    "9.9% (79)": lambda s: s["bbox"][0] < 1400,
}
REPLACE_ALL = {"Primary 801 Accuracy (%)", "801", "11,452"}

def _spans(page):
    out = []
    d = page.get_text("rawdict")
    for block in d["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            direction = tuple(line.get("dir", (1.0, 0.0)))
            for span in line["spans"]:
                chars = span.get("chars", [])
                text = "".join(c["c"] for c in chars)
                if not text.strip():
                    continue
                s = dict(span)
                s["text"] = text
                s["chars"] = chars
                s["dir"] = direction
                out.append(s)
    return out

def _style(span):
    name = span["font"]
    if "BoldItal" in name or "BoldItalic" in name:
        return "bolditalic"
    if "Bold" in name:
        return "bold"
    return "regular"

def _has_descenders(text):
    return any(ch in text for ch in "gjpqy(),;[]{}Qρμχφγβς/")

def _is_rotated(span):
    return abs(span["dir"][1]) > 0.5

def _ink_rect(span):
    if _is_rotated(span):
        return pymupdf.Rect(span["bbox"])
    chars = [c for c in span["chars"] if c["c"].strip()]
    if not chars:
        return pymupdf.Rect(span["bbox"])
    x0 = min(c["bbox"][0] for c in chars)
    x1 = max(c["bbox"][2] for c in chars)
    base = span["origin"][1]
    size = span["size"]
    top = base - 0.78 * size
    bottom = base + (0.24 if _has_descenders(span["text"]) else 0.015) * size
    return pymupdf.Rect(x0, top, x1, bottom)

EMBEDDED_EXTRA = set("·×²")

def _embedded_ok(text):
    return all(ord(ch) < 128 or ch in EMBEDDED_EXTRA for ch in text)

def _split_runs(text):
    runs = []
    buf = ""
    cur_safe = None
    for ch in text:
        safe = ord(ch) < 128 or ch in EMBEDDED_EXTRA
        if buf and safe != cur_safe:
            runs.append((buf, cur_safe))
            buf = ""
        buf += ch
        cur_safe = safe
    if buf:
        runs.append((buf, cur_safe))
    return runs

def _rotation_degrees(span):
    dx, dy = span["dir"]
    if abs(dx) >= abs(dy):
        return 0 if dx > 0 else 180
    return 90 if dy < 0 else 270

def _collect_targets(spans, replacements):
    targets = []
    missing = []
    for repl in replacements:
        old, new, align = repl[0], repl[1], repl[2]
        override = repl[3] if len(repl) > 3 else None
        candidates = [s for s in spans if s["text"] == old]
        if old in FILTERS:
            candidates = [s for s in candidates if FILTERS[old](s)]
        if not candidates:
            missing.append(old)
            continue
        if old not in REPLACE_ALL:
            candidates = candidates[:1]
        for s in candidates:
            targets.append((s, new, align, override))
    return targets, missing

def _closure(spans, targets):
    target_keys = {(s["bbox"], s["text"]) for s, _new, _align, _override in targets}
    rects = {}
    for s, _new, _align, _override in targets:
        rects[(s["bbox"], s["text"])] = _ink_rect(s)
    keys = set(target_keys)
    changed = True
    while changed:
        changed = False
        for s in spans:
            key = (s["bbox"], s["text"])
            if key in keys:
                continue
            hit = False
            for ch in s["chars"]:
                cb = pymupdf.Rect(ch["bbox"])
                for k in list(keys):
                    if cb.intersects(rects[k]):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                keys.add(key)
                rects[key] = _ink_rect(s)
                changed = True
    return keys, rects

def _system_width(text, style, size):
    font = pymupdf.Font(fontfile=SYSTEM_FONT_FILES[style])
    return sum(
        font.text_length(run, fontsize=size) for run, _safe in _split_runs(text)
    )

def _insert(page, origin, text, style, size, color, direction, align, old_text, dx=0.0):
    if not text:
        return
    x, y = origin
    rotation = _rotation_degrees({"dir": direction})
    fontfile = SYSTEM_FONT_FILES[style]
    font = pymupdf.Font(fontfile=fontfile)

    if align != "left" and rotation == 0:
        old_len = _system_width(old_text, style, size)
        new_len = _system_width(text, style, size)
        if align == "center":
            x += (old_len - new_len) / 2.0
        elif align == "right":
            x += old_len - new_len
    x += dx

    runs = _split_runs(text)
    if rotation != 0:
        runs = [(text, _embedded_ok(text))]
    cursor = x
    for run, safe in runs:
        if not run:
            continue
        if safe:
            page.insert_text(
                (cursor, y), run, fontsize=size,
                fontname=SYSTEM_SIMPLE_NAMES[style], fontfile=fontfile,
                color=color, rotate=rotation, set_simple=1,
            )
        else:
            page.insert_text(
                (cursor, y), run, fontsize=size,
                fontname=SYSTEM_NORMAL_NAMES[style], fontfile=fontfile,
                color=color, rotate=rotation,
            )
        cursor += font.text_length(run, fontsize=size)

def update_text(page, replacements):
    spans = _spans(page)
    targets, missing = _collect_targets(spans, replacements)
    if missing:
        raise RuntimeError("Target text(s) not found in base PDF: " + repr(missing))

    keys, rects = _closure(spans, targets)
    target_map = {}
    for s, new, align, override in targets:
        target_map[(s["bbox"], s["text"])] = (new, align, override)

    span_by_key = {}
    for s in spans:
        span_by_key.setdefault((s["bbox"], s["text"]), s)

    for key in keys:
        page.add_redact_annot(rects[key], fill=None, cross_out=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )

    ordered = sorted(keys, key=lambda k: (k[0][1], k[0][0]))
    for key in ordered:
        s = span_by_key[key]
        if key in target_map:
            new, align, override = target_map[key]
        else:
            new, align, override = s["text"], "left", None
        color_int = s["color"]
        color = (
            ((color_int >> 16) & 255) / 255.0,
            ((color_int >> 8) & 255) / 255.0,
            (color_int & 255) / 255.0,
        )
        style = _style(s)
        size = s["size"]
        dx = 0.0
        if override:
            if "bold" in override:
                style = "bold" if override["bold"] else "regular"
            if "size" in override:
                size = float(override["size"])
            if "color" in override:
                hex_color = override["color"].lstrip("#")
                color = tuple(int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
            if "dx" in override:
                dx = float(override["dx"])
        _insert(
            page, s["origin"], new, style, size, color, s["dir"],
            align, s["text"], dx=dx,
        )
    return len(targets), len(keys)

def replace_mini_images(page, mini_paths):
    expected = [
        (1134.0, 221.74, 1360.0, 423.26),
        (1536.0, 222.39, 1762.0, 422.61),
        (1134.0, 486.41, 1709.0, 678.59),
        (1134.0, 745.97, 1360.0, 944.03),
        (1547.55, 739.0, 1750.45, 951.0),
    ]
    infos = []
    for image in page.get_images(full=True):
        xref = image[0]
        for rect in page.get_image_rects(xref):
            infos.append((rect, xref))
    if len(infos) != len(mini_paths):
        raise RuntimeError(
            f"Expected {len(mini_paths)} embedded images, found {len(infos)}"
        )

    used = set()
    for path, exp in zip(mini_paths, expected):
        exp_cx = (exp[0] + exp[2]) / 2.0
        exp_cy = (exp[1] + exp[3]) / 2.0
        best = None
        best_d = None
        for i, (rect, xref) in enumerate(infos):
            if i in used:
                continue
            cx = (rect.x0 + rect.x1) / 2.0
            cy = (rect.y0 + rect.y1) / 2.0
            d = (cx - exp_cx) ** 2 + (cy - exp_cy) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best = (i, xref)
        if best is None or best_d is None or best_d > 4.0:
            raise RuntimeError("Could not match a mini-chart image to its expected rectangle")
        used.add(best[0])
        page.replace_image(best[1], filename=str(path))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-pdf", default=str(ASSET_PDF))
    parser.add_argument("--out-dir", default=os.environ.get("FIG_OUT_DIR", "reproduced_figures"))
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("FIG_DATA_DIR", str(HERE.parent / "data_aggregated")),
    )
    parser.add_argument("--replace-minis", action="store_true",
                        help="also replace the five embedded mini-chart rasters")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    replacements = list(REPLACEMENTS)
    if args.replace_minis:
        replacements.append(("High-discrimination zone", None, "left"))

    mini_paths = None
    if args.replace_minis:
        os.environ["FIG_DATA_DIR"] = args.data_dir
        from make_figure_1_minicharts import generate_mini_charts

        mini_paths = generate_mini_charts(
            Path(args.data_dir), out_dir / "figure1_minicharts"
        )

    doc = pymupdf.open(args.base_pdf)
    page = doc[0]
    if mini_paths:
        replace_mini_images(page, mini_paths)
    n_targets, n_redacted = update_text(page, replacements)

    try:
        doc.subset_fonts()
    except Exception as exc:
        print("font subsetting skipped:", exc)
    pdf_path = out_dir / "Figure_1_Workflow_and_Cohort.pdf"
    doc.save(pdf_path, garbage=4, deflate=True)
    doc.close()

    src = pymupdf.open(pdf_path)
    pix = src[0].get_pixmap(dpi=300, alpha=False)
    png_path = out_dir / "Figure_1_Workflow_and_Cohort.png"
    pix.save(png_path)
    img = Image.open(png_path).convert("RGB")
    tif_path = out_dir / "Figure_1_Workflow_and_Cohort.tiff"
    img.resize((8068, 4538), Image.LANCZOS).save(
        tif_path, compression="tiff_lzw", dpi=(300, 300)
    )
    src.close()
    print(f"Figure 1 rewritten: targets={n_targets}, redacted spans={n_redacted} "
          f"({len(replacements)} text edits)")
    print("PDF:", pdf_path)
    print("PNG:", png_path, Image.open(png_path).size)
    print("TIFF:", tif_path, Image.open(tif_path).size)

if __name__ == "__main__":
    main()
