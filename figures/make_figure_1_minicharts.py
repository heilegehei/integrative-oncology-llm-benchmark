from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

MINI_SPECS = [
    ("Figure_3_Scaling_Paradox_and_Pareto", 0, (0.12781, 0.13727, 0.85816, 0.85747), (886, 790)),
    ("Figure_3_Scaling_Paradox_and_Pareto", 2, (0.12805, 0.13700, 0.84916, 0.85480), (894, 792)),
    ("Figure_4_Paired_Divergence_Forest", 1, (0.28360, 0.17190, 0.51220, 0.75890), (1840, 615)),
    ("Figure_6_MultiResponse_Omission_Commission", 2, (0.13170, 0.11690, 0.86040, 0.87590), (1116, 978)),
    ("Figure_7_CMB_Leakage_and_Internal_Dedup", 0, (0.18427, 0.12570, 0.80280, 0.86690), (848, 886)),
]

def _capture_figures(data_dir: Path):
    os.environ["FIG_DATA_DIR"] = str(data_dir)
    import matplotlib.pyplot as plt
    import make_figs_2_to_4 as m24
    import make_figs_5_to_8 as m58
    from plot_style import apply_style

    captured = {}

    def fake_save(fig, stem, dpi=300):
        captured[stem] = fig
        return {"png": None, "tiff": None, "pdf": None, "size_px": None}

    m24.save_publication_figure = fake_save
    m58.save_publication_figure = fake_save

    apply_style()
    data = m24.load_verified_data()
    m24.make_figure_3(data)
    m24.make_figure_4(data)
    m58.make_figure_6()
    m58.make_figure_7()
    return captured

def _redraw_content_panel(ax, data_dir: Path):
    from plot_style import PALETTE

    df = pd.read_csv(data_dir / "table_scaling_within_family.csv")
    comp = "Qwen2.5-14B vs InternLM2.5-20B"
    subsets = [
        (0, "Primary Integrative Oncology (799)"),
        (2, "Primary: TCM (259)"),
        (4, "Primary: Western Medicine (515)"),
    ]
    ax.clear()
    ax.axvline(0.0, color="#334155", lw=1.0, zorder=3)
    ax.grid(axis="x", linestyle="--", alpha=0.55, zorder=0)
    for y, stratum in subsets:
        hit = df[(df["comparison"] == comp) & (df["stratum"] == stratum)]
        if len(hit) != 1:
            raise RuntimeError(f"Expected one scaling row for ({comp}, {stratum})")
        r = hit.iloc[0]
        n = float(r["n"])
        pa = 100.0 * float(r["only_A_correct"]) / n
        pb = 100.0 * float(r["only_B_correct"]) / n
        ax.axhspan(y - 0.42, y + 0.42, color="#F8FAFC", zorder=0)
        ax.barh(y, -pa, height=0.58, color=PALETTE["teal"], edgecolor="white", lw=0.6, zorder=2)
        ax.barh(y, pb, height=0.58, color=PALETTE["coral"], edgecolor="white", lw=0.6, zorder=2)
    ax.set_xlim(-19.8, 19.8)
    ax.set_ylim(5.55, -0.55)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def _crop_panel(fig, ax, fractions, target_px, out_path, dpi=600):
    from matplotlib.text import Annotation, Text

    for text in fig.findobj(Text):
        if isinstance(text, Annotation):
            text.set_color("white")
        else:
            text.set_visible(False)

    ax_pos = ax.get_position()
    ax_w = ax_pos.x1 - ax_pos.x0
    ax_h = ax_pos.y1 - ax_pos.y0
    cx0, cy0, cw, ch = fractions

    crop_x0 = ax_pos.x0 - (cx0 / cw) * ax_w
    crop_x1 = ax_pos.x1 + ((1.0 - cx0 - cw) / cw) * ax_w
    crop_y0 = ax_pos.y0 - (cy0 / ch) * ax_h
    crop_y1 = ax_pos.y1 + ((1.0 - cy0 - ch) / ch) * ax_h

    fig.set_dpi(dpi)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    height, width = rgba.shape[:2]
    img = Image.fromarray(rgba).convert("RGB")

    left = max(0, int(round(crop_x0 * width)))
    right = min(width, int(round(crop_x1 * width)))
    top = max(0, int(round((1.0 - crop_y1) * height)))
    bottom = min(height, int(round((1.0 - crop_y0) * height)))
    crop = img.crop((left, top, right, bottom))
    crop = crop.resize(tuple(target_px), Image.LANCZOS)
    crop.save(out_path, dpi=(300, 300))
    return out_path

def generate_mini_charts(data_dir: Path, out_dir: Path):
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = _capture_figures(Path(data_dir))

    fig4 = figs["Figure_4_Paired_Divergence_Forest"]
    _redraw_content_panel(fig4.axes[1], Path(data_dir))

    paths = []
    for idx, (stem, ax_idx, fractions, target_px) in enumerate(MINI_SPECS, start=1):
        fig = figs[stem]
        ax = fig.axes[ax_idx]
        out = out_dir / f"Figure_1_mini_{idx}_{target_px[0]}x{target_px[1]}.png"
        _crop_panel(fig, ax, fractions, target_px, out)
        paths.append(out)

    for fig in figs.values():
        plt.close(fig)
    return paths

def main():
    out_dir = Path(os.environ.get("FIG_OUT_DIR", "reproduced_figures")) / "figure1_minicharts"
    data_dir = Path(os.environ.get("FIG_DATA_DIR", HERE.parent / "data_aggregated"))
    paths = generate_mini_charts(data_dir, out_dir)
    for p in paths:
        print(p)

if __name__ == "__main__":
    main()
