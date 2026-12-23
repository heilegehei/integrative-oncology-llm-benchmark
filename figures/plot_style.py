import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

_CODE_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", _CODE_ROOT / "reproduced_figures"))
DATA_DIR = Path(os.environ.get("FIG_DATA_DIR", _CODE_ROOT / "data_aggregated"))

PALETTE = {
    "navy": "#1B4965",
    "teal": "#2A9D8F",
    "coral": "#D95F3E",
    "amber": "#E9A03B",
    "slate": "#5C6B73",
    "purple": "#6D597A",
    "crimson": "#B22234",
    "light_bg": "#F7F9FB",
    "grid": "#E2E8F0",
    "dark_text": "#1E293B",
    "muted_text": "#64748B",
}

TIER_COLORS = {
    "7–10B": PALETTE["navy"],
    "7-10B": PALETTE["navy"],
    "13–20B": PALETTE["coral"],
    "13-20B": PALETTE["coral"],
}

ORIGIN_COLORS = {
    "Chinese-centric": PALETTE["navy"],
    "SEA/Multilingual (Qwen2.5-derived)": PALETTE["teal"],
    "International": PALETTE["coral"],
}

ORIGIN_MARKERS = {
    "Chinese-centric": "o",
    "SEA/Multilingual (Qwen2.5-derived)": "D",
    "International": "s",
}

ORIGIN_LABELS_LONG = {
    "Chinese-centric": "Chinese-centric (n = 15)",
    "SEA/Multilingual (Qwen2.5-derived)": "SEA/Qwen-derived (n = 1)",
    "International": "International (n = 4)",
}

ORIGIN_LABELS_SHORT = {
    "Chinese-centric": "CN-15",
    "SEA/Multilingual (Qwen2.5-derived)": "SEA-1",
    "International": "Intl-4",
}

def apply_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    serif_fonts = ["Times New Roman", "Times", "DejaVu Serif"]
    chosen_font = next(font for font in serif_fonts if font in available)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": serif_fonts,
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": PALETTE["dark_text"],
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.color": PALETTE["dark_text"],
        "ytick.color": PALETTE["dark_text"],
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 7.3,
        "legend.frameon": False,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 0.85,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stix",
    })
    return chosen_font

def add_panel_label(ax, label, x=-0.12, y=1.06, fontsize=10.5):
    ax.text(
        x, y, f"({label})",
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["dark_text"],
        va="bottom",
        ha="left",
    )

def cell_text_color(rgba):
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.52 else PALETTE["dark_text"]

def parse_rho_p(cell):
    rho, p_value = str(cell).strip().removesuffix(")").split("(")
    return float(rho), float(p_value)

def paired_difference_pp(row):
    return 100.0 * (row["only_A_correct"] - row["only_B_correct"]) / row["n"]

def short_model_name(name):
    mapping = {
        "InternLM2.5-7B-Chat": "InternLM2.5-7B",
        "InternLM2.5-20B-Chat": "InternLM2.5-20B",
        "Qwen2.5-14B-Instruct": "Qwen2.5-14B",
        "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
        "Sailor2-20B-Chat": "Sailor2-20B",
        "GLM-4-9B-Chat": "GLM-4-9B",
        "Hunyuan-7B-Instruct-0124": "Hunyuan-7B",
        "Yi-1.5-9B-Chat": "Yi-1.5-9B",
        "Orion-14B-Chat": "Orion-14B",
        "360Zhinao-7B-Chat-4K": "360Zhinao-7B",
        "Baichuan2-13B-Chat": "Baichuan2-13B",
        "Gemma-2-9B-IT": "Gemma-2-9B",
        "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
        "Baichuan2-7B-Chat": "Baichuan2-7B",
        "Phi-3-medium-4k-instruct": "Phi-3-medium-14B",
        "XVERSE-13B-Chat": "XVERSE-13B",
        "DeepSeek-LLM-7B-Chat": "DeepSeek-LLM-7B",
        "BatGPT-15B-sirius": "BatGPT-15B",
        "Granite-3.0-8B-Instruct": "Granite-3.0-8B",
        "MOSS-moon-003-sft": "MOSS-moon-16B",
    }
    return mapping.get(name, name)

def save_publication_figure(fig, stem, dpi=300):
    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    tif_path = os.path.join(OUT_DIR, f"{stem}.tiff")

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08, facecolor="white")

    img = Image.open(png_path).convert("RGB")
    img.save(tif_path, compression="tiff_lzw", dpi=(dpi, dpi))
    plt.close(fig)
    return {"png": png_path, "tiff": tif_path, "pdf": pdf_path, "size_px": img.size}
