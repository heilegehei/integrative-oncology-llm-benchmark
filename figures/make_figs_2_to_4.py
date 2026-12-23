import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import PowerNorm
from scipy.stats import spearmanr, rankdata

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from plot_style import (
    DATA_DIR,
    PALETTE,
    ORIGIN_COLORS,
    ORIGIN_MARKERS,
    apply_style,
    add_panel_label,
    cell_text_color,
    parse_rho_p,
    paired_difference_pp,
    short_model_name,
    save_publication_figure,
)

def parse_median_iqr(cell_str):
    return float(str(cell_str).strip().split()[0])

def fmt_signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")

def fmt_sig(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""

def load_verified_data():
    data = {
        "six_banks": pd.read_csv(os.path.join(DATA_DIR, "table_20models_six_banks.csv")),
        "concordance": pd.read_csv(os.path.join(DATA_DIR, "table_cross_bank_concordance.csv")),
        "unified_corr": pd.read_csv(os.path.join(DATA_DIR, "table_unified_20model_correlations.csv")),
        "latency": pd.read_csv(os.path.join(DATA_DIR, "table_latency_pareto_20models.csv")),
        "format": pd.read_csv(os.path.join(DATA_DIR, "table_per_model_format_adherence.csv")),
        "forest": pd.read_csv(os.path.join(DATA_DIR, "table_all_paired_forest.csv")),
    }
    return data

def make_figure_2(data):
    df = data["six_banks"].copy().reset_index(drop=True)
    df_conc = data["concordance"].copy()

    n_models = len(df)
    y_pos = np.arange(n_models)

    fig = plt.figure(figsize=(7.48, 8.15))
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[2.45, 1.05], hspace=0.26
    )

    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[0], width_ratios=[1.22, 1.38, 0.06], wspace=0.06
    )
    ax_a = fig.add_subplot(gs_top[0])
    ax_b = fig.add_subplot(gs_top[1], sharey=ax_a)
    ax_cb = fig.add_subplot(gs_top[2])

    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs_outer[1], width_ratios=[1.22, 0.06, 0.25, 1.18], wspace=0.07
    )
    ax_c = fig.add_subplot(gs_bot[0])
    ax_cb_c = fig.add_subplot(gs_bot[1])
    ax_info = fig.add_subplot(gs_bot[3])

    for i in range(n_models):
        if i % 2 == 0:
            ax_a.axhspan(i - 0.5, i + 0.5, color="#F8FAFC", zorder=0)

    x_base = 20.0
    for i, row in df.iterrows():
        acc = row["primary_integrative_oncology_acc_pct"]
        lo = row["primary_boot_ci_low"]
        hi = row["primary_boot_ci_high"]
        orig = row["origin_group"]
        col = ORIGIN_COLORS[orig]
        mk = ORIGIN_MARKERS[orig]

        ax_a.plot([x_base, acc], [i, i], color=col, alpha=0.28, lw=1.6, zorder=1)
        ax_a.plot([lo, hi], [i, i], color=col, lw=1.35, zorder=2)
        ax_a.plot([lo, lo], [i - 0.16, i + 0.16], color=col, lw=0.9, zorder=2)
        ax_a.plot([hi, hi], [i - 0.16, i + 0.16], color=col, lw=0.9, zorder=2)
        ax_a.scatter(acc, i, s=26, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ax_a.text(
            hi + 1.0, i, f"{acc:.1f}%",
            va="center", ha="left", fontsize=6.4,
            fontweight="bold" if i < 4 else "normal",
            color=PALETTE["dark_text"],
        )

    y_labels = [
        f"#{int(r['rank_primary'])}  {short_model_name(r['model_short'])}"
        for _, r in df.iterrows()
    ]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_labels, fontsize=6.8)
    for idx, tick_lbl in enumerate(ax_a.get_yticklabels()):
        if idx < 4:
            tick_lbl.set_fontweight("bold")
    ax_a.set_ylim(n_models - 0.5, -0.5)
    ax_a.set_xlim(x_base, 86.5)
    ax_a.set_xticks([25, 40, 55, 70, 80])
    ax_a.set_xlabel("Primary Integrative Oncology Accuracy (%, n = 799)", fontsize=7.4)
    ax_a.set_title("Primary Benchmark (95% Cluster-Boot CI)", fontsize=8.3, pad=24, loc="left")
    ax_a.grid(axis="x", linestyle="--", alpha=0.65, zorder=0)
    ax_a.spines["left"].set_color("#94A3B8")

    n_cn = int((df["origin_group"] == "Chinese-centric").sum())
    n_sea = int((df["origin_group"] == "SEA/Multilingual (Qwen2.5-derived)").sum())
    n_intl = int((df["origin_group"] == "International").sum())
    leg_handles = [
        Line2D([0], [0], marker="o", color=PALETTE["navy"], lw=1.3, markersize=4.8,
               markeredgecolor="white", label=f"Chinese-centric (n = {n_cn})"),
        Line2D([0], [0], marker="D", color=PALETTE["teal"], lw=1.3, markersize=4.5,
               markeredgecolor="white", label=f"SEA/Qwen-derived (n = {n_sea})"),
        Line2D([0], [0], marker="s", color=PALETTE["coral"], lw=1.3, markersize=4.5,
               markeredgecolor="white", label=f"International (n = {n_intl})"),
    ]
    ax_a.legend(
        handles=leg_handles, loc="lower left", bbox_to_anchor=(-0.02, 1.005),
        ncol=2, handletextpad=0.35, columnspacing=0.85, labelspacing=0.22, fontsize=6.35,
    )
    add_panel_label(ax_a, "A", x=-0.42, y=1.095)

    bank_cols = [
        ("primary_integrative_oncology_acc_pct", "Primary\n(799)"),
        ("general_tcm_acc_pct", "Gen. TCM\n(5,782)"),
        ("radiation_oncology_acc_pct", "RadOnc\n(509)"),
        ("huaxi_lung_cancer_acc_pct", "Huaxi Lung\n(112)"),
        ("oncology_rad_2019_acc_pct", "2019 Onc\n(1,970)"),
        ("clinical_oncology_2023_acc_pct", "2023 Clin\n(2,278)"),
    ]
    mat = df[[c[0] for c in bank_cols]].to_numpy(dtype=float)
    cmap_hm = plt.get_cmap("YlGnBu")
    norm_hm = mpl.colors.Normalize(vmin=18.0, vmax=90.0)

    im = ax_b.imshow(mat, aspect="auto", cmap=cmap_hm, norm=norm_hm, zorder=1)
    ax_b.set_xticks(np.arange(len(bank_cols)) - 0.5, minor=True)
    ax_b.set_yticks(np.arange(n_models) - 0.5, minor=True)
    ax_b.grid(which="minor", color="white", linestyle="-", linewidth=0.7, zorder=2)
    ax_b.tick_params(which="minor", length=0)

    col_max = mat.max(axis=0)
    for r in range(n_models):
        for c in range(len(bank_cols)):
            val = mat[r, c]
            rgba = cmap_hm(norm_hm(val))
            txt_col = cell_text_color(rgba)
            is_best = (val == col_max[c])
            lbl = f"{val:.1f}*" if is_best else f"{val:.1f}"
            ax_b.text(
                c, r, lbl,
                ha="center", va="center",
                fontsize=6.2 if is_best else 6.0,
                fontweight="bold" if is_best else "normal",
                color=txt_col, zorder=4,
            )
            if is_best:
                rect = Rectangle(
                    (c - 0.48, r - 0.47), 0.96, 0.94,
                    fill=False, edgecolor=PALETTE["amber"], linewidth=1.6, zorder=5,
                )
                ax_b.add_patch(rect)

    ax_b.set_xticks(np.arange(len(bank_cols)))
    ax_b.set_xticklabels([c[1] for c in bank_cols], fontsize=6.6, fontweight="bold")
    ax_b.xaxis.tick_top()
    ax_b.tick_params(axis="x", pad=2.5, length=0)
    ax_b.tick_params(axis="y", left=False, labelleft=False)
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    ax_b.set_xlabel("Gold box & bold* = #1 model in each benchmark column", fontsize=6.5, fontweight="normal", color=PALETTE["muted_text"], labelpad=5)
    add_panel_label(ax_b, "B", x=-0.04, y=1.095)

    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label("Accuracy (%)", fontsize=7.0, fontweight="bold")
    cb.ax.tick_params(labelsize=6.4)
    cb.outline.set_linewidth(0.6)

    bank_order_csv = [
        "Primary Integrative Oncology",
        "General TCM",
        "Radiation Oncology",
        "Huaxi Lung Cancer",
        "2019 Oncology & Radiotherapy",
        "2023 Clinical Oncology",
    ]
    bank_short = [
        "Primary (799)",
        "Gen. TCM",
        "RadOnc",
        "Huaxi Lung",
        "2019 Onc&RT",
        "2023 ClinOnc",
    ]
    corr_mat = np.zeros((6, 6))
    for i, b1 in enumerate(bank_order_csv):
        for j, b2 in enumerate(bank_order_csv):
            sub = df_conc[(df_conc["bank_1"] == b1) & (df_conc["bank_2"] == b2)]
            corr_mat[i, j] = float(sub["spearman_rho"].iloc[0])

    mask_upper = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    plot_mat = np.ma.array(corr_mat, mask=mask_upper)

    cmap_c = plt.get_cmap("Blues")
    norm_c = mpl.colors.Normalize(vmin=0.72, vmax=1.00)
    im_c = ax_c.imshow(plot_mat, cmap=cmap_c, norm=norm_c, aspect="auto")

    for i in range(6):
        for j in range(6):
            if j <= i:
                val = corr_mat[i, j]
                rgba = cmap_c(norm_c(val))
                txt_col = cell_text_color(rgba)
                txt = "1.00" if i == j else f"{val:.3f}"
                ax_c.text(
                    j, i, txt, ha="center", va="center",
                    fontsize=6.3, fontweight="bold" if i != j and val >= 0.95 else "normal",
                    color=txt_col,
                )

    ax_c.set_xticks(np.arange(6))
    ax_c.set_xticklabels(bank_short, rotation=32, ha="right", fontsize=6.6)
    ax_c.set_yticks(np.arange(6))
    ax_c.set_yticklabels(bank_short, fontsize=6.6)
    ax_c.set_title("Cross-Bank Spearman Rank Correlations (ρ)", fontsize=8.1, pad=6, loc="left")
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.set_xticks(np.arange(6) - 0.5, minor=True)
    ax_c.set_yticks(np.arange(6) - 0.5, minor=True)
    ax_c.grid(which="minor", color="white", lw=0.8)
    ax_c.tick_params(which="minor", length=0)
    add_panel_label(ax_c, "C", x=-0.26, y=1.06)

    cb_c = fig.colorbar(im_c, cax=ax_cb_c)
    cb_c.set_label("Spearman ρ", fontsize=6.8, fontweight="bold")
    cb_c.ax.tick_params(labelsize=6.3)
    cb_c.outline.set_linewidth(0.6)

    w_all = df_conc.loc[df_conc["bank_1"] == "Kendall_W (All 20 models)"]
    rank_matrix = np.vstack([
        rankdata(df[col].to_numpy(dtype=float)) for col, _ in bank_cols
    ])
    n_subjects = rank_matrix.shape[1]
    rank_sums = rank_matrix.sum(axis=0)
    s_stat = float(((rank_sums - rank_sums.mean()) ** 2).sum())
    tie_corr = 0.0
    for rank_row in rank_matrix:
        _, counts = np.unique(rank_row, return_counts=True)
        tie_corr += float((counts ** 3 - counts).sum())
    w_all_val = 12.0 * s_stat / (
        len(bank_cols) ** 2 * (n_subjects ** 3 - n_subjects)
        - len(bank_cols) * tie_corr
    )
    df_chi = n_models - 1
    chi2_all = len(bank_cols) * df_chi * w_all_val
    concordance_p = float(w_all["p_value"].iloc[0])

    df_uc = data["unified_corr"].set_index("Benchmark")
    tcm_uc = df_uc.loc["General TCM (5,782)"]
    tcm_cn_med = parse_median_iqr(tcm_uc["CN15_Med_IQR"])
    tcm_intl_med = parse_median_iqr(tcm_uc["Intl4_Med_IQR"])
    tcm_mw_p = float(tcm_uc["CN_vs_Intl_MW_P"])

    ax_info.set_xlim(0, 10)
    ax_info.set_ylim(0, 10)
    ax_info.axis("off")

    ax_info.text(
        0.15, 9.45, "Cross-Bank Concordance",
        color=PALETTE["dark_text"], fontsize=8.4, fontweight="bold", ha="left", va="top",
    )
    ax_info.text(
        0.15, 7.90, f"Kendall's W = {w_all_val:.4f}",
        color=PALETTE["navy"], fontsize=10.2, fontweight="bold", ha="left", va="center",
    )
    ax_info.text(
        0.15, 6.65,
        f"χ² = {chi2_all:.2f}, df = {df_chi}, P = {concordance_p:.2e}",
        color=PALETTE["teal"], fontsize=7.5, fontweight="bold", ha="left", va="center",
    )

    top1 = df.loc[df["all6_acc_pct"].idxmax()]
    n_led = sum(top1[column] == df[column].max() for column, _ in bank_cols)
    top_huaxi = df.loc[df["huaxi_lung_cancer_acc_pct"].idxmax()]
    lines = [
        (f"• Unified cohort: {n_models} models (7B–20B)", PALETTE["dark_text"], "normal", 1.00),
        (f"• {short_model_name(top1['model_short'])} ranks #1 on {n_led}/{len(bank_cols)} banks & All-6", PALETTE["dark_text"], "bold", 0.78),
        (f"  ({top1['all6_acc_pct']:.2f}%; {int(top1['all6_correct']):,}/{int(top1['all6_N']):,})", PALETTE["muted_text"], "normal", 0.98),
        (f"• {short_model_name(top_huaxi['model_short'])} leads Huaxi Lung ({top_huaxi['huaxi_lung_cancer_acc_pct']:.2f}%)", PALETTE["dark_text"], "normal", 0.98),
        (f"• Gen. TCM: CN-15 vs. Intl-4 median", PALETTE["dark_text"], "normal", 0.78),
        (f"  {tcm_cn_med:.2f}% vs. {tcm_intl_med:.2f}% (P = {tcm_mw_p:.4f})", PALETTE["navy"], "bold", 0.90),
    ]
    y_cursor = 5.25
    for txt, col_txt, wt_txt, step_y in lines:
        ax_info.text(
            0.15, y_cursor, txt,
            color=col_txt, fontsize=6.9, fontweight=wt_txt,
            ha="left", va="center",
        )
        y_cursor -= step_y

    return save_publication_figure(fig, "Figure_2_Unified_20Model_Leaderboard", dpi=300)

def make_figure_3(data):
    df_six = data["six_banks"].copy()
    df_uc = data["unified_corr"].set_index("Benchmark")
    df_lat = data["latency"].copy()
    df_fmt = data["format"].copy()

    df = df_six.merge(
        df_lat[["model_short", "primary_gen_median_s", "groupA_6581_gen_median_s", "pareto_primary_vs_groupA_latency"]],
        on="model_short", how="left",
    ).merge(
        df_fmt[["model_short", "all6_no_valid_choice_pct", "primary_resp_chars_median"]],
        on="model_short", how="left",
    )

    rho_par_all20, p_par_all20 = parse_rho_p(df_uc.loc["Primary Integrative Oncology (799)", "Rho_Params_All20"])
    rho_par_cn15, p_par_cn15 = parse_rho_p(df_uc.loc["Primary Integrative Oncology (799)", "Rho_Params_CN15"])
    rho_yr_prim, p_yr_prim = parse_rho_p(df_uc.loc["Primary Integrative Oncology (799)", "Rho_Year_All20"])
    rho_yr_all6, p_yr_all6 = parse_rho_p(df_uc.loc["All 6 Banks Pooled (11,450)", "Rho_Year_All20"])
    rho_yr_rad, p_yr_rad = parse_rho_p(df_uc.loc["Radiation Oncology (509; 2026)", "Rho_Year_All20"])
    rho_yr_huaxi, p_yr_huaxi = parse_rho_p(df_uc.loc["Huaxi Lung Cancer (112; 2026)", "Rho_Year_All20"])

    n_cn = int((df["origin_group"] == "Chinese-centric").sum())
    n_sea = int((df["origin_group"] == "SEA/Multilingual (Qwen2.5-derived)").sum())
    n_intl = int((df["origin_group"] == "International").sum())

    fig, axes = plt.subplots(2, 2, figsize=(7.48, 6.95))
    fig.subplots_adjust(wspace=0.29, hspace=0.37)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    ax_a.grid(True, linestyle="--", alpha=0.6, zorder=0)

    x_dodge_a = {
        "InternLM2.5-7B-Chat": -0.18,
        "Qwen2.5-7B-Instruct": +0.18,
        "Hunyuan-7B-Instruct-0124": -0.15,
        "360Zhinao-7B-Chat-4K": +0.15,
        "Baichuan2-7B-Chat": -0.12,
        "DeepSeek-LLM-7B-Chat": +0.12,
        "Baichuan2-13B-Chat": -0.12,
        "XVERSE-13B-Chat": +0.12,
        "Qwen2.5-14B-Instruct": -0.12,
        "Orion-14B-Chat": +0.12,
        "Phi-3-medium-4k-instruct": +0.15,
        "InternLM2.5-20B-Chat": -0.12,
        "Sailor2-20B-Chat": +0.15,
    }

    coords_a = {}
    for _, r in df.iterrows():
        m = r["model_short"]
        orig = r["origin_group"]
        px = r["params_B"] + x_dodge_a.get(m, 0.0)
        py = r["primary_integrative_oncology_acc_pct"]
        coords_a[m] = (px, py)
        ax_a.scatter(
            px, py,
            s=36,
            color=ORIGIN_COLORS[orig],
            marker=ORIGIN_MARKERS[orig],
            edgecolor="white", linewidth=0.65, zorder=4,
        )

    pair_specs = [
        (
            "InternLM2.5-7B-Chat", "InternLM2.5-20B-Chat",
            PALETTE["crimson"], -0.16,
            "InternLM2.5 (7B→20B)",
            (13.5, 83.2), "center",
        ),
        (
            "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct",
            PALETTE["teal"], 0.16,
            "Qwen2.5 (7B→14B)",
            (14.0, 66.8), "center",
        ),
        (
            "Baichuan2-7B-Chat", "Baichuan2-13B-Chat",
            PALETTE["amber"], -0.14,
            "Baichuan2 (7B→13B)",
            (11.3, 49.8), "left",
        ),
    ]
    forest = data["forest"].set_index(["model_A", "model_B", "stratum_label"])
    for m1, m2, col, rad, family_label, txt_pos, ha in pair_specs:
        primary = forest.loc[(m2, m1, "Primary Integrative Oncology (n=799)")]
        pooled = forest.loc[(m2, m1, "All 6 Banks Pooled (n=11,450)")]
        primary_effect = f"{fmt_signed(paired_difference_pp(primary), 2)} pp Prim{fmt_sig(primary['mcnemar_exact_p'])}"
        pooled_effect = f"{fmt_signed(paired_difference_pp(pooled), 2)} pp All-6{fmt_sig(pooled['mcnemar_exact_p'])}"
        txt = f"{family_label}\n{primary_effect}; {pooled_effect}" if m1 != "Baichuan2-7B-Chat" else f"{family_label}\n{primary_effect}"
        p1, p2 = coords_a[m1], coords_a[m2]
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            connectionstyle=f"arc3,rad={rad}",
            color=col, lw=1.6, zorder=5,
        )
        ax_a.add_patch(arr)
        ax_a.text(
            txt_pos[0], txt_pos[1], txt,
            fontsize=6.0, fontweight="bold", color=col,
            ha=ha, va="center", linespacing=1.12,
            zorder=6,
        )

    labels_a = [
        ("Sailor2-20B-Chat", (19.9, 67.2), "right"),
        ("GLM-4-9B-Chat", (5.85, 68.4), "left"),
        ("Gemma-2-9B-IT", (9.2, 60.2), "center"),
        ("Phi-3-medium-4k-instruct", (14.7, 44.3), "left"),
        ("MOSS-moon-003-sft", (16.7, 28.8), "left"),
        ("Granite-3.0-8B-Instruct", (8.7, 35.8), "left"),
    ]
    for m, (tx, ty), ha in labels_a:
        px, py = coords_a[m]
        ax_a.annotate(
            short_model_name(m), xy=(px, py), xytext=(tx, ty),
            fontsize=5.95, color=PALETTE["dark_text"], ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5, shrinkA=1, shrinkB=2.5),
            zorder=5,
        )

    sign_all20 = "−" if rho_par_all20 < 0 else "+"
    sign_cn15 = "−" if rho_par_cn15 < 0 else "+"
    ax_a.text(
        0.03, 0.04,
        f"Spearman ρ = {sign_all20}{abs(rho_par_all20):.3f} (P = {p_par_all20:.3f})\n"
        f"CN-15: ρ = {sign_cn15}{abs(rho_par_cn15):.3f} (P = {p_par_cn15:.3f})",
        transform=ax_a.transAxes, fontsize=6.2, fontweight="bold", color=PALETTE["dark_text"],
        va="bottom", ha="left",
        zorder=6,
    )

    ax_a.set_xlim(5.6, 21.4)
    ax_a.set_ylim(24.0, 89.0)
    ax_a.set_xticks([7, 9, 13, 14, 16, 20])
    ax_a.set_xlabel("Parameter Count (Billions)", fontsize=7.6)
    ax_a.set_ylabel("Primary 799 Accuracy (%)", fontsize=7.6)
    ax_a.set_title("Parameter Scaling Paradox & Within-Family Pairs", fontsize=8.2, pad=7, loc="left")

    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=5.0, label=f"CN-{n_cn}"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["teal"],
               markeredgecolor="white", markersize=4.6, label=f"SEA-{n_sea}"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["coral"],
               markeredgecolor="white", markersize=4.8, label=f"Intl-{n_intl}"),
    ]
    ax_a.legend(handles=leg_a, loc="center right", bbox_to_anchor=(0.99, 0.50), ncol=1, fontsize=6.1,
                handletextpad=0.25, labelspacing=0.35, frameon=False)
    add_panel_label(ax_a, "A", x=-0.16, y=1.04)

    ax_b.grid(True, linestyle="--", alpha=0.6, zorder=0)

    year_offsets = {}
    for yr, grp in df.groupby("release_year"):
        grp_sorted = grp.sort_values("all6_acc_pct")
        k = len(grp_sorted)
        if k == 1:
            offsets = [0.0]
        else:
            half_w = 0.16 if yr == 2023 else 0.21
            spread = np.linspace(-half_w, half_w, k)
            idx_order = np.argsort([abs(i - (k - 1) / 2.0) for i in range(k)])
            offsets = np.zeros(k)
            for pos, orig in enumerate(idx_order):
                offsets[orig] = spread[pos]
        for m, off in zip(grp_sorted["model_short"], offsets):
            year_offsets[m] = yr + off

    med_2023 = df.loc[df["release_year"] == 2023, "all6_acc_pct"].median()
    med_2024 = df.loc[df["release_year"] == 2024, "all6_acc_pct"].median()
    ax_b.plot([2022.74, 2023.26], [med_2023, med_2023], color=PALETTE["dark_text"], lw=1.6, zorder=2, alpha=0.75)
    ax_b.text(2022.49, med_2023 + 3.0, f"Med\n{med_2023:.1f}%", fontsize=5.55, fontweight="bold",
              color=PALETTE["muted_text"], va="center", ha="left", linespacing=1.05)

    ax_b.plot([2023.72, 2024.28], [med_2024, med_2024], color=PALETTE["dark_text"], lw=1.6, zorder=2, alpha=0.75)
    ax_b.text(2024.32, med_2024, f"Med {med_2024:.1f}%", fontsize=5.7, fontweight="bold",
              color=PALETTE["muted_text"], va="center", ha="left")

    coords_b = {}
    for _, r in df.iterrows():
        m = r["model_short"]
        orig = r["origin_group"]
        px = year_offsets[m]
        py = r["all6_acc_pct"]
        coords_b[m] = (px, py)
        ax_b.scatter(
            px, py,
            s=36,
            color=ORIGIN_COLORS[orig],
            marker=ORIGIN_MARKERS[orig],
            edgecolor="white", linewidth=0.65, zorder=4,
        )

    ax_b.text(2023.0, 51.0, "2023 vintage (n = 5)", fontsize=6.1,
              fontweight="bold", color=PALETTE["slate"], ha="center", va="bottom")

    labels_b = [
        ("InternLM2.5-7B-Chat", (2024.30, 77.6), "left"),
        ("InternLM2.5-20B-Chat", (2024.32, 73.2), "left"),
        ("Qwen2.5-14B-Instruct", (2023.58, 73.6), "right"),
        ("Qwen2.5-7B-Instruct", (2023.58, 69.2), "right"),
        ("Sailor2-20B-Chat", (2023.58, 64.8), "right"),
        ("Hunyuan-7B-Instruct-0124", (2024.98, 65.8), "center"),
        ("Baichuan2-13B-Chat", (2023.29, 48.2), "left"),
        ("XVERSE-13B-Chat", (2023.29, 41.2), "left"),
        ("BatGPT-15B-sirius", (2023.29, 35.2), "left"),
        ("MOSS-moon-003-sft", (2023.29, 23.4), "left"),
        ("Granite-3.0-8B-Instruct", (2024.30, 29.7), "left"),
    ]
    for m, (tx, ty), ha in labels_b:
        px, py = coords_b[m]
        ax_b.annotate(
            short_model_name(m), xy=(px, py), xytext=(tx, ty),
            fontsize=5.85, color=PALETTE["dark_text"], ha=ha, va="center",
            fontweight="bold" if m == "InternLM2.5-7B-Chat" else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5, shrinkA=1, shrinkB=2.5),
            zorder=5,
        )

    ax_b.text(
        0.03, 0.97,
        f"Primary 799: ρ = {rho_yr_prim:+.3f} (P = {p_yr_prim:.3f})\n"
        f"All-6 Pooled: ρ = {rho_yr_all6:+.3f} (P = {p_yr_all6:.3f})\n"
        f"2026 External Banks: RadOnc ρ = {rho_yr_rad:+.3f} (P = {p_yr_rad:.3f});\n"
        f"  Huaxi ρ = {rho_yr_huaxi:+.3f} (P = {p_yr_huaxi:.3f})",
        transform=ax_b.transAxes, fontsize=5.85, fontweight="bold", color=PALETTE["navy"],
        va="top", ha="left", linespacing=1.18,
        zorder=6,
    )

    ax_b.set_xlim(2022.44, 2025.42)
    ax_b.set_ylim(18.5, 94.5)
    ax_b.set_xticks([2023, 2024, 2025])
    ax_b.set_xticklabels(["2023\n(n = 5)", "2024\n(n = 14)", "2025\n(n = 1)"], fontsize=6.9)
    ax_b.set_xlabel("Model Release Year", fontsize=7.5)
    ax_b.set_ylabel("All-6 Pooled Accuracy (%, n = 11,450)", fontsize=7.5)
    ax_b.set_title("Generational Progress Outweighs Nominal Scale", fontsize=8.0, pad=7, loc="left")
    add_panel_label(ax_b, "B", x=-0.16, y=1.04)

    ax_c.grid(True, which="major", linestyle="--", alpha=0.6, zorder=0)
    ax_c.set_xscale("log")

    sizes_c = 16.0 + (df["params_B"] - 6.0) * 6.2
    cost_col = "primary_gen_median_s"
    pareto_df = df[df["pareto_primary_vs_groupA_latency"]].sort_values(cost_col)
    px_par = pareto_df[cost_col].to_numpy()
    py_par = pareto_df["primary_integrative_oncology_acc_pct"].to_numpy()

    ax_c.plot(px_par, py_par, color=PALETTE["teal"], lw=2.3, zorder=5)
    ax_c.plot([px_par[0], px_par[0]], [24.0, py_par[0]], color=PALETTE["teal"], ls=":", lw=0.9, alpha=0.65, zorder=2)
    ax_c.plot([px_par[-1], 0.76], [py_par[-1], py_par[-1]], color=PALETTE["teal"], ls=":", lw=0.9, alpha=0.65, zorder=2)

    for (_, r), sz in zip(df.iterrows(), sizes_c):
        col = ORIGIN_COLORS[r["origin_group"]]
        is_par = bool(r["pareto_primary_vs_groupA_latency"])
        ax_c.scatter(
            r[cost_col], r["primary_integrative_oncology_acc_pct"],
            s=sz, color=col,
            edgecolor=PALETTE["teal"] if is_par else "white",
            linewidth=1.6 if is_par else 0.7,
            alpha=0.90, zorder=4 if not is_par else 6,
        )

    lat_map = df.set_index("model_short")
    ann_c = [
        ("Qwen2.5-7B-Instruct", (0.031, 81.0), "left", "{name}\n({lat:.4f} s, {acc:.2f}%)"),
        ("InternLM2.5-7B-Chat", (0.086, 81.2), "left", "{name}\n({lat:.4f} s, {acc:.2f}%)"),
        ("Qwen2.5-14B-Instruct", (0.125, 69.2), "left", "{name} ({lat:.4f} s)"),
        ("InternLM2.5-20B-Chat", (0.260, 79.0), "left", "{name}\n({lat:.4f} s, {acc:.2f}%)"),
        ("Sailor2-20B-Chat", (0.37, 65.8), "right", "{name}\n({lat:.4f} s)"),
        ("Yi-1.5-9B-Chat", (0.50, 57.2), "right", "{name}\n({lat:.4f} s)"),
        ("XVERSE-13B-Chat", (0.43, 47.6), "left", "{name}\n({lat:.4f} s)"),
        ("MOSS-moon-003-sft", (0.195, 28.8), "left", "{name}"),
    ]
    for m, (tx, ty), ha, label_template in ann_c:
        px = lat_map.loc[m, cost_col]
        py = lat_map.loc[m, "primary_integrative_oncology_acc_pct"]
        is_bold = lat_map.loc[m, "pareto_primary_vs_groupA_latency"]
        label_txt = label_template.format(name=short_model_name(m), lat=px, acc=py)
        ax_c.annotate(
            label_txt, xy=(px, py), xytext=(tx, ty),
            fontsize=5.65,
            fontweight="bold" if is_bold else "normal",
            color=PALETTE["teal"] if is_bold else PALETTE["dark_text"],
            ha=ha, va="center", linespacing=1.1,
            arrowprops=dict(
                arrowstyle="-",
                color=PALETTE["teal"] if is_bold else "#94A3B8",
                lw=0.75 if is_bold else 0.55,
                shrinkA=1.2, shrinkB=3.0,
            ),
            zorder=7,
        )

    ax_c.set_xlim(0.030, 0.78)
    ax_c.set_ylim(24.0, 86.0)
    ax_c.set_xticks([0.04, 0.06, 0.1, 0.2, 0.4, 0.6])
    ax_c.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(["0.04", "0.06", "0.10", "0.20", "0.40", "0.60"]))
    ax_c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c.set_xlabel("Primary 799 Median Latency (s, log scale; 48 GB GPU)", fontsize=7.3)
    ax_c.set_ylabel("Primary 799 Accuracy (%)", fontsize=7.5)
    ax_c.set_title("Accuracy–Efficiency Pareto Frontier (Uniform 48 GB GPU)", fontsize=8.0, pad=7, loc="left")

    leg_c = [
        Line2D([0], [0], color=PALETTE["teal"], lw=2.0, label="Pareto frontier"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["slate"], markersize=4.4, label="7B"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["slate"], markersize=6.6, label="14B"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["slate"], markersize=8.3, label="20B"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", fontsize=6.0, handletextpad=0.35, labelspacing=0.35,
                frameon=False)
    add_panel_label(ax_c, "C", x=-0.16, y=1.04)

    ax_d.grid(True, which="major", linestyle="--", alpha=0.6, zorder=0)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")

    rho_len_lat, p_len_lat = spearmanr(df["primary_resp_chars_median"], df["primary_gen_median_s"])

    x_mult_d = {
        "Qwen2.5-7B-Instruct": 0.90,
        "Baichuan2-7B-Chat": 1.11,
        "Hunyuan-7B-Instruct-0124": 0.90,
        "Llama-3.1-8B-Instruct": 1.11,
        "Orion-14B-Chat": 0.90,
        "Qwen2.5-14B-Instruct": 1.11,
        "XVERSE-13B-Chat": 0.92,
        "BatGPT-15B-sirius": 1.09,
    }

    cmap_d = plt.get_cmap("YlOrRd")
    norm_d = PowerNorm(gamma=0.45, vmin=0.0, vmax=33.0)

    xs_d = [r["primary_resp_chars_median"] * x_mult_d.get(r["model_short"], 1.0) for _, r in df.iterrows()]
    ys_d = df["primary_gen_median_s"].to_numpy()
    cs_d = df["all6_no_valid_choice_pct"].to_numpy()

    sc_d = ax_d.scatter(
        xs_d, ys_d, c=cs_d, cmap=cmap_d, norm=norm_d,
        s=48, edgecolor="#334155", linewidth=0.7, zorder=4,
    )

    ax_d.axvspan(0.78, 1.28, color="#E6F4F1", alpha=0.38, zorder=1)
    n_one_char = int(df["primary_resp_chars_median"].eq(1).sum())
    ax_d.text(1.01, 0.28, f"1-char\nmedian\n(n = {n_one_char})", fontsize=6.0, fontweight="bold",
              color=PALETTE["teal"], ha="center", va="center", linespacing=1.1, zorder=5)

    d_lookup = {
        r["model_short"]: (
            r["primary_resp_chars_median"] * x_mult_d.get(r["model_short"], 1.0),
            r["primary_gen_median_s"],
            r["all6_no_valid_choice_pct"],
        )
        for _, r in df.iterrows()
    }
    ann_d = [
        ("InternLM2.5-7B-Chat", (1.70, 0.056), "left", "InternLM2.5-7B "),
        ("InternLM2.5-20B-Chat", (1.70, 0.105), "left", "InternLM2.5-20B "),
        ("Qwen2.5-7B-Instruct", (1.70, 0.038), "left", "Qwen2.5-7B "),
        ("DeepSeek-LLM-7B-Chat", (12.0, 0.112), "center", "DeepSeek-7B\n"),
        ("XVERSE-13B-Chat", (5.2, 0.455), "right", "XVERSE-13B\n"),
        ("Yi-1.5-9B-Chat", (17.5, 0.56), "right", "Yi-1.5-9B\n"),
        ("Granite-3.0-8B-Instruct", (3.6, 0.245), "right", "Granite-3.0\n"),
    ]
    for m, (tx, ty), ha, lbl in ann_d:
        px, py, invalid_pct = d_lookup[m]
        ax_d.annotate(
            f"{lbl}({invalid_pct:.2f}%)", xy=(px, py), xytext=(tx, ty),
            fontsize=5.9,
            fontweight="bold" if m in ("InternLM2.5-7B-Chat", "InternLM2.5-20B-Chat", "XVERSE-13B-Chat") else "normal",
            color=PALETTE["crimson"] if m == "XVERSE-13B-Chat" else PALETTE["dark_text"],
            ha=ha, va="center", linespacing=1.08,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55, shrinkA=1.2, shrinkB=3.0),
            zorder=6,
        )

    ax_d.text(
        0.035, 0.96,
        f"Spearman ρ = {rho_len_lat:+.3f}\n(P = {p_len_lat:.2g})",
        transform=ax_d.transAxes, fontsize=6.2, fontweight="bold", color=PALETTE["dark_text"],
        va="top", ha="left",
        zorder=6,
    )

    ax_d.set_xlim(0.72, 42.0)
    ax_d.set_ylim(0.030, 0.92)
    ax_d.set_xticks([1, 2, 5, 10, 28])
    ax_d.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(["1", "2", "5", "10", "28"]))
    ax_d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_d.set_yticks([0.04, 0.08, 0.15, 0.30, 0.60])
    ax_d.yaxis.set_major_formatter(mpl.ticker.FixedFormatter(["0.04", "0.08", "0.15", "0.30", "0.60"]))
    ax_d.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_d.set_xlabel("Median Output Length (characters, log scale)", fontsize=7.4)
    ax_d.set_ylabel("Primary 799 Median Latency (s, log)", fontsize=7.4)
    ax_d.set_title("Primary Output Length and Generation Time", fontsize=8.0, pad=7, loc="left")

    cax_d = fig.add_axes([0.925, 0.112, 0.015, 0.312])
    cb_d = fig.colorbar(sc_d, cax=cax_d, ticks=[0, 1, 5, 15, 32])
    cb_d.set_label("All-6 No-Valid-Choice (%)", fontsize=6.8, fontweight="bold")
    cb_d.ax.tick_params(labelsize=6.2)
    cb_d.outline.set_linewidth(0.6)
    add_panel_label(ax_d, "D", x=-0.16, y=1.04)

    return save_publication_figure(fig, "Figure_3_Scaling_Paradox_and_Pareto", dpi=300)

def make_figure_4(data):
    df_f = data["forest"].copy()

    stratum_order_map = [
        ("All 6 Banks Pooled (n=11,450)", "All-6 Pooled (n = 11,450)"),
        ("General TCM (n=5,782)", "General TCM (n = 5,782)"),
        ("Pooled 4 Western Oncology Banks (n=4,869)", "Pooled Western-4 (n = 4,869)"),
        ("Primary Integrative Oncology (n=799)", "Primary 799 (n = 799)"),
        ("Primary: TCM Syndrome & Principles (n=103)", "TCM Syndrome & Principles (n = 103)"),
    ]
    comp_specs = [
        ("InternLM2.5-20B vs 7B", "Within-Family: Inverse Scaling", PALETTE["crimson"]),
        ("Qwen2.5-14B vs 7B", "Within-Family: Positive Scaling", PALETTE["teal"]),
        ("Baichuan2-13B vs 7B", "Within-Family: Legacy 2023", PALETTE["amber"]),
        ("Qwen2.5-14B vs InternLM2.5-20B", "Top-3 Pair", PALETTE["purple"]),
        ("InternLM2.5-7B vs Qwen2.5-14B", "7B vs 14B Cross-Scale", PALETTE["navy"]),
    ]

    fig = plt.figure(figsize=(7.48, 8.70))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.78, 1.0], hspace=0.27)

    ax_a = fig.add_subplot(gs[0])

    rows = []
    for ordinal, (comparison, subtitle, hdr_col) in enumerate(comp_specs, start=1):
        rows.append({"type": "header", "text": f"{ordinal}. {comparison}  ({subtitle})", "color": hdr_col})
        sub_g = df_f[df_f["comparison"] == comparison].set_index("stratum_label")
        for csv_lbl, disp_lbl in stratum_order_map:
            r = sub_g.loc[csv_lbl]
            use_boot = pd.notna(r["chapter_boot_ci_low_pp"]) and pd.notna(r["chapter_boot_ci_high_pp"])
            rows.append({
                "type": "data",
                "label": disp_lbl,
                "diff": paired_difference_pp(r),
                "lo": float(r["chapter_boot_ci_low_pp"] if use_boot else r["wald_ci_low_pp"]),
                "hi": float(r["chapter_boot_ci_high_pp"] if use_boot else r["wald_ci_high_pp"]),
                "only_a": int(r["only_A_correct"]),
                "only_b": int(r["only_B_correct"]),
                "p_exact": float(r["mcnemar_exact_p"]),
            })

    n_rows = len(rows)
    y_coords = np.arange(n_rows)

    x_min, x_max = -18.5, 24.0
    ax_a.axvline(0.0, color="#475569", linestyle="--", lw=0.95, zorder=1)
    ax_a.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)

    ax_a.text(
        x_max + 7.2, -1.25, "Diff (pp)",
        fontsize=6.6, fontweight="bold", color=PALETTE["dark_text"],
        ha="right", va="center", clip_on=False,
    )
    ax_a.text(
        x_max + 8.6, -1.25, "[Only A / Only B]",
        fontsize=6.6, fontweight="bold", color=PALETTE["dark_text"],
        ha="left", va="center", clip_on=False,
    )
    ax_a.text(
        -0.8, -1.25, "← Favors Model B",
        fontsize=6.45, fontweight="bold", color=PALETTE["crimson"], ha="right", va="center", clip_on=False,
    )
    ax_a.text(
        +0.8, -1.25, "Favors Model A →",
        fontsize=6.45, fontweight="bold", color=PALETTE["teal"], ha="left", va="center", clip_on=False,
    )

    y_tick_pos = []
    y_tick_lbl = []
    for y, item in zip(y_coords, rows):
        if item["type"] == "header":
            ax_a.axhspan(y - 0.45, y + 0.45, color="#F1F5F9", zorder=2)
            ax_a.plot([x_min, x_max], [y - 0.45, y - 0.45], color="#CBD5E1", lw=0.5, zorder=2.5)
            ax_a.text(
                x_min + 0.45, y, item["text"],
                fontsize=6.5, fontweight="bold", color=item["color"],
                ha="left", va="center", zorder=5,
            )
        else:
            y_tick_pos.append(y)
            y_tick_lbl.append(item["label"])
            d = item["diff"]
            lo = item["lo"]
            hi = item["hi"]
            p = item["p_exact"]
            stars = fmt_sig(p)

            if p < 0.05 and d > 0:
                col = PALETTE["teal"]
                mfc = col
            elif p < 0.05 and d < 0:
                col = PALETTE["crimson"]
                mfc = col
            else:
                col = PALETTE["slate"]
                mfc = "white"

            if item["label"].startswith("All-6"):
                ax_a.axhspan(y - 0.45, y + 0.45, color="#FAFBFD", zorder=0)

            ax_a.plot([lo, hi], [y, y], color=col, lw=1.25, zorder=2)
            ax_a.plot([lo, lo], [y - 0.16, y + 0.16], color=col, lw=0.8, zorder=2)
            ax_a.plot([hi, hi], [y - 0.16, y + 0.16], color=col, lw=0.8, zorder=2)
            ax_a.scatter(d, y, s=22, facecolor=mfc, edgecolor=col, linewidth=1.1, zorder=3)

            sign = "+" if d > 0 else ("−" if d < 0 else "")
            d_str = f"{sign}{abs(d):.2f}{stars}"
            cnt_str = f"[{item['only_a']:,} / {item['only_b']:,}]"
            txt_col = col if p < 0.05 else PALETTE["dark_text"]
            txt_wt = "bold" if p < 0.05 else "normal"
            ax_a.text(
                x_max + 7.2, y, d_str,
                fontsize=6.25, fontweight=txt_wt, color=txt_col,
                ha="right", va="center", clip_on=False,
            )
            ax_a.text(
                x_max + 8.6, y, cnt_str,
                fontsize=6.25, fontweight=txt_wt, color=txt_col,
                ha="left", va="center", clip_on=False,
            )

    ax_a.set_yticks(y_tick_pos)
    ax_a.set_yticklabels(y_tick_lbl, fontsize=6.15)
    ax_a.set_ylim(n_rows - 0.3, -1.8)
    ax_a.set_xlim(x_min, x_max)
    ax_a.set_xticks([-15, -10, -5, 0, 5, 10, 15, 20])
    ax_a.set_xlabel("Paired Accuracy Difference: Model A − Model B (percentage points, 95% CI)", fontsize=7.3)

    leg_f = [
        Line2D([0], [0], marker="o", color=PALETTE["teal"], markerfacecolor=PALETTE["teal"], markersize=4.4, lw=1.2, label="Sig. A > B (P < 0.05)"),
        Line2D([0], [0], marker="o", color=PALETTE["crimson"], markerfacecolor=PALETTE["crimson"], markersize=4.4, lw=1.2, label="Sig. A < B (P < 0.05)"),
        Line2D([0], [0], marker="o", color=PALETTE["slate"], markerfacecolor="white", markersize=4.4, lw=1.2, label="NS (P ≥ 0.05)"),
    ]
    ax_a.legend(
        handles=leg_f, loc="lower left", bbox_to_anchor=(-0.44, 1.012),
        ncol=3, fontsize=6.25, handletextpad=0.32, columnspacing=0.85,
    )
    ax_a.text(
        1.52, 1.022, "Unadjusted exact McNemar: *P<0.05, **P<0.01, ***P<0.001",
        transform=ax_a.transAxes, fontsize=5.95, color=PALETTE["muted_text"], ha="right", va="bottom",
    )
    add_panel_label(ax_a, "A", x=-0.52, y=1.055)

    pos_a = ax_a.get_position()
    ax_a.set_position([0.32, pos_a.y0, 0.42, pos_a.height])

    ax_b = fig.add_subplot(gs[1])
    pos_b = ax_b.get_position()
    ax_b.set_position([0.32, pos_b.y0, 0.42, pos_b.height])

    sub_eq = df_f[df_f["comparison"] == "Qwen2.5-14B vs InternLM2.5-20B"].set_index("stratum_label")
    spotlight_strata = [
        ("Primary Integrative Oncology (n=799)", "Primary 799 (n = 799)"),
        ("Primary: TCM Syndrome & Principles (n=103)", "TCM Syndrome & Principles (n = 103)"),
        ("General TCM (n=5,782)", "General TCM (n = 5,782)"),
        ("Pooled 4 Western Oncology Banks (n=4,869)", "Pooled Western-4 (n = 4,869)"),
    ]

    yb = np.arange(len(spotlight_strata))
    ax_b.axvline(0.0, color="#334155", lw=1.0, zorder=3)
    ax_b.grid(axis="x", linestyle="--", alpha=0.55, zorder=0)

    for idx, (csv_lbl, disp_lbl) in enumerate(spotlight_strata):
        r = sub_eq.loc[csv_lbl]
        n_tot = int(r["n"])
        oa = int(r["only_A_correct"])
        ob = int(r["only_B_correct"])
        pa = 100.0 * oa / n_tot
        pb = 100.0 * ob / n_tot
        p_val = float(r["mcnemar_exact_p"])
        diff_pp = paired_difference_pp(r)

        if idx in (0, 1, 2):
            ax_b.axhspan(idx - 0.42, idx + 0.42, color="#F8FAFC", zorder=0)

        ax_b.barh(idx, -pa, height=0.58, color=PALETTE["teal"], edgecolor="white", lw=0.6, zorder=2)
        ax_b.barh(idx, pb, height=0.58, color=PALETTE["coral"], edgecolor="white", lw=0.6, zorder=2)

        if pa > 0:
            ax_b.text(-pa - 0.55, idx, f"{pa:.1f}% ({oa})", ha="right", va="center",
                      fontsize=6.0, fontweight="bold", color=PALETTE["teal"])
        else:
            ax_b.text(-0.55, idx, "0.0% (0)", ha="right", va="center",
                      fontsize=6.0, color=PALETTE["muted_text"])

        ax_b.text(pb + 0.55, idx, f"{pb:.1f}% ({ob})", ha="left", va="center",
                  fontsize=6.0, fontweight="bold", color=PALETTE["coral"])

        if p_val < 0.001:
            p_str = "P < 0.001***"
        elif p_val < 0.01:
            p_str = f"P = {p_val:.4f}**"
        elif p_val < 0.05:
            p_str = f"P = {p_val:.3f}*"
        else:
            p_str = f"P = {p_val:.4f}"

        if idx == 0:
            summary_txt = f"{oa} vs {ob} ({pa + pb:.2f}% disc.), {p_str}"
            sum_col = PALETTE["purple"] if p_val >= 0.05 else PALETTE["dark_text"]
        elif oa == ob:
            summary_txt = f"Tie ({pa + pb:.2f}% disc.), {p_str}"
            sum_col = PALETTE["purple"]
        elif diff_pp < 0:
            summary_txt = f"InternLM +{abs(diff_pp):.1f} pp, {p_str}"
            sum_col = PALETTE["coral"] if p_val < 0.05 else PALETTE["muted_text"]
        else:
            summary_txt = f"Qwen +{diff_pp:.1f} pp, {p_str}"
            sum_col = PALETTE["teal"] if p_val < 0.05 else PALETTE["muted_text"]

        ax_b.text(
            20.6, idx, summary_txt,
            ha="left", va="center", fontsize=6.05,
            fontweight="bold" if (p_val < 0.05 or idx == 0) else "normal",
            color=sum_col, clip_on=False,
        )

    panel_b_labels = [s[1] for s in spotlight_strata]
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(panel_b_labels, fontsize=6.45)
    ax_b.set_ylim(len(spotlight_strata) - 0.45, -0.70)
    ax_b.set_xlim(-19.8, 19.8)
    ax_b.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax_b.set_xticklabels(["15%", "10%", "5%", "0%", "5%", "10%", "15%"], fontsize=6.6)
    ax_b.set_xlabel("Discordant Items Correct by One Model Only (% of stratum items)", fontsize=7.3)
    primary_tie = sub_eq.loc["Primary Integrative Oncology (n=799)"]
    n_primary = int(primary_tie["n"])
    a_primary = int(primary_tie["a_correct"])
    b_primary = int(primary_tie["b_correct"])
    only_a_primary = int(primary_tie["only_A_correct"])
    only_b_primary = int(primary_tie["only_B_correct"])
    discordant_primary = only_a_primary + only_b_primary
    both_correct_primary = a_primary - only_a_primary
    both_wrong_primary = n_primary - a_primary - only_b_primary
    p_primary = float(primary_tie["mcnemar_exact_p"])
    ax_b.set_title(
        f"Item-Level Heterogeneity: Qwen2.5-14B ({a_primary}/{n_primary}, "
        f"{100.0 * a_primary / n_primary:.2f}%) vs InternLM2.5-20B "
        f"({b_primary}/{n_primary}, {100.0 * b_primary / n_primary:.2f}%)\n"
        f"Discordant {discordant_primary}/{n_primary} "
        f"({100.0 * discordant_primary / n_primary:.2f}%); both correct "
        f"{both_correct_primary}; both wrong {both_wrong_primary}; "
        f"exact McNemar P = {p_primary:.3f}",
        fontsize=7.2, pad=10, loc="left", x=-0.26,
    )

    ax_b.text(-9.6, -0.82, "← Only Qwen2.5-14B Correct", fontsize=6.4, fontweight="bold",
              color=PALETTE["teal"], ha="center", va="center", clip_on=False)
    ax_b.text(9.6, -0.82, "Only InternLM2.5-20B Correct →", fontsize=6.4, fontweight="bold",
              color=PALETTE["coral"], ha="center", va="center", clip_on=False)
    ax_b.text(20.6, -0.82, "Net Shift & Exact McNemar", fontsize=6.3, fontweight="bold",
              color=PALETTE["dark_text"], ha="left", va="center", clip_on=False)

    add_panel_label(ax_b, "B", x=-0.52, y=1.14)

    return save_publication_figure(fig, "Figure_4_Paired_Divergence_Forest", dpi=300)

def main():
    font_used = apply_style()
    print(f"Using font: {font_used}")
    data = load_verified_data()

    for name, fn in [
        ("Figure 2", make_figure_2),
        ("Figure 3", make_figure_3),
        ("Figure 4", make_figure_4),
    ]:
        out = fn(data)
        print(f"{name}: {os.path.basename(out['png'])}, TIFF, PDF | pixels={out['size_px']}")

if __name__ == "__main__":
    main()
