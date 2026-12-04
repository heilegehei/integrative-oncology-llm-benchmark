import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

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
    parse_rho_p,
    paired_difference_pp,
    short_model_name,
    save_frontiers_figure,
)

def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.1f}e{exp}"
    if p < 0.001:
        return f"{p:.4f}"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}" if p >= 0.05 else f"{p:.3f}"

def make_figure_5():
    df = pd.read_csv(os.path.join(DATA_DIR, "table_stratification_20models.csv"))

    def get_row(dim, stratum):
        sub = df[(df["dimension"] == dim) & (df["stratum"] == stratum)]
        assert len(sub) == 1, f"Expected 1 row for ({dim}, {stratum}), got {len(sub)}"
        return sub.iloc[0]

    paired_specs = [
        ("Overall\nPrimary", ("Question_Type", "Single-response"), ("Question_Type", "Multiple-response")),
        ("TCM\nContent", ("Content_x_QType", "中医 | Single-response"), ("Content_x_QType", "中医 | Multiple-response")),
        ("Western\nMedicine", ("Content_x_QType", "西医 | Single-response"), ("Content_x_QType", "西医 | Multiple-response")),
        ("Integrative\nTCM–WM", ("Content_x_QType", "中西医结合 | Single-response"), ("Content_x_QType", "中西医结合 | Multiple-response")),
        ("TCM Formulas &\nMat. Med.", ("Domain_Task_Pharmacology", "Pharmacology_Audited: TCM Formulas & Materia Medica [方剂中药] (Single)"),
         ("Domain_Task_Pharmacology", "Pharmacology_Audited: TCM Formulas & Materia Medica [方剂中药] (Multi)")),
        ("Audited West.\nOnc. Pharma.", ("Domain_Task_Pharmacology", "Pharmacology_Audited: Western Oncology Pharmacotherapy (Single)"),
         ("Domain_Task_Pharmacology", "Pharmacology_Audited: Western Oncology Pharmacotherapy (Multi)")),
    ]
    nondrug_row = get_row(
        "Domain_Task_Pharmacology",
        "Pharmacology_Audited: Western Non-Drug Therapy [Surgery/RT/Other] (All)",
    )

    task_en_map = {
        "治则治法": "TCM Therapeutic Principles",
        "预后随访": "Prognosis & Follow-up",
        "辨证": "TCM Syndrome Differentiation",
        "方剂中药": "TCM Formulas & Materia Medica",
        "诊断检查": "Diagnosis & Workup",
        "预防筛查": "Prevention & Screening",
        "毒性及支持照护": "Toxicity & Supportive Care",
        "医学人文及管理": "Humanities & Management",
        "基础理论": "Basic Theory",
        "病因病机": "Etiology & Pathogenesis",
        "其他": "Other Clinical Topics",
        "分期分型": "Staging & Classification",
        "治疗选择": "Treatment Selection",
        "治疗实施": "Treatment Delivery",
        "针灸推拿": "Acupuncture & Tuina",
    }
    task_df = df[df["dimension"] == "Primary_Task"].copy()
    task_df["label_en"] = task_df["stratum"].map(task_en_map)
    assert task_df["label_en"].isna().sum() == 0, "Unmapped Primary_Task label!"
    task_df = task_df.sort_values("all20_acc_pct", ascending=False).reset_index(drop=True)

    overall_row = get_row("Overall", "Primary Integrative Oncology (All)")

    fig = plt.figure(figsize=(7.45, 8.35))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.38], hspace=0.40)

    axA = fig.add_subplot(gs[0])
    x_positions = np.array([0.0, 1.38, 2.55, 3.72, 5.10, 6.27, 7.36])
    bar_w = 0.38

    sc_all20, mc_all20, sc_top3, mc_top3 = [], [], [], []
    x_labels = []
    for label, sc_key, mc_key in paired_specs:
        r_sc = get_row(*sc_key)
        r_mc = get_row(*mc_key)
        sc_all20.append(float(r_sc["all20_acc_pct"]))
        mc_all20.append(float(r_mc["all20_acc_pct"]))
        sc_top3.append(float(r_sc["top3_acc_pct"]))
        mc_top3.append(float(r_mc["top3_acc_pct"]))
        x_labels.append(f"{label}\n(n={int(r_sc['n_items'])} / {int(r_mc['n_items'])})")

    x_labels.append(f"Non-Drug West.\nAll formats\n(n={int(nondrug_row['n_items'])})")

    axA.axvspan(-0.58, 0.58, color="#F1F5F9", alpha=0.55, zorder=0)
    axA.axvspan(0.80, 4.30, color="#F8FAFC", alpha=0.70, zorder=0)
    axA.axvspan(4.52, 7.86, color="#F1F5F9", alpha=0.55, zorder=0)

    axA.axvline(0.69, color="#CBD5E1", lw=0.8, ls="--", zorder=1)
    axA.axvline(4.41, color="#CBD5E1", lw=0.8, ls="--", zorder=1)

    x_pair = x_positions[:6]
    axA.bar(
        x_pair - bar_w / 2 - 0.02, sc_all20, width=bar_w,
        color=PALETTE["navy"], edgecolor="white", linewidth=0.6, zorder=3,
    )
    axA.bar(
        x_pair + bar_w / 2 + 0.02, mc_all20, width=bar_w,
        color=PALETTE["coral"], edgecolor="white", linewidth=0.6, zorder=3,
    )

    nd_x = x_positions[6]
    nd_all20 = float(nondrug_row["all20_acc_pct"])
    nd_top3 = float(nondrug_row["top3_acc_pct"])
    axA.bar(
        nd_x, nd_all20, width=bar_w * 1.15,
        color=PALETTE["purple"], edgecolor="white", linewidth=0.6, zorder=3,
    )

    for i in range(6):
        x_sc = x_pair[i] - bar_w / 2 - 0.02
        x_mc = x_pair[i] + bar_w / 2 + 0.02
        axA.plot([x_sc, x_sc], [sc_all20[i], sc_top3[i]], color=PALETTE["teal"], lw=1.15, zorder=4)
        axA.plot([x_mc, x_mc], [mc_all20[i], mc_top3[i]], color=PALETTE["crimson"], lw=1.15, zorder=4)
        axA.scatter(
            x_sc, sc_top3[i], marker="D", s=36,
            facecolor=PALETTE["teal"], edgecolor="white", linewidth=0.7, zorder=5,
        )
        axA.scatter(
            x_mc, mc_top3[i], marker="D", s=36,
            facecolor=PALETTE["amber"], edgecolor=PALETTE["dark_text"], linewidth=0.6, zorder=5,
        )
        axA.text(
            x_sc, sc_all20[i] - 4.5, f"{sc_all20[i]:.1f}",
            ha="center", va="top", fontsize=6.4, fontweight="bold", color="white", zorder=6,
        )
        axA.text(
            x_mc, mc_all20[i] - 3.3, f"{mc_all20[i]:.1f}",
            ha="center", va="top", fontsize=6.3, fontweight="bold", color="white", zorder=6,
        )
        axA.text(
            x_sc, sc_top3[i] + 2.4, f"{sc_top3[i]:.1f}",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["teal"], zorder=6,
        )
        axA.text(
            x_mc, mc_top3[i] + 2.4, f"{mc_top3[i]:.1f}",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["crimson"], zorder=6,
        )

    axA.plot([nd_x, nd_x], [nd_all20, nd_top3], color=PALETTE["purple"], lw=1.15, zorder=4)
    axA.scatter(
        nd_x, nd_top3, marker="D", s=36,
        facecolor=PALETTE["teal"], edgecolor="white", linewidth=0.7, zorder=5,
    )
    axA.text(
        nd_x, nd_all20 - 4.5, f"{nd_all20:.1f}",
        ha="center", va="top", fontsize=6.4, fontweight="bold", color="white", zorder=6,
    )
    axA.text(
        nd_x, nd_top3 + 2.4, f"{nd_top3:.1f}",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["teal"], zorder=6,
    )

    axA.text(0.0, 103.5, "Overall", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["slate"])
    axA.text(2.55, 103.5, "Medical Content Domain", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["slate"])
    axA.text(6.18, 103.5, "Audited Pharmacology & Therapy Subsets", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["slate"])

    axA.set_xticks(x_positions)
    axA.set_xticklabels(x_labels, fontsize=6.9)
    axA.set_ylabel("Accuracy (%)")
    axA.set_ylim(0, 108)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.set_xlim(-0.62, 7.90)
    axA.yaxis.grid(True, linestyle="-", alpha=0.7, zorder=0)
    axA.set_axisbelow(True)

    legend_handles_A = [
        mpatches.Patch(facecolor=PALETTE["navy"], label="All-20: Single-Response"),
        mpatches.Patch(facecolor=PALETTE["coral"], label="All-20: Multiple-Response"),
        mpatches.Patch(facecolor=PALETTE["purple"], label="All-20: Non-Drug (pooled)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["teal"],
               markeredgecolor="white", markersize=6.2, label="Top-3: Single / All"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["amber"],
               markeredgecolor=PALETTE["dark_text"], markersize=5.8, label="Top-3: Multiple-Response"),
    ]
    axA.legend(
        handles=legend_handles_A, loc="upper center", bbox_to_anchor=(0.50, 1.17),
        ncol=5, frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=0.95, handletextpad=0.4,
    )

    axB = fig.add_subplot(gs[1])
    y_pos = np.arange(len(task_df))[::-1]

    for idx, y in enumerate(y_pos):
        if idx % 2 == 0:
            axB.axhspan(y - 0.48, y + 0.48, color="#F8FAFC", zorder=0)

    ov_all20 = float(overall_row["all20_acc_pct"])
    ov_top3 = float(overall_row["top3_acc_pct"])
    axB.axvline(ov_all20, color=PALETTE["navy"], lw=0.9, ls=":", alpha=0.60, zorder=1)
    axB.axvline(ov_top3, color=PALETTE["teal"], lw=0.9, ls=":", alpha=0.60, zorder=1)

    for idx, row in task_df.iterrows():
        y = y_pos[idx]
        r17 = float(row["rem17_acc_pct"])
        a20 = float(row["all20_acc_pct"])
        t3 = float(row["top3_acc_pct"])

        axB.plot([r17, t3], [y, y], color="#94A3B8", lw=1.8, solid_capstyle="round", zorder=2)
        axB.plot([a20, t3], [y, y], color=PALETTE["teal"], lw=1.8, alpha=0.45, solid_capstyle="round", zorder=2)

        axB.scatter(r17, y, s=28, color=PALETTE["slate"], edgecolor="white", linewidth=0.5, zorder=4)
        axB.scatter(a20, y, s=30, marker="s", color=PALETTE["navy"], edgecolor="white", linewidth=0.5, zorder=5)
        axB.scatter(t3, y, s=38, marker="D", color=PALETTE["teal"], edgecolor="white", linewidth=0.6, zorder=6)

        axB.text(r17 - 1.6, y, f"{r17:.1f}%", ha="right", va="center", fontsize=6.2, color=PALETTE["slate"])
        axB.text(t3 + 1.6, y, f"{t3:.1f}%", ha="left", va="center", fontsize=6.4, fontweight="bold", color=PALETTE["teal"])
        axB.text(105.8, y, f"{a20:.1f}%", ha="right", va="center", fontsize=6.4, fontweight="bold", color=PALETTE["navy"])

    axB.text(ov_all20 - 1.1, 0.0, f"Overall All-20\n({ov_all20:.1f}%)", ha="right", va="center",
             fontsize=6.3, fontweight="bold", color=PALETTE["navy"], zorder=7)
    axB.text(ov_top3 + 1.1, 0.0, f"Overall Top-3\n({ov_top3:.1f}%)", ha="left", va="center",
             fontsize=6.3, fontweight="bold", color=PALETTE["teal"], zorder=7)

    axB.text(105.8, len(task_df) - 0.25, "All-20", ha="right", va="bottom",
             fontsize=6.8, fontweight="bold", color=PALETTE["navy"])

    y_labels_B = [f"{r['label_en']} (n={int(r['n_items'])})" for _, r in task_df.iterrows()]
    axB.set_yticks(y_pos)
    axB.set_yticklabels(y_labels_B, fontsize=7.0)
    axB.set_xlabel("Accuracy Across the 15 Primary Clinical Tasks (%)")
    axB.set_xlim(-4, 108)
    axB.set_xticks([0, 20, 40, 60, 80, 100])
    axB.set_ylim(-0.78, len(task_df) - 0.22)
    axB.xaxis.grid(True, linestyle="-", alpha=0.6, zorder=0)
    axB.set_axisbelow(True)

    legend_handles_B = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["slate"],
               markeredgecolor="white", markersize=5.8, label="Remaining 17 Models"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=5.6, label="All 20 Models"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["teal"],
               markeredgecolor="white", markersize=6.0, label="Top-3 Models"),
    ]
    axB.legend(
        handles=legend_handles_B, loc="upper center", bbox_to_anchor=(0.48, 1.11),
        ncol=3, frameon=False, fontsize=6.9, handletextpad=0.4, columnspacing=1.3,
    )

    fig.subplots_adjust(left=0.28, right=0.97, top=0.92, bottom=0.06)
    posA = axA.get_position()
    axA.set_position([0.095, posA.y0, 0.875, posA.height])

    fig.text(0.015, posA.y1 + 0.048, "(A)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    posB = axB.get_position()
    fig.text(0.015, posB.y1 + 0.022, "(B)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])

    return save_frontiers_figure(fig, "Figure_5_Domain_Task_Format_Stratification", dpi=300)

def make_figure_6():
    ms_df = pd.read_csv(os.path.join(DATA_DIR, "table_multiselect_options_20models.csv"))
    mc_df = pd.read_csv(os.path.join(DATA_DIR, "table_per_model_mc_errors.csv"))
    six_orig = pd.read_csv(os.path.join(DATA_DIR, "table_20models_six_banks.csv"))[["model_short", "origin_group"]]
    mc_df = mc_df.merge(six_orig, on="model_short", how="left")
    assert mc_df["origin_group"].isna().sum() == 0, "Missing origin_group after merge!"

    k_df = ms_df[ms_df["section"] == "By_Ref_Option_Count"].copy()
    k_df["k"] = k_df["mean_ref_options"].astype(int)
    k_df = k_df.sort_values("k").reset_index(drop=True)

    ov_row = ms_df[ms_df["section"] == "Overall"].iloc[0]
    tier_rows = ms_df[ms_df["section"] == "Tier"].set_index("group")
    top3_row = tier_rows.loc["Top-3 models (InternLM2.5-7B, Qwen2.5-14B, InternLM2.5-20B)"]
    rem17_row = tier_rows.loc["Remaining 17 models"]

    ov_mean_sel = float(ov_row["mean_selected_options_valid"])
    top3_mean_sel = float(top3_row["mean_selected_options_valid"])
    rem17_mean_sel = float(rem17_row["mean_selected_options_valid"])

    n_items = int(ov_row["n_items"])
    n_valid = int(ov_row["n_valid_responses"])
    n_select_all_correct = int(mc_df["select_all_baseline_count"].iloc[0])
    select_all_pct = 100.0 * n_select_all_correct / n_items

    fig = plt.figure(figsize=(7.45, 8.65))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.04, 1.36], hspace=0.31)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[0.96, 1.22], wspace=0.28)

    gs_A = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[0], height_ratios=[1.65, 0.95], hspace=0.14)
    axA1 = fig.add_subplot(gs_A[0])
    axA2 = fig.add_subplot(gs_A[1], sharex=axA1)

    ks = k_df["k"].values
    sel_all20 = k_df["mean_selected_options_valid"].values
    acc_by_k = k_df["exact_match_pct"].values
    n_by_k = k_df["n_items"].values

    k_line = np.linspace(1.75, 5.25, 50)
    axA1.plot(k_line, k_line, ls="--", lw=1.0, color=PALETTE["slate"], label="Ideal (y = k)", zorder=1)
    axA1.fill_between(ks, sel_all20, ks, where=(sel_all20 >= ks), interpolate=True,
                      color=PALETTE["coral"], alpha=0.18, zorder=1)
    axA1.fill_between(ks, sel_all20, ks, where=(sel_all20 <= ks), interpolate=True,
                      color=PALETTE["navy"], alpha=0.13, zorder=1)

    axA1.plot(ks, sel_all20, color=PALETTE["navy"], lw=1.9, marker="o", markersize=5.2,
              markerfacecolor=PALETTE["navy"], markeredgecolor="white", markeredgewidth=0.6,
              label=f"All-20 Mean Selected ({ov_mean_sel:.2f})", zorder=4)

    offsets_A1 = [
        (0.00, +0.22, "center", "bottom"),
        (-0.08, -0.26, "center", "top"),
        (+0.18, -0.26, "left", "top"),
        (-0.04, -0.26, "center", "top"),
    ]
    for k_val, s_val, (dx, dy, ha, va) in zip(ks, sel_all20, offsets_A1):
        delta = s_val - k_val
        sign = "+" if delta > 0 else "−"
        col = PALETTE["coral"] if delta > 0 else PALETTE["navy"]
        axA1.text(
            k_val + dx, s_val + dy, f"{s_val:.2f}\n({sign}{abs(delta):.2f})",
            ha=ha, va=va, fontsize=5.8, fontweight="bold", color=col, linespacing=0.95, zorder=6,
        )

    mean_ref_k = float(ov_row["mean_ref_options"])
    axA1.axvline(mean_ref_k, color="#94A3B8", lw=0.8, ls=":", zorder=1)
    axA1.scatter(mean_ref_k - 0.08, top3_mean_sel, marker="D", s=34,
                 color=PALETTE["teal"], edgecolor="white", lw=0.55, zorder=6,
                 label=f"Top-3 (mean {top3_mean_sel:.2f})")
    axA1.scatter(mean_ref_k + 0.08, rem17_mean_sel, marker="s", s=30,
                 color=PALETTE["amber"], edgecolor=PALETTE["dark_text"], lw=0.45, zorder=5,
                 label=f"Remaining-17 (mean {rem17_mean_sel:.2f})")

    axA1.text(mean_ref_k + 0.08, 5.10, f"{n_items} items\nMean k={mean_ref_k:.2f}", ha="left", va="top",
              fontsize=5.8, fontweight="bold", color=PALETTE["slate"])

    axA1.set_ylabel(f"Mean Selected Options\n({n_valid:,} valid responses)")
    axA1.set_ylim(1.65, 5.28)
    axA1.set_yticks([2, 3, 4, 5])
    axA1.set_xlim(1.55, 5.45)
    axA1.yaxis.grid(True, alpha=0.6, zorder=0)
    plt.setp(axA1.get_xticklabels(), visible=False)
    axA1.tick_params(axis="x", length=0)
    axA1.legend(loc="upper left", fontsize=5.7, frameon=False,
                handlelength=1.25, labelspacing=0.26, borderpad=0.2)

    axA2.bar(ks, acc_by_k, width=0.52, color=PALETTE["teal"], edgecolor="white", lw=0.6, zorder=3)
    axA2.axhline(select_all_pct, color=PALETTE["crimson"], lw=1.15, ls="--", zorder=4)
    axA2.text(5.38, select_all_pct + 1.4, f"Overall select-all ({n_select_all_correct}/{n_items}, {select_all_pct:.2f}%)",
              ha="right", va="bottom", fontsize=5.7, fontweight="bold", color=PALETTE["crimson"])

    for k_val, a_val in zip(ks, acc_by_k):
        axA2.text(k_val, a_val - 2.2 if a_val > 16 else a_val + 1.4, f"{a_val:.1f}%",
                  ha="center", va="top" if a_val > 16 else "bottom",
                  fontsize=6.0, fontweight="bold",
                  color="white" if a_val > 16 else PALETTE["dark_text"], zorder=5)

    axA2.set_xticks(ks)
    axA2.set_xticklabels([f"k={k}\n(n={n})" for k, n in zip(ks, n_by_k)], fontsize=6.4)
    axA2.set_xlabel("Reference Correct Options (k)")
    axA2.set_ylabel("Exact Match\n(%)")
    axA2.set_ylim(0, 36.5)
    axA2.set_yticks([0, 15, 30])
    axA2.yaxis.grid(True, alpha=0.6, zorder=0)

    axB = fig.add_subplot(gs_top[1])

    diag = np.linspace(10, 52, 50)
    axB.plot(diag, diag, ls="--", lw=0.9, color=PALETTE["slate"], alpha=0.7, zorder=1)
    axB.text(50.5, 52.0, "Omit = Comm", fontsize=5.8, color=PALETTE["slate"],
             ha="right", va="bottom", rotation=36)

    top_highlight = set(mc_df.loc[mc_df["rank_primary"] <= 3, "model_short"])
    for _, r in mc_df.iterrows():
        orig = r["origin_group"]
        col = ORIGIN_COLORS[orig]
        mk = ORIGIN_MARKERS[orig]
        is_top = r["model_short"] in top_highlight
        axB.scatter(
            r["omission_rate_pct"], r["commission_rate_pct"],
            s=46 if is_top else 28,
            marker=mk, facecolor=col,
            edgecolor=PALETTE["dark_text"] if is_top else "white",
            linewidth=0.85 if is_top else 0.55,
            zorder=5 if is_top else 4,
        )

    label_targets_B = {
        "Qwen2.5-7B-Instruct":      (30.2, 24.4, "left", "center", True),
        "InternLM2.5-20B-Chat":     (30.2, 20.0, "left", "center", True),
        "InternLM2.5-7B-Chat":      (30.2, 15.6, "left", "center", True),
        "Qwen2.5-14B-Instruct":     (30.2, 11.2, "left", "center", True),
        "MOSS-moon-003-sft":        (16.6, 71.1, "left", "center", False),
        "BatGPT-15B-sirius":        (23.5, 55.2, "left", "bottom", False),
        "360Zhinao-7B-Chat-4K":     (10.0, 51.0, "left", "bottom", True),
        "Llama-3.1-8B-Instruct":    (26.5, 49.0, "left", "bottom", True),
        "Phi-3-medium-4k-instruct": (35.0, 45.8, "left", "bottom", False),
        "Sailor2-20B-Chat":         (10.0, 38.0, "left", "bottom", True),
        "GLM-4-9B-Chat":            (10.0, 27.6, "left", "bottom", True),
        "Baichuan2-13B-Chat":       (24.5, 41.4, "left", "center", False),
        "Hunyuan-7B-Instruct-0124": (29.8, 37.8, "left", "center", True),
        "DeepSeek-LLM-7B-Chat":     (46.8, 39.2, "center", "bottom", True),
        "Granite-3.0-8B-Instruct":  (46.2, 27.8, "center", "top", True),
        "Baichuan2-7B-Chat":        (50.8, 18.8, "right", "bottom", True),
    }

    mc_idx = mc_df.set_index("model_short")
    for m_full, (tx, ty, ha, va, arrow) in label_targets_B.items():
        r = mc_idx.loc[m_full]
        x0, y0 = float(r["omission_rate_pct"]), float(r["commission_rate_pct"])
        short_lbl = short_model_name(m_full)
        is_top = m_full in top_highlight
        if arrow:
            axB.annotate(
                short_lbl, xy=(x0, y0), xytext=(tx, ty),
                fontsize=5.55 if not is_top else 5.8,
                fontweight="bold" if is_top else "normal",
                color=PALETTE["dark_text"], ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=0, shrinkB=2.8),
                zorder=7,
            )
        else:
            axB.text(
                tx, ty, short_lbl,
                fontsize=5.55 if not is_top else 5.8,
                fontweight="bold" if is_top else "normal",
                color=PALETTE["dark_text"], ha=ha, va=va, zorder=7,
            )

    axB.set_xlabel("Opportunity-Standardized Omission Rate (%)")
    axB.set_ylabel("Opportunity-Standardized\nCommission Rate (%)")
    axB.set_xlim(9.2, 52.5)
    axB.set_ylim(8.2, 76.0)
    axB.grid(True, alpha=0.6, zorder=0)
    axB.set_title(
        f"Pooled commission: Top-3 {top3_row['commission_rate_pct']:.2f}% · "
        f"Remaining-17 {rem17_row['commission_rate_pct']:.2f}%",
        loc="left", fontsize=6.5,
    )

    n_cn = int((mc_df["origin_group"] == "Chinese-centric").sum())
    n_sea = int((mc_df["origin_group"] == "SEA/Multilingual (Qwen2.5-derived)").sum())
    n_intl = int((mc_df["origin_group"] == "International").sum())
    legend_handles_B = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=5.5, label=f"Chinese-centric (n={n_cn})"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["teal"],
               markeredgecolor="white", markersize=5.0, label=f"SEA/Qwen-derived (n={n_sea})"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["coral"],
               markeredgecolor="white", markersize=5.2, label=f"International (n={n_intl})"),
    ]
    axB.legend(handles=legend_handles_B, loc="upper right", fontsize=6.0, frameon=False,
               handletextpad=0.35, labelspacing=0.28)

    axC = fig.add_subplot(gs_outer[1])
    mc_sorted = mc_df.sort_values(
        ["exact_match_pct", "tax_omission_only"], ascending=[False, False]
    ).reset_index(drop=True)

    y_c = np.arange(len(mc_sorted))[::-1]
    p_exact = mc_sorted["tax_correct"].values / n_items * 100.0
    p_omit = mc_sorted["tax_omission_only"].values / n_items * 100.0
    p_comm = mc_sorted["tax_commission_only"].values / n_items * 100.0
    p_both = mc_sorted["tax_both_omit_comm"].values / n_items * 100.0
    p_unp = mc_sorted["tax_unparsed"].values / n_items * 100.0

    bar_h = 0.72
    axC.barh(y_c, p_exact, height=bar_h, color=PALETTE["teal"], edgecolor="white", lw=0.35, label="Exact Match")
    left2 = p_exact
    axC.barh(y_c, p_omit, left=left2, height=bar_h, color=PALETTE["navy"], edgecolor="white", lw=0.35, label="Omission-only")
    left3 = left2 + p_omit
    axC.barh(y_c, p_comm, left=left3, height=bar_h, color=PALETTE["amber"], edgecolor="white", lw=0.35, label="Commission-only")
    left4 = left3 + p_comm
    axC.barh(y_c, p_both, left=left4, height=bar_h, color=PALETTE["coral"], edgecolor="white", lw=0.35, label="Both Omission & Commission")
    left5 = left4 + p_both
    axC.barh(y_c, p_unp, left=left5, height=bar_h, color=PALETTE["slate"], edgecolor="white", lw=0.35, label="Unparsed")

    axC.axvline(select_all_pct, color=PALETTE["crimson"], lw=1.45, ls="--", zorder=5)
    axC.text(
        select_all_pct + 0.9, len(mc_sorted) - 0.15,
        f"Overall select-all ({n_select_all_correct}/{n_items}, {select_all_pct:.2f}%)",
        ha="left", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["crimson"],
    )

    for i, r in mc_sorted.iterrows():
        y = y_c[i]
        em = float(r["exact_match_pct"])
        raw_p = float(r["mcnemar_exact_p_vs_select_all"])
        holm_p = float(r["mcnemar_holm20_p_vs_select_all"])
        diff = float(r["diff_vs_select_all_pp"])

        sig = ""
        txt_col = PALETTE["dark_text"]
        if diff > 0 and raw_p < 0.05:
            sig = "†"
            txt_col = PALETTE["teal"]
        elif diff < 0 and holm_p < 0.05:
            sig = "*"
            txt_col = PALETTE["crimson"]

        axC.text(101.2, y, f"{em:.1f}%{sig}", ha="left", va="center",
                 fontsize=6.4, fontweight="bold" if sig else "normal", color=txt_col)

        if p_unp[i] >= 15.0:
            axC.text(left5[i] + p_unp[i] / 2.0, y, f"{p_unp[i]:.1f}% unparsed",
                     ha="center", va="center", fontsize=5.8, fontweight="bold", color="white")

    axC.text(101.2, len(mc_sorted) - 0.15, "Exact", ha="left", va="bottom",
             fontsize=6.6, fontweight="bold", color=PALETTE["dark_text"])

    axC.set_yticks(y_c)
    axC.set_yticklabels([short_model_name(m) for m in mc_sorted["model_short"]], fontsize=6.8)
    axC.tick_params(axis="y", pad=4)
    axC.set_xlabel("Proportion of 193 Multi-Response Items (%)")
    axC.set_xlim(0, 100)
    axC.set_ylim(-0.65, len(mc_sorted) - 0.15)
    axC.set_xticks([0, 20, 40, 60, 80, 100])

    axC.legend(
        loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=5, frameon=False,
        fontsize=6.4, handlelength=1.1, columnspacing=0.95, handletextpad=0.35,
    )
    axC.text(
        1.0, -0.155,
        "† Raw McNemar P < 0.05 above select-all baseline;  * Holm–Bonferroni (20 tests) P < 0.05 below baseline.",
        transform=axC.transAxes, ha="right", va="top", fontsize=6.1, color=PALETTE["muted_text"],
    )

    fig.subplots_adjust(left=0.17, right=0.91, top=0.95, bottom=0.07)
    posA1 = axA1.get_position()
    posA2 = axA2.get_position()
    posB = axB.get_position()
    axA1.set_position([0.11, posA1.y0, 0.32, posA1.height])
    axA2.set_position([0.11, posA2.y0, 0.32, posA2.height])
    axB.set_position([0.54, posB.y0, 0.43, posB.height])

    fig.text(0.015, posA1.y1 + 0.016, "(A)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    fig.text(0.455, posB.y1 + 0.016, "(B)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    posC = axC.get_position()
    fig.text(0.015, posC.y1 + 0.032, "(C)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])

    return save_frontiers_figure(fig, "Figure_6_MultiResponse_Omission_Commission", dpi=300)

def make_figure_7():
    cmb_df = pd.read_csv(os.path.join(DATA_DIR, "table_cmb_leakage_20models.csv"))
    cmb_pair = pd.read_csv(os.path.join(DATA_DIR, "table_cmb_paired_tests.csv"))
    int_df = pd.read_csv(os.path.join(DATA_DIR, "table_internal_dedup_20models.csv"))
    pre_pair = pd.read_csv(os.path.join(DATA_DIR, "table_all_paired_forest.csv"))
    six_orig = pd.read_csv(os.path.join(DATA_DIR, "table_20models_six_banks.csv"))[["model_short", "origin_group"]]
    uc_df = pd.read_csv(os.path.join(DATA_DIR, "table_unified_20model_correlations.csv")).set_index("Benchmark")

    fig = plt.figure(figsize=(7.45, 8.55))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.96, 1.47], hspace=0.35)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.0, 1.15], wspace=0.45)

    axA = fig.add_subplot(gs_top[0])
    all6_cmb = cmb_df[cmb_df["scope"] == "All 6 Banks Pooled"].copy().reset_index(drop=True)
    all6_cmb = all6_cmb.merge(six_orig, on="model_short", how="left")
    assert all6_cmb["origin_group"].isna().sum() == 0, "Missing origin_group after merge!"
    all6_int = int_df[int_df["scope"] == "All 6 Banks Pooled"].copy().reset_index(drop=True)

    rho_cmb = float(all6_cmb["scope_spearman_rho"].iloc[0])
    rho_int = float(all6_int["scope_spearman_rho"].iloc[0])
    mean_delta = float(all6_cmb["delta_acc_pp"].mean())
    min_delta = float(all6_cmb["delta_acc_pp"].min())
    max_delta = float(all6_cmb["delta_acc_pp"].max())
    rho_post_yr, p_post_yr = parse_rho_p(uc_df.loc["All 6 Banks Post-CMB (10,038)", "Rho_Year_All20"])

    axA.plot([18, 82], [18, 82], ls="--", lw=0.95, color=PALETTE["slate"], alpha=0.75, zorder=1)

    for _, r in all6_cmb.iterrows():
        orig = r["origin_group"]
        col = ORIGIN_COLORS[orig]
        mk = ORIGIN_MARKERS[orig]
        is_top1 = r["model_short"] == "InternLM2.5-7B-Chat"
        axA.scatter(
            r["pre_acc_pct"], r["post_acc_pct"],
            s=46 if is_top1 else 28,
            marker=mk, facecolor=col,
            edgecolor=PALETTE["dark_text"] if is_top1 else "white",
            linewidth=0.85 if is_top1 else 0.5,
            zorder=5 if is_top1 else 4,
        )

    idx_cmb = all6_cmb.set_index("model_short")
    ann_targets_A = {
        "InternLM2.5-7B-Chat":   (77.5, 81.2, "right", "center"),
        "InternLM2.5-20B-Chat":  (82.2, 56.5, "right", "center"),
        "Qwen2.5-14B-Instruct":  (82.2, 49.5, "right", "center"),
        "Qwen2.5-7B-Instruct":   (82.2, 42.5, "right", "center"),
        "MOSS-moon-003-sft":     (33.0, 21.8, "left",  "center"),
    }
    for m_full, (tx, ty, ha, va) in ann_targets_A.items():
        r = idx_cmb.loc[m_full]
        x0, y0 = float(r["pre_acc_pct"]), float(r["post_acc_pct"])
        lbl = short_model_name(m_full)
        if m_full == "InternLM2.5-7B-Chat":
            lbl += " (#1)"
        axA.annotate(
            lbl, xy=(x0, y0), xytext=(tx, ty),
            fontsize=5.75, fontweight="bold" if m_full == "InternLM2.5-7B-Chat" else "normal",
            color=PALETTE["dark_text"], ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=0, shrinkB=2.8),
            zorder=7,
        )

    stats_txt = (
        f"CMB dedup (N=10,038):\n"
        f"  Spearman ρ = {rho_cmb:.4f}\n"
        f"  Mean Δ = {mean_delta:+.2f} pp\n"
        f"  Range [{min_delta:+.2f}, {max_delta:+.2f}]\n"
        f"Post-CMB Year ρ = {rho_post_yr:+.3f} (P = {p_post_yr:.4f})\n"
        f"Internal dedup (N=11,028):\n"
        f"  Spearman ρ = {rho_int:.4f}"
    )
    axA.text(
        0.03, 0.97, stats_txt, transform=axA.transAxes, ha="left", va="top",
        fontsize=5.8, color=PALETTE["dark_text"], linespacing=1.22,
        zorder=8,
    )

    axA.set_xlabel("Pre-Dedup All-6 Accuracy (%, N=11,452)")
    axA.set_ylabel("Post-CMB-Dedup All-6\nAccuracy (%, N=10,038)")
    axA.set_xlim(18, 83)
    axA.set_ylim(18, 83)
    axA.set_xticks([20, 35, 50, 65, 80])
    axA.set_yticks([20, 35, 50, 65, 80])
    axA.grid(True, alpha=0.6, zorder=0)

    n_cn = int((all6_cmb["origin_group"] == "Chinese-centric").sum())
    n_sea = int((all6_cmb["origin_group"] == "SEA/Multilingual (Qwen2.5-derived)").sum())
    n_intl = int((all6_cmb["origin_group"] == "International").sum())
    leg_A = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=5.2, label=f"CN-{n_cn}"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["teal"],
               markeredgecolor="white", markersize=4.7, label=f"SEA-{n_sea}"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["coral"],
               markeredgecolor="white", markersize=5.0, label=f"Intl-{n_intl}"),
    ]
    axA.legend(handles=leg_A, loc="lower right", fontsize=6.0, frameon=False,
               handletextpad=0.3, labelspacing=0.26)

    axB = fig.add_subplot(gs_top[1])
    bank_specs = [
        ("Primary Integrative Oncology", "Primary Integrative Onc."),
        ("Huaxi Lung Cancer", "Huaxi Lung Cancer"),
        ("Radiation Oncology", "Radiation Oncology"),
        ("2023 Clinical Oncology", "2023 Clinical Oncology"),
        ("General TCM", "General TCM"),
        ("2019 Oncology & Radiotherapy", "2019 Oncology & RT"),
        ("All 6 Banks Pooled", "All 6 Banks Pooled"),
    ]

    b_labels, clean_pcts, ov_pcts, pre_ns, ov_ns = [], [], [], [], []
    for scope_key, disp in bank_specs:
        r = cmb_df[cmb_df["scope"] == scope_key].iloc[0]
        pre_n = int(r["pre_N"])
        ov_n = int(r["removed_overlap"])
        post_n = int(r["post_N"])
        b_labels.append(disp)
        clean_pcts.append(post_n / pre_n * 100.0)
        ov_pcts.append(ov_n / pre_n * 100.0)
        pre_ns.append(pre_n)
        ov_ns.append(ov_n)

    y_b = np.array([6.2, 5.2, 4.2, 3.2, 2.2, 1.2, 0.0])
    axB.barh(y_b, clean_pcts, height=0.64, color=PALETTE["teal"], edgecolor="white", lw=0.5, label="Clean Non-Overlapping")
    axB.barh(y_b, ov_pcts, left=clean_pcts, height=0.64, color=PALETTE["coral"], edgecolor="white", lw=0.5, label="CMB Overlap Excluded")
    axB.axhline(0.60, color="#94A3B8", lw=0.75, ls="--", zorder=2)

    for i in range(len(b_labels)):
        y = y_b[i]
        clean_n = pre_ns[i] - ov_ns[i]
        if clean_pcts[i] >= 40:
            axB.text(clean_pcts[i] / 2.0, y, f"{clean_n:,}", ha="center", va="center",
                     fontsize=6.1, fontweight="bold", color="white")
        ov_str = f"{ov_ns[i]:,}/{pre_ns[i]:,} ({ov_pcts[i]:.1f}%)"
        axB.text(102.0, y, ov_str, ha="left", va="center",
                 fontsize=6.0, fontweight="bold" if ov_pcts[i] >= 9.0 else "normal",
                 color=PALETTE["coral"] if ov_pcts[i] >= 9.0 else PALETTE["slate"])

    axB.text(102.0, 6.72, "Excluded / Pre (%)", ha="left", va="bottom",
             fontsize=6.0, fontweight="bold", color=PALETTE["dark_text"])

    axB.set_yticks(y_b)
    axB.set_yticklabels(b_labels, fontsize=6.6)
    axB.get_yticklabels()[-1].set_fontweight("bold")
    axB.set_xlabel("Share of Bank Items (%)")
    axB.set_xlim(0, 100)
    axB.set_ylim(-0.55, 6.85)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.legend(loc="upper center", bbox_to_anchor=(0.45, 1.15), ncol=2, frameon=False,
               fontsize=6.2, handlelength=1.1, columnspacing=0.9)

    axC = fig.add_subplot(gs_outer[1])

    headline_pairs = [
        ("InternLM2.5-20B vs 7B", "InternLM2.5-20B vs 7B\n(Inverse scaling)"),
        ("Qwen2.5-14B vs 7B", "Qwen2.5-14B vs 7B\n(Modest scaling)"),
        ("Baichuan2-13B vs 7B", "Baichuan2-13B vs 7B\n(Strong scaling)"),
        ("InternLM2.5-7B vs Qwen2.5-14B", "InternLM2.5-7B vs\nQwen2.5-14B (Top-3)"),
        ("Qwen2.5-14B vs InternLM2.5-20B", "Qwen2.5-14B vs\nInternLM2.5-20B (Top-3)"),
    ]

    strata_defs = [
        ("All-6 Pre-Dedup (11,452)", "pre", "All 6 Banks Pooled (n=11,452)", "o", PALETTE["navy"], PALETTE["navy"]),
        ("All-6 Post-CMB (10,038)", "post", "All 6 Non-Overlapping (10,038)", "^", "white", PALETTE["navy"]),
        ("General TCM Post-CMB (5,229)", "post", "General TCM Non-Overlapping (5,229)", "D", PALETTE["teal"], PALETTE["teal"]),
        ("Western-4 Post-CMB (4,008)", "post", "Pooled 4 Western Non-Overlapping (4,008)", "s", PALETTE["coral"], PALETTE["coral"]),
    ]

    axC.axvline(0.0, color=PALETTE["dark_text"], lw=0.95, ls="--", alpha=0.7, zorder=1)

    group_step = 4.9
    y_centers = []
    all_ys = []

    for g_idx, (pair_key, pair_label) in enumerate(headline_pairs):
        y_top = (len(headline_pairs) - 1 - g_idx) * group_step + 3.0
        ys_group = [y_top - s_idx * 0.92 for s_idx in range(4)]
        y_mid = np.mean(ys_group)
        y_centers.append((y_mid, pair_label))

        if g_idx % 2 == 0:
            axC.axhspan(min(ys_group) - 0.48, max(ys_group) + 0.48, color="#F8FAFC", zorder=0)
        if g_idx > 0:
            axC.axhline(max(ys_group) + 0.56, color="#E2E8F0", lw=0.7, zorder=1)

        for s_idx, (s_disp, src, scope_str, mk, mfc, mec) in enumerate(strata_defs):
            y = ys_group[s_idx]
            all_ys.append(y)
            if src == "pre":
                row = pre_pair[(pre_pair["comparison"] == pair_key) & (pre_pair["stratum_label"] == scope_str)].iloc[0]
            else:
                row = cmb_pair[(cmb_pair["comparison"] == pair_key) & (cmb_pair["scope"] == scope_str)].iloc[0]

            diff = paired_difference_pp(row)
            lo = float(row["wald_ci_low_pp"])
            hi = float(row["wald_ci_high_pp"])
            pval = float(row["mcnemar_exact_p"])

            axC.plot([lo, hi], [y, y], color=mec, lw=1.35, solid_capstyle="round", zorder=3)
            axC.scatter(diff, y, s=30 if mk != "^" else 34, marker=mk,
                        facecolor=mfc, edgecolor=mec, linewidth=1.1, zorder=4)

            p_str = fmt_p(pval)
            sig_star = "*" if pval < 0.05 else ""
            d_sign = "+" if diff > 0 else ("−" if diff < 0 else "")
            lo_sign = "+" if lo > 0 else ("−" if lo < 0 else "")
            hi_sign = "+" if hi > 0 else ("−" if hi < 0 else "")
            row_wt = "bold" if s_idx in (0, 1) else "normal"
            axC.text(
                7.75, y, f"{d_sign}{abs(diff):.2f}",
                ha="right", va="center", fontsize=6.2,
                fontweight=row_wt, color=PALETTE["dark_text"],
            )
            axC.text(
                8.00, y, f"[{lo_sign}{abs(lo):.2f}, {hi_sign}{abs(hi):.2f}]",
                ha="left", va="center", fontsize=6.2,
                fontweight=row_wt, color=PALETTE["dark_text"],
            )
            axC.text(
                11.55, y, f"P={p_str}{sig_star}",
                ha="left", va="center", fontsize=6.2,
                fontweight="bold" if pval < 0.05 else "normal",
                color=PALETTE["crimson"] if pval < 0.05 else PALETTE["muted_text"],
            )

    y_hdr = max(all_ys) + 0.72
    axC.text(7.75, y_hdr, "Δ pp", ha="right", va="bottom",
             fontsize=6.5, fontweight="bold", color=PALETTE["dark_text"])
    axC.text(8.00, y_hdr, "[95% Wald CI]", ha="left", va="bottom",
             fontsize=6.5, fontweight="bold", color=PALETTE["dark_text"])
    axC.text(11.55, y_hdr, "Raw exact P", ha="left", va="bottom",
             fontsize=6.5, fontweight="bold", color=PALETTE["dark_text"])
    axC.text(-0.25, y_hdr, "← Favors Model B", ha="right", va="bottom", fontsize=6.4, color=PALETTE["slate"])
    axC.text(0.25, y_hdr, "Favors Model A →", ha="left", va="bottom", fontsize=6.4, color=PALETTE["slate"])

    axC.set_yticks([yc for yc, _ in y_centers])
    axC.set_yticklabels([lbl for _, lbl in y_centers], fontsize=6.8, fontweight="bold")
    axC.set_xlabel("Paired Accuracy Difference, Model A − Model B (percentage points)")
    axC.set_xlim(-5.2, 13.9)
    axC.set_xticks([-4, -2, 0, 2, 4, 6])
    axC.set_ylim(min(all_ys) - 0.7, y_hdr + 0.3)
    axC.xaxis.grid(True, alpha=0.55, zorder=0)

    axC.add_patch(mpatches.Rectangle((6.25, min(all_ys) - 0.7), 7.5, y_hdr + 1.2,
                                     facecolor="white", edgecolor="none", zorder=2))

    leg_C = [
        Line2D([0], [0], marker=mk, color=mec, lw=1.2, markerfacecolor=mfc,
               markeredgecolor=mec, markersize=5.5, label=s_disp)
        for s_disp, _, _, mk, mfc, mec in strata_defs
    ]
    axC.legend(
        handles=leg_C, loc="upper center", bbox_to_anchor=(0.45, 1.13),
        ncol=2, frameon=False, fontsize=6.3, columnspacing=1.4, handletextpad=0.45,
    )

    fig.subplots_adjust(left=0.20, right=0.97, top=0.95, bottom=0.06)
    posA = axA.get_position()
    posB = axB.get_position()
    axA.set_position([0.105, posA.y0, 0.305, posA.height])
    axB.set_position([0.585, posB.y0, 0.275, posB.height])

    fig.text(0.015, posA.y1 + 0.018, "(A)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    fig.text(0.440, posB.y1 + 0.018, "(B)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    posC = axC.get_position()
    fig.text(0.015, posC.y1 + 0.036, "(C)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])

    return save_frontiers_figure(fig, "Figure_7_CMB_Leakage_and_Internal_Dedup", dpi=300)

def make_figure_8():
    ce_df = pd.read_csv(os.path.join(DATA_DIR, "table_consensus_errors_20models.csv"))
    cases_df = pd.read_csv(os.path.join(DATA_DIR, "table_curated_10_pharmacology_cases.csv"))

    fig = plt.figure(figsize=(7.45, 8.65))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.88, 1.52], hspace=0.35)

    axA = fig.add_subplot(gs_outer[0])

    x_w = ce_df["n_models_wrong_out_of_20"].values
    sc_cnt = ce_df["single_choice_608"].values
    mc_cnt = ce_df["multiple_choice_193"].values
    tot_cnt = ce_df["all_primary_801"].values

    axA.axvspan(17.5, 20.55, color="#FEE2E2", alpha=0.55, zorder=0)
    axA.axvline(17.5, color=PALETTE["crimson"], lw=0.85, ls="--", alpha=0.75, zorder=1)

    axA.bar(x_w, sc_cnt, width=0.76, color=PALETTE["navy"], edgecolor="white", lw=0.45,
            label="Single-Response (n=608)", zorder=3)
    axA.bar(x_w, mc_cnt, bottom=sc_cnt, width=0.76, color=PALETTE["coral"], edgecolor="white", lw=0.45,
            label="Multiple-Response (n=193)", zorder=3)

    for xi, tot in zip(x_w, tot_cnt):
        axA.text(xi, tot + 1.1, str(int(tot)), ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold" if xi in (0, 18, 19, 20) else "normal",
                 color=PALETTE["crimson"] if xi >= 18 else PALETTE["dark_text"])

    n_primary = int(ce_df["all_primary_801"].sum())
    zero_wrong = ce_df.loc[ce_df["n_models_wrong_out_of_20"] == 0].iloc[0]
    n_zero_wrong = int(zero_wrong["all_primary_801"])
    zero_wrong_single = int(zero_wrong["single_choice_608"])
    pct_zero = 100.0 * n_zero_wrong / n_primary
    ge18 = ce_df[ce_df["n_models_wrong_out_of_20"] >= 18]
    n_ge18 = int(ge18["all_primary_801"].sum())
    n_ge18_mc = int(ge18["multiple_choice_193"].sum())
    n_ge18_sc = int(ge18["single_choice_608"].sum())
    row20 = ce_df[ce_df["n_models_wrong_out_of_20"] == 20].iloc[0]
    n_20 = int(row20["all_primary_801"])
    n_20_mc = int(row20["multiple_choice_193"])
    n_20_sc = int(row20["single_choice_608"])

    axA.annotate(
        f"{n_zero_wrong} items ({pct_zero:.1f}%): All 20/20 correct\n({zero_wrong_single} single-response)",
        xy=(0.0, n_zero_wrong + 4.2), xytext=(1.3, 74.0),
        fontsize=6.5, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85, connectionstyle="arc3,rad=0.24"),
        zorder=7,
    )

    axA.annotate(
        f"{n_ge18} items ({n_ge18/n_primary*100:.1f}%): ≥18/20 wrong\n({n_ge18_mc} MC, {n_ge18_sc} SC)",
        xy=(18.5, 39.5), xytext=(12.0, 72.0),
        fontsize=6.5, fontweight="bold", color=PALETTE["crimson"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.85, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    axA.annotate(
        f"{n_20} items: All 20/20 wrong\n({n_20_mc} MC, {n_20_sc} SC)",
        xy=(20.0, n_20 + 4.2), xytext=(15.0, 50.0),
        fontsize=6.3, fontweight="bold", color=PALETTE["dark_text"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=0.85, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    axA.set_xlabel("Number of Models Answering Incorrectly (out of 20)")
    axA.set_ylabel("Number of Primary\nItems (n=801)")
    axA.set_xticks(range(0, 21))
    axA.set_xlim(-0.75, 20.75)
    axA.set_ylim(0, 82)
    axA.set_yticks([0, 20, 40, 60, 80])
    axA.yaxis.grid(True, alpha=0.6, zorder=0)
    axA.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=6.9)

    gs_B = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[0.80, 1.20], wspace=0.14)
    axB1 = fig.add_subplot(gs_B[0])
    axB2 = fig.add_subplot(gs_B[1], sharey=axB1)

    case_meta = {
        "LXY-10-017": ("Hyperuricemia: daily urine output", "Ref: ≥3,000 mL/day → Distr.: ≥2,000 mL/day"),
        "LXY-06-012": ("Non-first-line chemo tumor", "Ref: NPC → Distr.: Chronic leukemia"),
        "LXY-06-009": ("Intra-arterial chemo non-indication", "Ref: Lung Ca → Distr.: Brain tumor"),
        "LXY-09-015": ("Hairy cell leukemia therapy", "Ref: Interferon → Distr.: Rituximab"),
        "LXY-11-006": ("WHO Step-1 cancer pain adjuvant", "Ref: Antidepressants → Distr.: Weak opioids"),
        "LXY-30-027": ("CML mass + Gexia Zhuyu add-on", "Ref: Qingdai–Xionghuang → Distr.: Sanleng/Ezhu"),
        "LXY-11-016": ("Esophageal Ca phlegm–qi obstruction", "Ref: Haizao Yuhu → Distr.: Erchen"),
        "LXY-22-027": ("Colon Ca spleen-deficiency damp", "Ref: Shenling Baizhu → Distr.: +Sishen combo"),
        "LXY-28-012": ("Ovarian Ca damp-heat pattern", "Ref: Simiao Pill → Distr.: Gexia Zhuyu"),
        "LXY-24-022": ("Bladder Ca liver–kidney yin def.", "Ref: Liuwei Dihuang → Distr.: Zhibai Dihuang"),
    }

    west_df = cases_df[cases_df["domain_group"] == "Western Oncology Pharmacotherapy"].reset_index(drop=True)
    tcm_df = cases_df[cases_df["domain_group"] == "TCM Formulas & Materia Medica"].reset_index(drop=True)
    ordered_df = pd.concat([west_df, tcm_df], ignore_index=True)

    y_cases = np.array([10.4, 9.4, 8.4, 7.4, 6.4, 4.4, 3.4, 2.4, 1.4, 0.4])

    for ax in (axB1, axB2):
        ax.axhspan(5.9, 10.95, color="#F5F3FF", alpha=0.45, zorder=0)
        ax.axhspan(-0.15, 4.95, color="#F0FDFA", alpha=0.55, zorder=0)
        ax.axhline(5.42, color="#CBD5E1", lw=0.85, ls="--", zorder=1)
        ax.spines["left"].set_visible(False)
        ax.plot([0, 0], [5.9, 10.95], color="#334155", lw=0.75, zorder=2)
        ax.plot([0, 0], [-0.15, 4.95], color="#334155", lw=0.75, zorder=2)

    y_tick_labels = []
    for idx, r in ordered_df.iterrows():
        y = y_cases[idx]
        cid = r["id"]
        is_west = (r["domain_group"] == "Western Oncology Pharmacotherapy")
        n_wrong = int(r["n_models_wrong"])
        n_valid = int(r["n_valid_errors"])
        n_top = int(r["top_distractor_count"])
        share = 100.0 * n_top / n_valid

        topic_en, pair_en = case_meta[cid]
        y_tick_labels.append(f"{cid}: {topic_en}\n{pair_en}")

        col_left = PALETTE["purple"] if is_west else PALETTE["teal"]
        axB1.barh(y, n_wrong, height=0.58, color=col_left, edgecolor="white", lw=0.5, zorder=3)
        axB1.text(n_wrong + 0.55, y, f"{n_wrong}/20", ha="left", va="center",
                  fontsize=6.3, fontweight="bold", color=col_left)

        col_right = PALETTE["coral"] if is_west else PALETTE["amber"]
        edge_right = PALETTE["crimson"] if is_west else "#B45309"
        axB2.plot([0, share], [y, y], color=col_right, lw=2.3, solid_capstyle="round", zorder=3)
        axB2.scatter(share, y, s=42, color=col_right, edgecolor=edge_right, lw=0.9, zorder=4)
        axB2.text(share + 5.0, y, f"{share:.1f}% ({n_top}/{n_valid})", ha="left", va="center",
                  fontsize=6.2, fontweight="bold", color=PALETTE["dark_text"])

    axB1.set_yticks(y_cases)
    axB1.set_yticklabels(y_tick_labels, fontsize=6.15, linespacing=1.18)
    axB1.set_xlabel("Models Incorrect (/20)")
    axB1.set_xlim(0, 25.0)
    axB1.set_xticks([0, 5, 10, 15, 20])
    axB1.set_ylim(-0.35, 11.75)
    axB1.xaxis.grid(True, alpha=0.55, zorder=0)

    plt.setp(axB2.get_yticklabels(), visible=False)
    axB2.tick_params(axis="y", length=0)
    axB2.set_xlabel("Top Shared Distractor Convergence (% of valid errors)")
    axB2.set_xlim(0, 144)
    axB2.set_xticks([0, 25, 50, 75, 100])
    axB2.axvline(50, color="#CBD5E1", lw=0.75, ls=":", zorder=1)
    axB2.xaxis.grid(True, alpha=0.55, zorder=0)

    fig.subplots_adjust(left=0.41, right=0.97, top=0.93, bottom=0.06)
    posA = axA.get_position()
    axA.set_position([0.10, posA.y0, 0.87, posA.height])

    fig.canvas.draw()
    posB1 = axB1.get_position()
    _, y_west_fig = fig.transFigure.inverted().transform(axB1.transData.transform((0, 11.12)))
    _, y_tcm_fig = fig.transFigure.inverted().transform(axB1.transData.transform((0, 5.02)))
    fig.text(
        posB1.x0 + 0.004, y_west_fig,
        "Western Oncology Pharmacotherapy & Supportive Care (5 cases)",
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["purple"],
    )
    fig.text(
        posB1.x0 + 0.004, y_tcm_fig,
        "TCM Formulas & Materia Medica (5 cases)",
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["teal"],
    )

    fig.text(0.015, posA.y1 + 0.024, "(A)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])
    fig.text(0.015, posB1.y1 + 0.012, "(B)", fontsize=10.5, fontweight="bold", color=PALETTE["dark_text"])

    return save_frontiers_figure(fig, "Figure_8_Consensus_Errors_and_Pharmacology_Traps", dpi=300)

def main():
    chosen_font = apply_style()
    print(f"Using font: {chosen_font}")

    for name, fn in [
        ("Figure_5", make_figure_5),
        ("Figure_6", make_figure_6),
        ("Figure_7", make_figure_7),
        ("Figure_8", make_figure_8),
    ]:
        info = fn()
        print(f"{name}: {os.path.basename(info['png'])} | pixels={info['size_px']}")

if __name__ == "__main__":
    main()
