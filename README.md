# Integrative Oncology Lightweight LLM Benchmark — Public Reproducibility Package

Public reproduction package accompanying our *Frontiers in Pharmacology* Original Research manuscript evaluating 20 lightweight open-weight general-purpose large language models (7B–20B parameters, native BF16 on a single 48 GB GPU) across six Chinese integrative oncology, Traditional Chinese Medicine (TCM), and Western oncology examination banks (11,452 eligible items; 229,040 audited zero-shot responses).

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── prompts/
│   └── zero_shot_prompts.json
├── parsing/
│   └── rule_parser.py
├── data_aggregated/
│   ├── table_20models_six_banks.csv
│   ├── table_cross_bank_concordance.csv
│   ├── table_cross_scale_summary.csv
│   ├── table_unified_20model_correlations.csv
│   ├── table_scaling_within_family.csv
│   ├── table_all_paired_forest.csv
│   ├── table_latency_pareto_20models.csv
│   ├── table_per_model_format_adherence.csv
│   ├── table_stratification_20models.csv
│   ├── audited_western_pharmacotherapy_items.csv
│   ├── table_multiselect_options_20models.csv
│   ├── table_per_model_mc_errors.csv
│   ├── table_cmb_leakage_20models.csv
│   ├── table_cmb_paired_tests.csv
│   ├── table_internal_dedup_20models.csv
│   ├── table_consensus_errors_20models.csv
│   └── table_curated_10_pharmacology_cases.csv
└── figures/
    ├── plot_style.py
    ├── make_figs_2_to_4.py
    └── make_figs_5_to_8.py
```

## Quick Start (Reproduce Figures 2–8)

No GPU, model checkpoints, or copyrighted exam stems are required to verify all aggregated tables and regenerate publication-grade Figures 2–8 (300 DPI RGB PNG/TIFF and vector PDF):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 figures/make_figs_2_to_4.py
python3 figures/make_figs_5_to_8.py
```

Generated figures are saved by default to `reproduced_figures/`. Input and output directories can be overridden via environment variables:

```bash
FIG_DATA_DIR=/path/to/data_aggregated FIG_OUT_DIR=/path/to/output python3 figures/make_figs_2_to_4.py
FIG_DATA_DIR=/path/to/data_aggregated FIG_OUT_DIR=/path/to/output python3 figures/make_figs_5_to_8.py
```

Note: Figure 1 in the manuscript is a conceptual study-design and curation workflow schematic created separately; all data-driven figures (Figures 2–8) are reproduced programmatically by the scripts in `figures/`.

## Package Contents

- **`prompts/zero_shot_prompts.json`**: Decoding protocol parameters (`torch.bfloat16`, `do_sample=false`, `num_beams=1`, `max_new_tokens=24`, zero-shot closed-book without chain-of-thought or retrieval) and the four standardized Chinese instruction prefixes with English translations.
- **`parsing/rule_parser.py`**: Stage 1 deterministic rule-based answer extraction (`extract_group_a` for 5-option banks `A–E`; `extract_group_b` for extended option banks `A–Z`), operating strictly on raw model output and verbatim option mappings without reading reference answers or invoking any LLM.
- **`data_aggregated/`**: All 17 aggregated 20-model evaluation tables underlying Tables 2–7, Supplementary Tables S4–S6, the contamination and deduplication counts in Table 1, and Figures 2–8.
- **`figures/`**: Publication-grade plotting scripts generating Figures 2–8 directly from `data_aggregated/`.

## Data Availability and Copyright Notice

Five of the six evaluated examination banks are derived from copyrighted Chinese medical textbooks and professional examination compilations; therefore, copyrighted item stems, verbatim option texts, and item-level raw model responses cannot be publicly redistributed. The public MTCMB benchmark (General TCM bank) and CMB corpus used for contamination control are cited in the manuscript and accessible from their respective original repositories. Non-copyrighted metadata and internal processing scripts are available from the corresponding author upon reasonable academic request.

## License

Released under the MIT License (see `LICENSE`).
