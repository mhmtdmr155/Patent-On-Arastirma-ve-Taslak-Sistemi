"""
PAT-0710-AI-D01-R01 Academic Chart & Numeric Source Generator.

Reuses `DualCanvas` from `src/ml/plots.py` (Pillow + pure-Python vector SVG, zero new dependencies)
to produce 9 publication-grade charts covering audit diffs, CPC V1-V5 robustness, Top-K real
BM25 coverage, TR/EN paired cross-lingual proxy study, domain results, leave-one-query-out,
latency, and paired bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

from src.ml.plots import (
    C_AMBER,
    C_AXIS,
    C_BLUE,
    C_GREEN,
    C_GRID,
    C_MUTED,
    C_NA,
    C_NAVY,
    C_PANEL,
    C_PURPLE,
    C_RED,
    C_SLATE,
    C_TEAL,
    C_TEXT,
    DualCanvas,
    SHORT_LABELS,
    _draw_grouped_bars,
    _write_csv_json,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
R01_DIR = ROOT_DIR / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01-R01"


def generate_r01_charts(exp_dir: Path = R01_DIR) -> list[dict[str, str]]:
    exp_dir = Path(exp_dir)
    tables_dir = exp_dir / "tables"
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    d01_vs_r01 = json.loads((tables_dir / "d01_vs_r01_comparison.json").read_text(encoding="utf-8"))
    cpc = json.loads((tables_dir / "cpc_robustness_v1_to_v5.json").read_text(encoding="utf-8"))
    topk = json.loads((tables_dir / "gate5_bm25_topk_coverage.json").read_text(encoding="utf-8"))
    tr_en = json.loads((tables_dir / "gate6_tr_en_proxy_study.json").read_text(encoding="utf-8"))
    rob = json.loads((tables_dir / "gate7_robustness_bootstrap_loo.json").read_text(encoding="utf-8"))
    r01_bench = json.loads((tables_dir / "r01_benchmark_all_protocols.json").read_text(encoding="utf-8"))

    outputs: list[dict[str, str]] = []

    def _reg(stem: str, files: dict[str, str]) -> None:
        outputs.append({"figure": stem, **files})

    # 1. D01 vs R01 Audit Comparison (Protocol A OOF vs LODO Strict OOF vs Fold Mean)
    pa_rows = [r for r in d01_vs_r01 if r["protocol"] == "protocol_A" and not r["model"].startswith("baseline_r") and not r["model"].startswith("baseline_m")]
    ls_rows = [r for r in d01_vs_r01 if r["protocol"] == "lodo_strict_family" and not r["model"].startswith("baseline_r") and not r["model"].startswith("baseline_m")]
    cv = DualCanvas()
    cv.header(
        "01. D01 Original vs R01 Corrected — Audit Comparison",
        "Protocol-matched inner CV & strict separation of query_macro_oof vs fold_macro_mean",
    )
    _draw_grouped_bars(
        cv, (44, 134, 786, 896),
        [SHORT_LABELS.get(r["model"], r["model"]) for r in pa_rows],
        [
            ("D01 OOF", [r["d01_oof_ndcg5"] for r in pa_rows], C_SLATE),
            ("R01 OOF", [r["r01_oof_ndcg5"] for r in pa_rows], C_NAVY),
        ],
        y_min=0.0, y_max=1.0, y_title="nDCG@5", panel_title="Protocol A (Query-Aware, Full 13Q OOF)",
    )
    _draw_grouped_bars(
        cv, (814, 134, 1556, 896),
        [SHORT_LABELS.get(r["model"], r["model"]) for r in ls_rows],
        [
            ("D01 OOF", [r["d01_oof_ndcg5"] for r in ls_rows], C_SLATE),
            ("R01 OOF", [r["r01_oof_ndcg5"] for r in ls_rows], C_TEAL),
            ("R01 FoldMean", [r["r01_fold_ndcg5_mean"] for r in ls_rows], C_AMBER),
        ],
        y_min=0.0, y_max=1.0, y_title="nDCG@5", panel_title="LODO Strict (Inner Family-Isolated)",
    )
    _reg("01_d01_vs_r01_audit_comparison", cv.save(fig_dir / "01_d01_vs_r01_audit_comparison"))

    # 2. CPC Ablation V1..V5 across Protocol A, C, and LODO Strict (SEPARATE panels!)
    variants = ["V1_ref_cpc", "V2_train_cpc_val_nocpc", "V3_drop_cpc_7f", "V4_zero_cpc_8f", "V5_prf_catalog_cpc"]
    v_labels = ["V1:Ref", "V2:ValNo", "V3:7F", "V4:Zero8F", "V5:PRF"]
    cv = DualCanvas()
    cv.header(
        "02. Free-Query CPC Robustness (V1–V5) Across 3 Protocols",
        "Separate candidate universes: V5 uses unlabeled SQLite FTS5 PRF only (no relevance labels)",
    )
    for pi, (pname, ptitle, use_oof) in enumerate([
        ("protocol_A", "Protocol A (OOF 13Q)", True),
        ("protocol_C", "Protocol C (2D Holdout, N=28)", False),
        ("lodo_strict_family", "LODO Strict (OOF 13Q)", True),
    ]):
        bx1 = 44 + pi * 512
        bx2 = bx1 + 488
        def _val(v, m):
            d = cpc[pname][v][m]
            src = d["query_macro_oof"] if (use_oof and d.get("query_macro_oof")) else d["fold_macro_mean"]
            return src.get("ndcg@5")
        _draw_grouped_bars(
            cv, (bx1, 134, bx2, 896), v_labels,
            [
                ("BM25", [_val(v, "baseline_bm25") for v in variants], C_SLATE),
                ("LogReg", [_val(v, "logistic_regression") for v in variants], C_NAVY),
                ("SVM-Lin", [_val(v, "svm_linear") for v in variants], C_TEAL),
            ],
            y_min=0.0, y_max=1.0, y_title="nDCG@5", panel_title=ptitle, show_values=False,
        )
    _reg("02_cpc_ablation_v1_to_v5", cv.save(fig_dir / "02_cpc_ablation_v1_to_v5"))

    # 3. Free-query BM25 vs ML (V3 no-CPC & V5 PRF-CPC on Protocol A)
    fq_models = ["baseline_bm25", "logistic_regression", "svm_linear", "random_forest"]
    fq_rows = [
        {
            "model": m,
            "v3_ndcg5": cpc["protocol_A"]["V3_drop_cpc_7f"][m]["query_macro_oof"]["ndcg@5"],
            "v5_ndcg5": cpc["protocol_A"]["V5_prf_catalog_cpc"][m]["query_macro_oof"]["ndcg@5"],
            "v3_auc": cpc["protocol_A"]["V3_drop_cpc_7f"][m]["oof_classification_metrics"]["roc_auc"],
            "v5_auc": cpc["protocol_A"]["V5_prf_catalog_cpc"][m]["oof_classification_metrics"]["roc_auc"],
        }
        for m in fq_models
    ]
    _write_csv_json(tables_dir, "03_bm25_vs_ml_free_query", fq_rows)
    cv = DualCanvas()
    cv.header(
        "03. BM25 vs ML Under Realistic Free-Query Conditions (No User CPC)",
        "Protocol A (13 complete dev queries): V3 (CPC dropped) vs V5 (unlabeled FTS5 PRF CPC)",
    )
    _draw_grouped_bars(
        cv, (44, 134, 786, 896), [SHORT_LABELS[r["model"]] for r in fq_rows],
        [("V3 (No CPC)", [r["v3_ndcg5"] for r in fq_rows], C_BLUE), ("V5 (PRF CPC)", [r["v5_ndcg5"] for r in fq_rows], C_NAVY)],
        y_min=0.0, y_max=1.0, y_title="nDCG@5", panel_title="Graded nDCG@5 (13 Dev Queries)",
    )
    _draw_grouped_bars(
        cv, (814, 134, 1556, 896), [SHORT_LABELS[r["model"]] for r in fq_rows],
        [("V3 (No CPC)", [r["v3_auc"] for r in fq_rows], C_TEAL), ("V5 (PRF CPC)", [r["v5_auc"] for r in fq_rows], C_GREEN)],
        y_min=0.0, y_max=1.0, y_title="ROC-AUC", panel_title="Binary ROC-AUC (N=143)",
    )
    _reg("03_bm25_vs_ml_free_query", cv.save(fig_dir / "03_bm25_vs_ml_free_query"))

    # 4. Top-K Real BM25 Candidate Coverage
    ks = ["top_10", "top_20", "top_50"]
    tk_labels = ["Top-10", "Top-20", "Top-50"]
    cv = DualCanvas()
    cv.header(
        "04. Real BM25 Top-K Candidate Capture & Unjudged Count (13 Dev Queries)",
        "Unjudged candidates are NEVER treated as irrelevant (0); full-corpus recall is unknown",
    )
    _draw_grouped_bars(
        cv, (44, 134, 786, 896), tk_labels,
        [
            ("Known Rel (y>=1)", [topk[k]["known_rel_coverage"] for k in ks], C_NAVY),
            ("Strong Rel (y=2)", [topk[k]["known_c2_coverage"] for k in ks], C_GREEN),
        ],
        y_min=0.0, y_max=1.0, y_title="Capture Ratio", panel_title="Known-Relevant Pool Capture Rate",
    )
    max_unj = max(topk[k]["avg_unjudged_per_query"] for k in ks) * 1.25
    _draw_grouped_bars(
        cv, (814, 134, 1556, 896), tk_labels,
        [("Avg Unjudged/Q", [topk[k]["avg_unjudged_per_query"] for k in ks], C_AMBER)],
        y_min=0.0, y_max=max_unj, y_title="Patents / Query", panel_title="Avg Unjudged Candidates per Query",
        value_fmt="{:.1f}", draw_legend=False,
    )
    _reg("04_topk_candidate_coverage", cv.save(fig_dir / "04_topk_candidate_coverage"))

    # 5. TR/EN Paired Cross-Lingual Proxy Comparison
    modes = ["EN_ORIGINAL", "TR_RAW", "TR_CURRENT_GLOSSARY", "TR_EXTENDED_GLOSSARY_TUNED"]
    m_lbls = ["EN Orig", "TR Raw", "TR Cur(44)", "TR Ext(Tuned)"]
    cv = DualCanvas()
    cv.header(
        "05. TR/EN Paired Cross-Lingual Proxy Study (13 Dev Queries)",
        "CROSS_LINGUAL_PROXY_PAIRED_DEV_QUERIES — TR Ext glossary is dev-tuned & NOT production default",
    )
    _draw_grouped_bars(
        cv, (44, 134, 1556, 896), m_lbls,
        [
            ("EN Overlap@10", [tr_en["by_mode"][m]["avg_top10_overlap_with_en"] for m in modes], C_SLATE),
            ("EN Overlap@20", [tr_en["by_mode"][m]["avg_top20_overlap_with_en"] for m in modes], C_BLUE),
            ("Rel Capture@10", [tr_en["by_mode"][m]["avg_known_rel_capture_top10"] for m in modes], C_TEAL),
            ("Rel Capture@20", [tr_en["by_mode"][m]["avg_known_rel_capture_top20"] for m in modes], C_GREEN),
        ],
        y_min=0.0, y_max=1.0, y_title="Ratio [0, 1]",
    )
    _reg("05_tr_en_paired_comparison", cv.save(fig_dir / "05_tr_en_paired_comparison"))

    # 6. Domain performance R01 (LODO Strict: BM25 vs V1 vs V3 vs V5 LogReg)
    domains = [f"DOMAIN_0{i}" for i in range(1, 8)]
    dom_rows = []
    for d in domains:
        fid = f"LODO_STRICT_{d}"
        def _df(var, m):
            return next(f["ir_metrics"]["ndcg@5"] for f in cpc["lodo_strict_family"][var][m]["folds"] if f["fold_id"] == fid)
        dom_rows.append({
            "domain": d,
            "bm25": _df("V1_ref_cpc", "baseline_bm25"),
            "v1_lr": _df("V1_ref_cpc", "logistic_regression"),
            "v3_lr": _df("V3_drop_cpc_7f", "logistic_regression"),
            "v5_lr": _df("V5_prf_catalog_cpc", "logistic_regression"),
        })
    _write_csv_json(tables_dir, "06_domain_performance_r01", dom_rows)
    cv = DualCanvas()
    cv.header(
        "06. Domain-Level LODO Strict Results (BM25 vs LogReg V1 / V3 / V5)",
        "Cross-domain overlapping patent families dropped from training in every fold",
    )
    _draw_grouped_bars(
        cv, (44, 134, 1556, 896), [d.replace("DOMAIN_", "D") for d in domains],
        [
            ("BM25", [r["bm25"] for r in dom_rows], C_SLATE),
            ("V1 (Ref CPC)", [r["v1_lr"] for r in dom_rows], C_NAVY),
            ("V3 (No CPC)", [r["v3_lr"] for r in dom_rows], C_BLUE),
            ("V5 (PRF CPC)", [r["v5_lr"] for r in dom_rows], C_TEAL),
        ],
        y_min=0.0, y_max=1.0, y_title="nDCG@5", show_values=True,
    )
    _reg("06_domain_performance_r01", cv.save(fig_dir / "06_domain_performance_r01"))

    # 7. Per-Query Delta & Leave-One-Query-Out (V1 LogReg vs BM25)
    bm_pq = r01_bench["protocol_A"]["baseline_bm25"]["oof_ir_evaluation"]["per_query"]
    lr_pq = r01_bench["protocol_A"]["logistic_regression"]["oof_ir_evaluation"]["per_query"]
    qids = sorted(bm_pq.keys())
    deltas = [round(float(lr_pq[q]["ndcg@5"]) - float(bm_pq[q]["ndcg@5"]), 4) for q in qids]
    loo_vals = [round(float(sum(d for j, d in enumerate(deltas) if j != i) / (len(deltas) - 1)), 4) for i in range(len(deltas))]
    _write_csv_json(tables_dir, "07_per_query_error_and_loo", [
        {"query_id": qids[i], "delta_ndcg5": deltas[i], "mean_delta_excl_q": loo_vals[i]} for i in range(len(qids))
    ])
    cv = DualCanvas()
    cv.header(
        "07. Per-Query ΔnDCG@5 and Leave-One-Query-Out Sensitivity (V1 LogReg vs BM25)",
        f"All 13Q mean={sum(deltas)/len(deltas):+.4f} | Excl GMQ-10={rob['gmq10_loo_verification_v1_logreg']:+.4f} (still positive)",
    )
    _draw_grouped_bars(
        cv, (44, 134, 786, 896), [q.replace("GMQ-", "Q") for q in qids],
        [("ΔnDCG@5", deltas, C_NAVY)],
        y_min=-0.2, y_max=0.6, y_title="ML - BM25", panel_title="Per-Query nDCG@5 Delta",
        show_values=False, draw_legend=False,
    )
    _draw_grouped_bars(
        cv, (814, 134, 1556, 896), [q.replace("GMQ-", "-Q") for q in qids],
        [("Mean excl Q", loo_vals, C_TEAL)],
        y_min=0.0, y_max=0.1, y_title="Mean ΔnDCG@5", panel_title="Leave-One-Query-Out Mean Delta",
        show_values=False, draw_legend=False,
    )
    _reg("07_per_query_error_and_loo", cv.save(fig_dir / "07_per_query_error_and_loo"))

    # 8. Runtime & Top-K Latency
    lat_rows = [
        {"label": "BM25 T10", "ms": topk["top_10"]["avg_latency_ms"]},
        {"label": "BM25 T20", "ms": topk["top_20"]["avg_latency_ms"]},
        {"label": "BM25 T50", "ms": topk["top_50"]["avg_latency_ms"]},
        {"label": "TR Raw T20", "ms": tr_en["by_mode"]["TR_RAW"]["avg_latency_ms"]},
        {"label": "TR Cur T20", "ms": tr_en["by_mode"]["TR_CURRENT_GLOSSARY"]["avg_latency_ms"]},
        {"label": "TR Ext T20", "ms": tr_en["by_mode"]["TR_EXTENDED_GLOSSARY_TUNED"]["avg_latency_ms"]},
    ]
    _write_csv_json(tables_dir, "08_runtime_and_topk_latency", lat_rows)
    max_ms = max(r["ms"] for r in lat_rows) * 1.25
    cv = DualCanvas()
    cv.header(
        "08. Retrieval Latency Across Top-K and TR/EN Modes (CPU-Only)",
        "Average query latency in milliseconds across 13 dev queries on GENERAL_V3 (37,506 chunks)",
    )
    _draw_grouped_bars(
        cv, (44, 134, 1556, 896), [r["label"] for r in lat_rows],
        [("Latency (ms)", [r["ms"] for r in lat_rows], C_BLUE)],
        y_min=0.0, y_max=max_ms, y_title="Milliseconds", value_fmt="{:.1f}ms", draw_legend=False,
    )
    _reg("08_runtime_and_topk_latency", cv.save(fig_dir / "08_runtime_and_topk_latency"))

    # 9. Paired Bootstrap 95% Confidence Intervals for ΔnDCG@5
    bs = rob["paired_bootstrap_vs_bm25_ndcg5"]
    bs_keys = list(bs.keys())
    bs_rows = [
        {
            "variant": k,
            "delta_mean": bs[k]["delta_mean"],
            "ci95_low": bs[k]["delta_ci95"][0],
            "ci95_high": bs[k]["delta_ci95"][1],
            "prop_gt_0": bs[k]["prop_boot_delta_gt_0"],
        }
        for k in bs_keys
    ]
    _write_csv_json(tables_dir, "09_bootstrap_uncertainty_ci", bs_rows)
    cv = DualCanvas()
    cv.header(
        "09. Paired Query-Level Bootstrap 95% CIs for ΔnDCG@5 (B=5000, seed=42)",
        "Exploratory uncertainty across 13 dev queries — crosses 0 indicates insufficient proof on small N",
    )
    x1, y1, x2, y2 = (44, 134, 1556, 896)
    cv.rect(x1, y1, x2, y2, fill=C_PANEL, stroke="#CBD5E1")
    plot_l, plot_r, plot_t, plot_b = x1 + 90, x2 - 40, y1 + 54, y2 - 80
    lo_y = min(min(r["ci95_low"] for r in bs_rows), -0.05) - 0.03
    hi_y = max(max(r["ci95_high"] for r in bs_rows), 0.15) + 0.03
    span = hi_y - lo_y
    y_of = lambda v: plot_b - (v - lo_y) / span * (plot_b - plot_t)
    for ti in range(6):
        val = lo_y + span * ti / 5
        yy = y_of(val)
        cv.line(plot_l, yy, plot_r, yy, stroke=C_GRID, width=1)
        cv.text(plot_l - 10, yy, f"{val:+.2f}", size=14, color=C_MUTED, anchor="rm")
    cv.line(plot_l, y_of(0.0), plot_r, y_of(0.0), stroke=C_RED, width=2)
    cv.line(plot_l, plot_t, plot_l, plot_b, stroke=C_AXIS, width=2)
    gw = (plot_r - plot_l) / max(len(bs_rows), 1)
    for i, r in enumerate(bs_rows):
        cx = plot_l + (i + 0.5) * gw
        cv.line(cx, y_of(r["ci95_low"]), cx, y_of(r["ci95_high"]), stroke=C_NAVY, width=5)
        cv.line(cx - 22, y_of(r["ci95_low"]), cx + 22, y_of(r["ci95_low"]), stroke=C_NAVY, width=3)
        cv.line(cx - 22, y_of(r["ci95_high"]), cx + 22, y_of(r["ci95_high"]), stroke=C_NAVY, width=3)
        cv.circle(cx, y_of(r["delta_mean"]), 10, fill=C_TEAL, stroke=C_TEXT)
        cv.text(cx, y_of(r["ci95_high"]) - 10, f"{r['delta_mean']:+.3f} (P>0:{r['prop_gt_0']:.2f})", size=12, color=C_TEXT, anchor="mb")
        cv.text(cx, plot_b + 16, r["variant"].replace("_", " "), size=13, color=C_TEXT, anchor="ma")
    _reg("09_bootstrap_uncertainty_ci", cv.save(fig_dir / "09_bootstrap_uncertainty_ci"))

    (fig_dir / "figures_manifest.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    return outputs


if __name__ == "__main__":
    out = generate_r01_charts()
    print(f"Generated {len(out)} dual PNG+SVG R01 academic figures.")
