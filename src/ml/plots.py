"""
Academic Chart & Numeric Source Generator (PAT-0710-AI-D01 / GATE-6).

Generates 17 publication-grade figures (PNG via Pillow + clean vector SVG) together
with exact CSV/JSON numeric source files — zero external matplotlib/seaborn dependencies.

Scientific integrity guarantees:
- N/A values are ALWAYS rendered explicitly as "N/A" (never plotted as 0.0).
- Zero-baseline axes for bar charts to avoid misleading scale exaggeration.
- Different evaluation protocols / candidate universes are plotted in clearly separated panels.
- Sample sizes (N=143, 13 dev queries, 7 locked test untouched) and AI_EXPERIMENTAL_ONLY
  disclaimers appear directly on charts.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_DIR = ROOT_DIR / "data" / "staging" / "ml_experiments" / "PAT-0710-AI-D01"

# Accessible academic palette
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_GRID = "#E2E8F0"
C_AXIS = "#334155"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_NA = "#94A3B8"
C_BLUE = "#2563EB"
C_NAVY = "#1E3A8A"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"

PALETTE = [C_NAVY, C_BLUE, C_TEAL, C_GREEN, C_AMBER, C_PURPLE, C_RED, C_SLATE]

SHORT_LABELS = {
    "baseline_bm25": "BM25",
    "baseline_random": "Random",
    "baseline_majority": "Majority",
    "logistic_regression": "LogReg",
    "decision_tree": "DecTree",
    "random_forest": "RandFor",
    "gradient_boosting": "GradBoost",
    "svm_linear": "SVM-Lin",
    "svm_rbf": "SVM-RBF",
}

SHORT_FEATS = {
    "bm25_score_raw": "bm25_raw",
    "bm25_score_query_norm": "bm25_norm",
    "title_token_overlap": "title_ov",
    "abstract_token_overlap": "abs_ov",
    "best_passage_overlap": "pass_ov",
    "technical_term_coverage": "term_cov",
    "query_cpc_alignment": "cpc_align",
    "patent_length_norm": "len_norm",
}


def _esc_svg(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for c in candidates:
        p = Path(c)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


class DualCanvas:
    """Simultaneously renders identical primitives to a Pillow PNG and a pure-Python SVG."""

    def __init__(self, width: int = 1600, height: int = 960):
        self.w = width
        self.h = height
        self.img = Image.new("RGB", (width, height), C_BG)
        self.draw = ImageDraw.Draw(self.img)
        self.svg_els: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="{C_BG}"/>',
        ]
        self._font_cache: dict[tuple[int, bool], Any] = {}

    def _font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self._font_cache:
            self._font_cache[key] = _load_font(size, bold)
        return self._font_cache[key]

    def rect(self, x1: float, y1: float, x2: float, y2: float, fill: str = "", stroke: str = "", stroke_w: int = 1) -> None:
        self.draw.rectangle(
            [x1, y1, x2, y2],
            fill=fill or None,
            outline=stroke or None,
            width=stroke_w if stroke else 0,
        )
        rx, ry = min(x1, x2), min(y1, y2)
        rw, rh = abs(x2 - x1), abs(y2 - y1)
        f_attr = fill if fill else "none"
        s_attr = stroke if stroke else "none"
        self.svg_els.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
            f'fill="{f_attr}" stroke="{s_attr}" stroke-width="{stroke_w}"/>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = C_AXIS, width: int = 1) -> None:
        self.draw.line([x1, y1, x2, y2], fill=stroke, width=width)
        self.svg_els.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"/>'
        )

    def circle(self, cx: float, cy: float, r: float, fill: str = C_BLUE, stroke: str = C_BG) -> None:
        self.draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=stroke, width=1)
        self.svg_els.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        txt: str,
        size: int = 16,
        color: str = C_TEXT,
        bold: bool = False,
        anchor: str = "la",
    ) -> None:
        font = self._font(size, bold)
        s = str(txt)
        try:
            self.draw.text((x, y), s, fill=color, font=font, anchor=anchor)
        except Exception:
            self.draw.text((x, y), s, fill=color, font=font)

        horiz = "start"
        if anchor[0] == "m":
            horiz = "middle"
        elif anchor[0] == "r":
            horiz = "end"
        dy = 0.0
        if len(anchor) > 1:
            if anchor[1] == "a" or anchor[1] == "t":
                dy = size * 0.85
            elif anchor[1] == "m":
                dy = size * 0.35
            elif anchor[1] == "d" or anchor[1] == "b":
                dy = -size * 0.15
        fw = "bold" if bold else "normal"
        self.svg_els.append(
            f'<text x="{x:.1f}" y="{y + dy:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{fw}" fill="{color}" text-anchor="{horiz}">{_esc_svg(s)}</text>'
        )

    def header(self, title: str, subtitle: str) -> None:
        self.rect(0, 0, self.w, 108, fill="#F1F5F9")
        self.line(0, 108, self.w, 108, stroke="#CBD5E1", width=2)
        self.text(44, 22, title, size=28, color=C_TEXT, bold=True, anchor="la")
        self.text(44, 62, subtitle, size=17, color=C_MUTED, bold=False, anchor="la")
        self.text(
            self.w - 44,
            self.h - 22,
            "PAT-0710-AI-D01 | AI_EXPERIMENTAL_ONLY (143 AI dev pairs, 0 human labels, 77 locked test untouched)",
            size=14,
            color=C_SLATE,
            anchor="rb",
        )

    def save(self, base_path: Path) -> dict[str, str]:
        base_path.parent.mkdir(parents=True, exist_ok=True)
        png_path = base_path.with_suffix(".png")
        svg_path = base_path.with_suffix(".svg")
        self.img.save(png_path, format="PNG")
        svg_path.write_text("\n".join(self.svg_els) + "\n</svg>\n", encoding="utf-8")
        return {"png": png_path.name, "svg": svg_path.name}


def _hex_lerp(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _write_csv_json(tables_dir: Path, stem: str, rows: list[dict[str, Any]], raw_json: Any = None) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        cols = list(rows[0].keys())
        with open(tables_dir / f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    (tables_dir / f"{stem}.json").write_text(
        json.dumps(raw_json if raw_json is not None else rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _draw_grouped_bars(
    cv: DualCanvas,
    box: tuple[float, float, float, float],
    categories: list[str],
    series: list[tuple[str, list[Optional[float]], str]],
    *,
    y_min: float = 0.0,
    y_max: float = 1.0,
    y_title: str = "",
    panel_title: str = "",
    show_values: bool = True,
    value_fmt: str = "{:.2f}",
    draw_legend: bool = True,
) -> None:
    x1, y1, x2, y2 = box
    cv.rect(x1, y1, x2, y2, fill=C_PANEL, stroke="#CBD5E1", stroke_w=1)
    if panel_title:
        cv.text(x1 + 16, y1 + 12, panel_title, size=18, bold=True, color=C_TEXT)
    top_pad = 58 if draw_legend else 42
    plot_l = x1 + 78
    plot_r = x2 - 24
    plot_t = y1 + top_pad
    plot_b = y2 - 64

    if draw_legend and series:
        lx = plot_l
        for label, _, color in series:
            cv.rect(lx, y1 + 36, lx + 14, y1 + 48, fill=color)
            cv.text(lx + 20, y1 + 42, label, size=14, color=C_MUTED, anchor="lm")
            lx += max(110, 28 + len(label) * 9)

    span = max(y_max - y_min, 1e-6)
    n_ticks = 5
    for ti in range(n_ticks + 1):
        val = y_min + span * ti / n_ticks
        yy = plot_b - (plot_b - plot_t) * ti / n_ticks
        cv.line(plot_l, yy, plot_r, yy, stroke=C_GRID, width=1)
        cv.text(plot_l - 8, yy, f"{val:.2f}", size=13, color=C_MUTED, anchor="rm")

    zero_y = plot_b - (0.0 - y_min) / span * (plot_b - plot_t)
    zero_y = max(plot_t, min(plot_b, zero_y))
    cv.line(plot_l, zero_y, plot_r, zero_y, stroke=C_AXIS, width=2)
    cv.line(plot_l, plot_t, plot_l, plot_b, stroke=C_AXIS, width=2)

    if y_title:
        cv.text(x1 + 14, plot_t - 18, y_title, size=13, color=C_MUTED, anchor="la")

    n_cat = max(len(categories), 1)
    n_ser = max(len(series), 1)
    group_w = (plot_r - plot_l) / n_cat
    inner_w = group_w * 0.78
    bar_w = max(8.0, inner_w / n_ser - 2)

    for ci, cat in enumerate(categories):
        gx = plot_l + ci * group_w + (group_w - inner_w) / 2
        cx = plot_l + (ci + 0.5) * group_w
        cv.text(cx, plot_b + 12, cat, size=14, color=C_TEXT, anchor="ma")
        for si, (_, vals, color) in enumerate(series):
            v = vals[ci] if ci < len(vals) else None
            bx1 = gx + si * (bar_w + 2)
            bx2 = bx1 + bar_w
            if v is None or not math.isfinite(float(v)):
                cv.text((bx1 + bx2) / 2, zero_y - 10, "N/A", size=11, color=C_NA, bold=True, anchor="mb")
                continue
            fv = float(v)
            by = plot_b - (fv - y_min) / span * (plot_b - plot_t)
            by = max(plot_t, min(plot_b, by))
            top_b, bot_b = min(by, zero_y), max(by, zero_y)
            cv.rect(bx1, top_b, bx2, bot_b, fill=color)
            if show_values:
                if fv >= 0:
                    cv.text((bx1 + bx2) / 2, top_b - 4, value_fmt.format(fv), size=11, color=C_TEXT, anchor="mb")
                else:
                    cv.text((bx1 + bx2) / 2, bot_b + 4, value_fmt.format(fv), size=11, color=C_TEXT, anchor="mt")


def generate_all_charts(exp_dir: Path = DEFAULT_EXP_DIR) -> list[dict[str, str]]:
    exp_dir = Path(exp_dir)
    tables_dir = exp_dir / "tables"
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((tables_dir / "benchmark_results_all_protocols.json").read_text(encoding="utf-8"))
    ablation = json.loads((tables_dir / "ablation_study.json").read_text(encoding="utf-8"))
    sensitivity = json.loads((tables_dir / "ai_label_sensitivity.json").read_text(encoding="utf-8"))
    cw_comp = json.loads((tables_dir / "class_weight_comparison.json").read_text(encoding="utf-8"))
    feat_stats = json.loads((tables_dir / "feature_descriptive_stats.json").read_text(encoding="utf-8"))
    interp = json.loads((tables_dir / "feature_interpretability.json").read_text(encoding="utf-8"))
    err = json.loads((tables_dir / "error_analysis_and_comparisons.json").read_text(encoding="utf-8"))
    sel = json.loads((tables_dir / "model_selection_summary.json").read_text(encoding="utf-8"))

    models = list(bench["protocol_A"].keys())
    short_m = [SHORT_LABELS.get(m, m) for m in models]
    ml_only = [m for m in models if not m.startswith("baseline_")]
    short_ml = [SHORT_LABELS.get(m, m) for m in ml_only]
    sel_model = sel["selected_model_family"]

    outputs: list[dict[str, str]] = []

    def _reg(stem: str, files: dict[str, str]) -> None:
        outputs.append({"figure": stem, **files})

    # 1. Model comparison summary table chart (Protocol A OOF full-query)
    pa = bench["protocol_A"]
    rows_01 = []
    for m in models:
        oof_ir = pa[m]["oof_ir_evaluation"]["macro_means"]
        cls = pa[m]["oof_classification_metrics"]
        rows_01.append(
            {
                "model": SHORT_LABELS.get(m, m),
                "ndcg@5": oof_ir.get("ndcg@5"),
                "map@5": oof_ir.get("map@5"),
                "mrr": oof_ir.get("mrr"),
                "p@5": oof_ir.get("precision@5"),
                "roc_auc": cls.get("roc_auc"),
                "ap": cls.get("average_precision"),
            }
        )
    cv = DualCanvas()
    cv.header(
        "01. Protocol A Model Comparison Summary (13 Complete Dev Queries)",
        "Query-aware 4-fold OOF graded nDCG@5, MAP@5, MRR, and ROC-AUC (zero-baseline axes)",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        short_m,
        [
            ("nDCG@5", [r["ndcg@5"] for r in rows_01], C_NAVY),
            ("MAP@5", [r["map@5"] for r in rows_01], C_TEAL),
            ("MRR", [r["mrr"] for r in rows_01], C_BLUE),
            ("ROC-AUC", [r["roc_auc"] for r in rows_01], C_AMBER),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Score [0, 1]",
        panel_title="Protocol A (N=143 pairs, 13 full queries, zero query leakage)",
        show_values=True,
    )
    _reg("01_model_comparison_summary", cv.save(fig_dir / "01_model_comparison_summary"))

    # 2. BM25 vs ML nDCG@3, @5, @10
    rows_02 = [
        {
            "model": m,
            "ndcg@3": pa[m]["oof_ir_evaluation"]["macro_means"].get("ndcg@3"),
            "ndcg@5": pa[m]["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
            "ndcg@10": pa[m]["oof_ir_evaluation"]["macro_means"].get("ndcg@10"),
        }
        for m in models
    ]
    _write_csv_json(tables_dir, "02_bm25_vs_ml_ndcg", rows_02)
    cv = DualCanvas()
    cv.header(
        "02. BM25 vs ML Rerankers — Graded nDCG@3 / @5 / @10",
        "Protocol A (13 complete dev queries, graded gain 2^y - 1 for y in {0, 1, 2})",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        short_m,
        [
            ("nDCG@3", [r["ndcg@3"] for r in rows_02], C_BLUE),
            ("nDCG@5", [r["ndcg@5"] for r in rows_02], C_NAVY),
            ("nDCG@10", [r["ndcg@10"] for r in rows_02], C_TEAL),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Graded nDCG@K",
    )
    _reg("02_bm25_vs_ml_ndcg", cv.save(fig_dir / "02_bm25_vs_ml_ndcg"))

    # 3. MAP & MRR comparison
    rows_03 = [
        {
            "model": m,
            "map@3": pa[m]["oof_ir_evaluation"]["macro_means"].get("map@3"),
            "map@5": pa[m]["oof_ir_evaluation"]["macro_means"].get("map@5"),
            "map@10": pa[m]["oof_ir_evaluation"]["macro_means"].get("map@10"),
            "mrr": pa[m]["oof_ir_evaluation"]["macro_means"].get("mrr"),
        }
        for m in models
    ]
    _write_csv_json(tables_dir, "03_map_mrr_comparison", rows_03)
    cv = DualCanvas()
    cv.header(
        "03. MAP@K and MRR Comparison (Protocol A)",
        "Binary relevance threshold >= 1 across 13 complete dev queries",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        short_m,
        [
            ("MAP@3", [r["map@3"] for r in rows_03], C_BLUE),
            ("MAP@5", [r["map@5"] for r in rows_03], C_NAVY),
            ("MAP@10", [r["map@10"] for r in rows_03], C_TEAL),
            ("MRR", [r["mrr"] for r in rows_03], C_GREEN),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Score [0, 1]",
    )
    _reg("03_map_mrr_comparison", cv.save(fig_dir / "03_map_mrr_comparison"))

    # 4. Precision@K and Relative Pool Recall@K
    rows_04 = [
        {
            "model": m,
            "p@3": pa[m]["oof_ir_evaluation"]["macro_means"].get("precision@3"),
            "p@5": pa[m]["oof_ir_evaluation"]["macro_means"].get("precision@5"),
            "pool_r@5": pa[m]["oof_ir_evaluation"]["macro_means"].get("recall@5"),
            "pool_r@10": pa[m]["oof_ir_evaluation"]["macro_means"].get("recall@10"),
        }
        for m in models
    ]
    _write_csv_json(tables_dir, "04_precision_recall_at_k", rows_04)
    cv = DualCanvas()
    cv.header(
        "04. Precision@K and Relative Pool Recall@K (Protocol A)",
        "Recall@K is relative to the 11-candidate frozen pool per query ONLY — NOT 26,857-patent catalog recall",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 786, 896),
        short_m,
        [
            ("P@3", [r["p@3"] for r in rows_04], C_NAVY),
            ("P@5", [r["p@5"] for r in rows_04], C_BLUE),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Precision@K",
        panel_title="Precision@3 and Precision@5",
        show_values=False,
    )
    _draw_grouped_bars(
        cv,
        (814, 134, 1556, 896),
        short_m,
        [
            ("Pool R@5", [r["pool_r@5"] for r in rows_04], C_TEAL),
            ("Pool R@10", [r["pool_r@10"] for r in rows_04], C_GREEN),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Relative Pool Recall@K",
        panel_title="Relative Pool Recall@5 & @10",
        show_values=False,
    )
    _reg("04_precision_recall_at_k", cv.save(fig_dir / "04_precision_recall_at_k"))

    # 5. Confusion matrices (6 ML families on Protocol A OOF)
    cm_data = {m: pa[m]["oof_classification_metrics"].get("confusion_matrix") for m in ml_only}
    _write_csv_json(tables_dir, "05_confusion_matrices", [], raw_json=cm_data)
    cv = DualCanvas()
    cv.header(
        "05. Binary Confusion Matrices — Protocol A OOF (N=143)",
        "True rows [0=Irrel, 1=Rel (33 pos)] vs Predicted cols [0, 1]; SVM uses default decision=0 threshold",
    )
    for idx, m in enumerate(ml_only):
        col = idx % 3
        row = idx // 3
        bx1 = 44 + col * 512
        by1 = 136 + row * 380
        bx2 = bx1 + 488
        by2 = by1 + 356
        cv.rect(bx1, by1, bx2, by2, fill=C_PANEL, stroke="#CBD5E1")
        cm = cm_data[m]
        cv.text(bx1 + 244, by1 + 22, f"{SHORT_LABELS.get(m, m)} (F1={pa[m]['oof_classification_metrics'].get('f1'):.3f})", size=19, bold=True, anchor="ma")
        cv.text(bx1 + 200, by1 + 60, "Pred 0", size=14, color=C_MUTED, anchor="ma")
        cv.text(bx1 + 356, by1 + 60, "Pred 1", size=14, color=C_MUTED, anchor="ma")
        cv.text(bx1 + 108, by1 + 148, "True 0", size=14, color=C_MUTED, anchor="rm")
        cv.text(bx1 + 108, by1 + 266, "True 1", size=14, color=C_MUTED, anchor="rm")
        max_v = max(max(cm[0]), max(cm[1]), 1)
        for ri in range(2):
            for ci in range(2):
                val = cm[ri][ci]
                cx1 = bx1 + 124 + ci * 156
                cy1 = by1 + 92 + ri * 118
                cx2 = cx1 + 146
                cy2 = cy1 + 108
                fill = _hex_lerp((241, 245, 249), (30, 58, 138), val / max_v)
                tc = "#FFFFFF" if val / max_v > 0.5 else C_TEXT
                cv.rect(cx1, cy1, cx2, cy2, fill=fill, stroke="#94A3B8")
                cv.text((cx1 + cx2) / 2, (cy1 + cy2) / 2, str(val), size=32, bold=True, color=tc, anchor="mm")
    _reg("05_confusion_matrices", cv.save(fig_dir / "05_confusion_matrices"))

    # 6. Fold-level performance distribution (Protocol A 4 folds nDCG@5)
    rows_06 = []
    for m in ["baseline_bm25", *ml_only]:
        vals = [f["ir_metrics"].get("ndcg@5") for f in pa[m]["folds"] if f["status"] == "COMPLETED"]
        rows_06.append({"model": m, "fold_1": vals[0], "fold_2": vals[1], "fold_3": vals[2], "fold_4": vals[3],
                        "mean": pa[m]["fold_ir_summary"]["mean"].get("ndcg@5"),
                        "std": pa[m]["fold_ir_summary"]["std"].get("ndcg@5")})
    _write_csv_json(tables_dir, "06_fold_performance_distribution", rows_06)
    cv = DualCanvas()
    cv.header(
        "06. Protocol A Fold-Level Graded nDCG@5 Distribution",
        "All 4 query-aware folds plotted individually alongside mean (bars) — reflects high small-sample variance",
    )
    cats_06 = [SHORT_LABELS.get(r["model"], r["model"]) for r in rows_06]
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        cats_06,
        [
            ("Fold 1", [r["fold_1"] for r in rows_06], C_NAVY),
            ("Fold 2", [r["fold_2"] for r in rows_06], C_BLUE),
            ("Fold 3", [r["fold_3"] for r in rows_06], C_TEAL),
            ("Fold 4", [r["fold_4"] for r in rows_06], C_AMBER),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Graded nDCG@5",
        show_values=False,
    )
    _reg("06_fold_performance_distribution", cv.save(fig_dir / "06_fold_performance_distribution"))

    # 7. Protocol A / B / C comparison (SEPARATE panels — never mixing candidate universes!)
    rows_07 = []
    for pname in ("protocol_A", "protocol_B", "protocol_C"):
        for m in ["baseline_bm25", *ml_only]:
            rows_07.append(
                {
                    "protocol": pname,
                    "ranking_scope": bench[pname][m]["ranking_scope_label"],
                    "model": m,
                    "fold_ndcg@5_mean": bench[pname][m]["fold_ir_summary"]["mean"].get("ndcg@5"),
                    "roc_auc": bench[pname][m]["oof_classification_metrics"].get("roc_auc"),
                }
            )
    _write_csv_json(tables_dir, "07_protocol_abc_comparison", rows_07)
    cv = DualCanvas()
    cv.header(
        "07. Protocol A vs B vs C (Separate Candidate Universes)",
        "DO NOT directly compare raw values across panels: A=full queries, B=partial within-fold, C=2D holdout (28 pairs)",
    )
    p_cats = ["BM25", *short_ml]
    p_keys = ["baseline_bm25", *ml_only]
    for pi, (pname, ptitle) in enumerate(
        [
            ("protocol_A", "Protocol A (Query-Aware, Full Q)"),
            ("protocol_B", "Protocol B (Family-Aware, Partial Q)"),
            ("protocol_C", "Protocol C (Joint 2D Holdout, N=28)"),
        ]
    ):
        bx1 = 44 + pi * 512
        bx2 = bx1 + 488
        _draw_grouped_bars(
            cv,
            (bx1, 134, bx2, 896),
            p_cats,
            [("nDCG@5", [bench[pname][m]["fold_ir_summary"]["mean"].get("ndcg@5") for m in p_keys], PALETTE[pi])],
            y_min=0.0,
            y_max=1.0,
            y_title="nDCG@5 (fold mean)",
            panel_title=ptitle,
            show_values=True,
            draw_legend=False,
        )
    _reg("07_protocol_abc_comparison", cv.save(fig_dir / "07_protocol_abc_comparison"))

    # 8. LODO domain results (Standard vs Strict-Family-Isolated)
    domains = [f"DOMAIN_0{i}" for i in range(1, 8)]
    rows_08 = []
    for d in domains:
        fid_s = f"LODO_{d}"
        fid_st = f"LODO_STRICT_{d}"
        bm_v = next((f["ir_metrics"].get("ndcg@5") for f in bench["lodo_standard"]["baseline_bm25"]["folds"] if f["fold_id"] == fid_s), None)
        lr_s = next((f["ir_metrics"].get("ndcg@5") for f in bench["lodo_standard"]["logistic_regression"]["folds"] if f["fold_id"] == fid_s), None)
        lr_st = next((f["ir_metrics"].get("ndcg@5") for f in bench["lodo_strict_family"]["logistic_regression"]["folds"] if f["fold_id"] == fid_st), None)
        sel_st = next((f["ir_metrics"].get("ndcg@5") for f in bench["lodo_strict_family"][sel_model]["folds"] if f["fold_id"] == fid_st), None)
        rows_08.append({"domain": d, "bm25": bm_v, "logreg_std": lr_s, "logreg_strict": lr_st, f"{sel_model}_strict": sel_st})
    _write_csv_json(tables_dir, "08_lodo_domain_results", rows_08)
    cv = DualCanvas()
    cv.header(
        "08. Leave-One-Domain-Out (LODO) Results by Technical Domain",
        "Standard LODO vs Strict Family-Isolated LODO (cross-domain overlapping families removed from train)",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        [d.replace("DOMAIN_", "D") for d in domains],
        [
            ("BM25", [r["bm25"] for r in rows_08], C_NAVY),
            ("LogReg (Std)", [r["logreg_std"] for r in rows_08], C_BLUE),
            ("LogReg (Strict)", [r["logreg_strict"] for r in rows_08], C_TEAL),
            (f"{SHORT_LABELS.get(sel_model, sel_model)} (Strict)", [r[f"{sel_model}_strict"] for r in rows_08], C_AMBER),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Graded nDCG@5",
        show_values=True,
    )
    _reg("08_lodo_domain_results", cv.save(fig_dir / "08_lodo_domain_results"))

    # 9. Feature importance (LogReg std coefs + RF & GBDT importances)
    lr_c = interp["logistic_regression_std_coefficients"]
    rf_i = interp["random_forest_importance"]
    gb_i = interp["gradient_boosting_importance"]
    rows_09 = [
        {"feature": lr_c[j]["feature"], "logreg_mean_coef": lr_c[j]["mean_coef"],
         "logreg_std_coef": lr_c[j]["std_coef"], "rf_importance": rf_i[j]["mean_importance"],
         "gb_importance": gb_i[j]["mean_importance"]}
        for j in range(len(lr_c))
    ]
    _write_csv_json(tables_dir, "09_feature_importance", rows_09)
    cv = DualCanvas()
    cv.header(
        "09. Predictive Feature Associations (Non-Causal)",
        "Left: Standardized LogReg coefficients (Protocol A 4-fold mean) | Right: RF & GBDT importances",
    )
    f_cats = [SHORT_FEATS.get(r["feature"], r["feature"]) for r in rows_09]
    max_abs_c = max(max(abs(r["logreg_mean_coef"]) for r in rows_09), 0.5) * 1.25
    _draw_grouped_bars(
        cv,
        (44, 134, 786, 896),
        f_cats,
        [("LogReg Coef", [r["logreg_mean_coef"] for r in rows_09], C_NAVY)],
        y_min=-max_abs_c,
        y_max=max_abs_c,
        y_title="Std Coefficient",
        panel_title="Logistic Regression Standardized Coefficients",
        show_values=True,
        draw_legend=False,
    )
    max_imp = max(max(max(r["rf_importance"], r["gb_importance"]) for r in rows_09), 0.3) * 1.2
    _draw_grouped_bars(
        cv,
        (814, 134, 1556, 896),
        f_cats,
        [
            ("RF Imp.", [r["rf_importance"] for r in rows_09], C_TEAL),
            ("GBDT Imp.", [r["gb_importance"] for r in rows_09], C_AMBER),
        ],
        y_min=0.0,
        y_max=max_imp,
        y_title="Mean Importance",
        panel_title="Random Forest & Gradient Boosting Importances",
        show_values=False,
    )
    _reg("09_feature_importance", cv.save(fig_dir / "09_feature_importance"))

    # 10. Feature correlation heatmap (Pearson)
    f_names = list(feat_stats["pearson_correlation"].keys())
    corr_mat = feat_stats["pearson_correlation"]
    cv = DualCanvas()
    cv.header(
        "10. Feature Pearson Correlation Heatmap (N=143 Descriptive)",
        "For multicollinearity interpretation ONLY — never used for pre-CV feature selection",
    )
    left_m, top_m, cell_w, cell_h = 250, 170, 145, 76
    for j, fj in enumerate(f_names):
        cv.text(left_m + j * cell_w + cell_w / 2, top_m - 12, SHORT_FEATS.get(fj, fj), size=14, bold=True, anchor="mb")
    for i, fi in enumerate(f_names):
        cv.text(left_m - 14, top_m + i * cell_h + cell_h / 2, fi, size=14, bold=True, anchor="rm")
        for j, fj in enumerate(f_names):
            r = float(corr_mat[fi][fj])
            if r >= 0:
                fill = _hex_lerp((248, 250, 252), (30, 58, 138), r)
            else:
                fill = _hex_lerp((248, 250, 252), (220, 38, 38), -r)
            tc = "#FFFFFF" if abs(r) > 0.55 else C_TEXT
            x1 = left_m + j * cell_w
            y1 = top_m + i * cell_h
            cv.rect(x1, y1, x1 + cell_w, y1 + cell_h, fill=fill, stroke="#CBD5E1")
            cv.text(x1 + cell_w / 2, y1 + cell_h / 2, f"{r:.2f}", size=16, bold=True, color=tc, anchor="mm")
    _write_csv_json(tables_dir, "10_feature_correlation_heatmap", [], raw_json=corr_mat)
    _reg("10_feature_correlation_heatmap", cv.save(fig_dir / "10_feature_correlation_heatmap"))

    # 11. Feature distributions by label class (normalized means across 0/1/2)
    rows_11 = []
    for fs in feat_stats["per_feature_stats"]:
        rows_11.append(
            {
                "feature": fs["feature"],
                "class0_mean": fs["by_class"]["0"].get("mean"),
                "class1_mean": fs["by_class"]["1"].get("mean"),
                "class2_mean": fs["by_class"]["2"].get("mean"),
            }
        )
    _write_csv_json(tables_dir, "11_feature_distributions_by_class", rows_11)
    bounded = [r for r in rows_11 if r["feature"] not in {"bm25_score_raw", "patent_length_norm"}]
    cv = DualCanvas()
    cv.header(
        "11. Bounded Feature Means by AI Label Class (0 / 1 / 2)",
        "Class counts: 0=110 (Irrelevant), 1=25 (Partial), 2=8 (Direct) — see Chart 17 for raw BM25",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        [SHORT_FEATS.get(r["feature"], r["feature"]) for r in bounded],
        [
            ("Class 0 (n=110)", [r["class0_mean"] for r in bounded], C_SLATE),
            ("Class 1 (n=25)", [r["class1_mean"] for r in bounded], C_BLUE),
            ("Class 2 (n=8)", [r["class2_mean"] for r in bounded], C_GREEN),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Mean Feature Value [0, 1]",
        show_values=True,
    )
    _reg("11_feature_distributions_by_class", cv.save(fig_dir / "11_feature_distributions_by_class"))

    # 12. Ablation study (Protocol A vs Strict LODO)
    ab_keys = list(ablation["protocol_A"].keys())
    ab_labels = ["A:BM25", "B:BM25-F", "C:NoBM25", "D:All-8", "-PassOv", "-CPC", "-LenNorm"]
    rows_12 = [
        {
            "variant": k,
            "prot_A_ndcg@5": ablation["protocol_A"][k]["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
            "lodo_strict_ndcg@5": ablation["lodo_strict_family"][k]["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
            "prot_A_roc_auc": ablation["protocol_A"][k]["oof_classification_metrics"].get("roc_auc"),
        }
        for k in ab_keys
    ]
    _write_csv_json(tables_dir, "12_ablation_study", rows_12)
    cv = DualCanvas()
    cv.header(
        "12. Ablation Study — Feature Contribution (Logistic Regression)",
        "Same outer folds & nested CV policy; evaluates whether ML adds signal beyond raw BM25",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        ab_labels,
        [
            ("Protocol A nDCG@5", [r["prot_A_ndcg@5"] for r in rows_12], C_NAVY),
            ("Strict LODO nDCG@5", [r["lodo_strict_ndcg@5"] for r in rows_12], C_TEAL),
            ("Protocol A ROC-AUC", [r["prot_A_roc_auc"] for r in rows_12], C_AMBER),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Score [0, 1]",
        show_values=True,
    )
    _reg("12_ablation_study", cv.save(fig_dir / "12_ablation_study"))

    # 13. Class weight impact (None vs balanced on Protocol A)
    rows_13 = []
    for m in ml_only:
        rows_13.append(
            {
                "model": m,
                "ndcg5_none": cw_comp[m]["none"]["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
                "ndcg5_bal": cw_comp[m]["balanced"]["oof_ir_evaluation"]["macro_means"].get("ndcg@5"),
                "f1_none": cw_comp[m]["none"]["oof_classification_metrics"].get("f1"),
                "f1_bal": cw_comp[m]["balanced"]["oof_classification_metrics"].get("f1"),
            }
        )
    _write_csv_json(tables_dir, "13_class_weight_impact", rows_13)
    cv = DualCanvas()
    cv.header(
        "13. Class Imbalance Impact — Unweighted vs Balanced (Protocol A)",
        "Binary distribution: 110 negative vs 33 positive (no SMOTE or synthetic oversampling)",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 786, 896),
        short_ml,
        [
            ("Unweighted", [r["ndcg5_none"] for r in rows_13], C_SLATE),
            ("Balanced", [r["ndcg5_bal"] for r in rows_13], C_NAVY),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Graded nDCG@5",
        panel_title="Ranking Impact (nDCG@5)",
    )
    _draw_grouped_bars(
        cv,
        (814, 134, 1556, 896),
        short_ml,
        [
            ("Unweighted", [r["f1_none"] for r in rows_13], C_SLATE),
            ("Balanced", [r["f1_bal"] for r in rows_13], C_TEAL),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Binary F1",
        panel_title="Classification Impact (Binary F1)",
    )
    _reg("13_class_weight_impact", cv.save(fig_dir / "13_class_weight_impact"))

    # 14. AI Label Quality Sensitivity Analysis (separating E1/E2/E3/E4 vs E3b HUPD-val!)
    lr_sens = sensitivity["logistic_regression"]
    s_keys = list(lr_sens.keys())
    rows_14 = [
        {
            "variant": k,
            "val_universe": "HUPD_ONLY_VAL" if k == "E3b_hupd_only_train_hupd_val" else "FULL_13Q_VAL",
            "ndcg@5": (lr_sens[k]["oof_ir_evaluation"]["macro_means"].get("ndcg@5") if lr_sens[k].get("oof_ir_evaluation") else lr_sens[k]["fold_ir_summary"]["mean"].get("ndcg@5")),
            "map@5": (lr_sens[k]["oof_ir_evaluation"]["macro_means"].get("map@5") if lr_sens[k].get("oof_ir_evaluation") else lr_sens[k]["fold_ir_summary"]["mean"].get("map@5")),
            "roc_auc": lr_sens[k]["oof_classification_metrics"].get("roc_auc"),
        }
        for k in s_keys
    ]
    _write_csv_json(tables_dir, "14_ai_label_sensitivity", rows_14)
    cv = DualCanvas()
    cv.header(
        "14. AI Label Quality Sensitivity (Logistic Regression, Protocol A)",
        "E1-E4 share identical full outer validation folds; E3b uses a DIFFERENT HUPD-only val universe (separated)",
    )
    same_u = [r for r in rows_14 if r["val_universe"] == "FULL_13Q_VAL"]
    diff_u = [r for r in rows_14 if r["val_universe"] == "HUPD_ONLY_VAL"]
    _draw_grouped_bars(
        cv,
        (44, 134, 1140, 896),
        ["E1:All143", "E2:NoHRR", "E3:HUPD-Tr", "E4:HighConf"],
        [
            ("nDCG@5", [r["ndcg@5"] for r in same_u], C_NAVY),
            ("MAP@5", [r["map@5"] for r in same_u], C_TEAL),
            ("ROC-AUC", [r["roc_auc"] for r in same_u], C_AMBER),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Score [0, 1]",
        panel_title="Comparable Full Outer Val Folds (E1-E4)",
    )
    _draw_grouped_bars(
        cv,
        (1170, 134, 1556, 896),
        ["E3b:HUPD-All"],
        [
            ("nDCG@5", [r["ndcg@5"] for r in diff_u], C_PURPLE),
            ("MAP@5", [r["map@5"] for r in diff_u], C_BLUE),
            ("ROC-AUC", [r["roc_auc"] for r in diff_u], C_RED),
        ],
        y_min=0.0,
        y_max=1.0,
        y_title="Score [0, 1]",
        panel_title="Separate HUPD-Val Universe",
    )
    _reg("14_ai_label_sensitivity", cv.save(fig_dir / "14_ai_label_sensitivity"))

    # 15. Training time comparison (Protocol A total including nested inner CV)
    rows_15 = [{"model": m, "train_time_sec": pa[m]["total_train_time_sec"]} for m in ml_only]
    _write_csv_json(tables_dir, "15_training_time_comparison", rows_15)
    max_t = max(max(r["train_time_sec"] for r in rows_15), 0.1) * 1.2
    cv = DualCanvas()
    cv.header(
        "15. Total Training + Nested Inner-CV Time (Protocol A, 4 Folds)",
        "CPU-only local execution (zero GPU / zero cloud cost)",
    )
    _draw_grouped_bars(
        cv,
        (44, 134, 1556, 896),
        short_ml,
        [("Total Time (s)", [r["train_time_sec"] for r in rows_15], C_BLUE)],
        y_min=0.0,
        y_max=max_t,
        y_title="Seconds",
        value_fmt="{:.2f}s",
        draw_legend=False,
    )
    _reg("15_training_time_comparison", cv.save(fig_dir / "15_training_time_comparison"))

    # 16. Per-query BM25 vs Selected ML nDCG@5 difference
    pq_key = f"{sel_model}_vs_bm25"
    pq_rows = err["per_query_comparisons"]["ndcg@5"][pq_key]["per_query"]
    _write_csv_json(tables_dir, "16_per_query_bm25_vs_ml_diff", pq_rows)
    diffs = [r["abs_diff"] for r in pq_rows]
    max_d = max(max((abs(v) for v in diffs if v is not None), default=0.1), 0.2) * 1.25
    cv = DualCanvas()
    cv.header(
        f"16. Per-Query nDCG@5 Delta: {SHORT_LABELS.get(sel_model, sel_model)} minus BM25",
        f"Wins={err['per_query_comparisons']['ndcg@5'][pq_key]['ml_wins']} | "
        f"Losses={err['per_query_comparisons']['ndcg@5'][pq_key]['bm25_wins']} | "
        f"Ties={err['per_query_comparisons']['ndcg@5'][pq_key]['ties']} (positive = ML better)",
    )
    # Draw custom colored bars (green positive, red negative)
    x1, y1, x2, y2 = (44, 134, 1556, 896)
    cv.rect(x1, y1, x2, y2, fill=C_PANEL, stroke="#CBD5E1")
    plot_l, plot_r, plot_t, plot_b = x1 + 84, x2 - 28, y1 + 48, y2 - 64
    span = 2 * max_d
    for ti in range(5):
        val = -max_d + span * ti / 4
        yy = plot_b - (plot_b - plot_t) * ti / 4
        cv.line(plot_l, yy, plot_r, yy, stroke=C_GRID, width=1)
        cv.text(plot_l - 8, yy, f"{val:+.2f}", size=13, color=C_MUTED, anchor="rm")
    zy = (plot_t + plot_b) / 2
    cv.line(plot_l, zy, plot_r, zy, stroke=C_AXIS, width=2)
    cv.line(plot_l, plot_t, plot_l, plot_b, stroke=C_AXIS, width=2)
    gw = (plot_r - plot_l) / max(len(pq_rows), 1)
    for idx, r in enumerate(pq_rows):
        cx = plot_l + (idx + 0.5) * gw
        cv.text(cx, plot_b + 12, r["query_id"], size=13, anchor="ma")
        d = r["abs_diff"]
        if d is None:
            cv.text(cx, zy - 8, "N/A", size=12, color=C_NA, anchor="mb")
            continue
        by = plot_b - (float(d) + max_d) / span * (plot_b - plot_t)
        col = C_GREEN if d > 1e-9 else (C_RED if d < -1e-9 else C_SLATE)
        cv.rect(cx - gw * 0.3, min(by, zy), cx + gw * 0.3, max(by, zy), fill=col)
        if d >= 0:
            cv.text(cx, min(by, zy) - 4, f"{d:+.2f}", size=11, color=C_TEXT, anchor="mb")
        else:
            cv.text(cx, max(by, zy) + 4, f"{d:+.2f}", size=11, color=C_TEXT, anchor="mt")
    _reg("16_per_query_bm25_vs_ml_diff", cv.save(fig_dir / "16_per_query_bm25_vs_ml_diff"))

    # 17. BM25 raw score distribution summary by AI label class (0/1/2)
    bm_fs = next(f for f in feat_stats["per_feature_stats"] if f["feature"] == "bm25_score_raw")
    rows_17 = [{"class": f"Class {c}", **bm_fs["by_class"][c]} for c in ("0", "1", "2")]
    _write_csv_json(tables_dir, "17_bm25_score_by_label_class", rows_17)
    max_b = max(r.get("max", 1.0) for r in rows_17) * 1.1
    cv = DualCanvas()
    cv.header(
        "17. Raw BM25 Score Distribution by AI Label Class (0 / 1 / 2)",
        "Shows median, Q25-Q75 box, mean, and min-max whiskers across 143 dev pairs (unlabeled BM25 index)",
    )
    x1, y1, x2, y2 = (44, 134, 1556, 896)
    cv.rect(x1, y1, x2, y2, fill=C_PANEL, stroke="#CBD5E1")
    plot_l, plot_r, plot_t, plot_b = x1 + 90, x2 - 40, y1 + 54, y2 - 70
    for ti in range(6):
        val = max_b * ti / 5
        yy = plot_b - (plot_b - plot_t) * ti / 5
        cv.line(plot_l, yy, plot_r, yy, stroke=C_GRID, width=1)
        cv.text(plot_l - 10, yy, f"{val:.1f}", size=14, color=C_MUTED, anchor="rm")
    cv.line(plot_l, plot_b, plot_r, plot_b, stroke=C_AXIS, width=2)
    cv.line(plot_l, plot_t, plot_l, plot_b, stroke=C_AXIS, width=2)
    colors_17 = [C_SLATE, C_BLUE, C_GREEN]
    for ci, r in enumerate(rows_17):
        cx = plot_l + (ci + 0.5) * (plot_r - plot_l) / 3
        y_of = lambda v: plot_b - (float(v) / max_b) * (plot_b - plot_t)
        cv.line(cx, y_of(r["min"]), cx, y_of(r["max"]), stroke=colors_17[ci], width=3)
        cv.line(cx - 28, y_of(r["min"]), cx + 28, y_of(r["min"]), stroke=colors_17[ci], width=3)
        cv.line(cx - 28, y_of(r["max"]), cx + 28, y_of(r["max"]), stroke=colors_17[ci], width=3)
        cv.rect(cx - 80, y_of(r["q75"]), cx + 80, y_of(r["q25"]), fill=colors_17[ci], stroke=C_TEXT, stroke_w=2)
        cv.line(cx - 80, y_of(r["median"]), cx + 80, y_of(r["median"]), stroke="#FFFFFF", width=4)
        cv.circle(cx, y_of(r["mean"]), 8, fill=C_AMBER, stroke=C_TEXT)
        cv.text(cx, plot_b + 16, f"{r['class']} (n={r['count']})", size=16, bold=True, anchor="ma")
        cv.text(cx + 96, y_of(r["median"]), f"med={r['median']:.2f}", size=13, color=C_TEXT, anchor="lm")
        cv.text(cx + 96, y_of(r["mean"]) + 18, f"mean={r['mean']:.2f}", size=13, color=C_AMBER, anchor="lm")
    _reg("17_bm25_score_by_label_class", cv.save(fig_dir / "17_bm25_score_by_label_class"))

    manifest_path = fig_dir / "figures_manifest.json"
    manifest_path.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    return outputs


if __name__ == "__main__":
    res = generate_all_charts()
    print(f"Generated {len(res)} dual PNG+SVG academic figures.")
