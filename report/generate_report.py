"""Generate a detailed PDF report for the TurboQuant vector-search experiment.

Pulls exact numbers from logs/*.jsonl and renders charts + tables into a
multi-page PDF. Run:  .venv/bin/python -m report.generate_report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
OUT_PDF = ROOT / "report" / "TurboQuant_Experiment_Report.pdf"
CHART_DIR = ROOT / "report" / "_charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

ACCENT = colors.HexColor("#1f4e79")
ACCENT2 = colors.HexColor("#2e75b6")
LIGHT = colors.HexColor("#dce6f1")
GREY = colors.HexColor("#f2f2f2")

# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load(exp: str) -> list[dict]:
    path = LOG_DIR / f"{exp}.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


EXP1 = load("exp1")
MD = load("markitdown")
ALL = EXP1


def by(rows, dataset=None, method_prefix=None, methods=None):
    out = []
    for r in rows:
        if dataset and r.get("dataset") != dataset:
            continue
        if method_prefix and not str(r.get("method", "")).startswith(method_prefix):
            continue
        if methods and r.get("method") not in methods:
            continue
        out.append(r)
    return out


def fp(dataset):
    rows = by(EXP1, dataset=dataset, methods=["full_precision"])
    return rows[0] if rows else {}


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def chart_compression_vs_ndcg():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ds in zip(axes, ["nfcorpus", "scifact"]):
        tq = sorted(by(EXP1, ds, method_prefix="turboquant"), key=lambda r: r["compression_ratio"])
        tq_mse = [r for r in tq if not r.get("residual_1bit")]
        tq_prod = [r for r in tq if r.get("residual_1bit")]
        ax.plot([r["compression_ratio"] for r in tq_mse], [r["ndcg_at_10"] for r in tq_mse],
                "o-", color="#c00000", label="TurboQuant (mse)")
        ax.plot([r["compression_ratio"] for r in tq_prod], [r["ndcg_at_10"] for r in tq_prod],
                "s-", color="#1f4e79", label="TurboQuant (prod)")
        fpv = fp(ds).get("ndcg_at_10")
        if fpv:
            ax.axhline(fpv, ls="--", color="grey", lw=1, label="full precision")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("compression ratio (x)")
        ax.set_ylabel("nDCG@10")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = CHART_DIR / "compression_vs_ndcg.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def chart_bits_vs_annrecall():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, ds in zip(axes, ["nfcorpus", "scifact"]):
        tq = by(EXP1, ds, method_prefix="turboquant")
        mse = sorted([r for r in tq if not r.get("residual_1bit")], key=lambda r: r["bits_per_coord"])
        prod = sorted([r for r in tq if r.get("residual_1bit")], key=lambda r: r["bits_per_coord"])
        ax.plot([r["bits_per_coord"] for r in mse], [r["ann_recall_at_100"] for r in mse],
                "o-", color="#c00000", label="mse (b bits)")
        ax.plot([r["bits_per_coord"] for r in prod], [r["ann_recall_at_100"] for r in prod],
                "s-", color="#1f4e79", label="prod (b bits + 1-bit residual)")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("bits per coordinate")
        ax.set_ylabel("ANN recall@100 (vs exact)")
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = CHART_DIR / "bits_vs_annrecall.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


_CMP_ORDER = ["full_precision", "turboquant_b1_mse", "ivf_rabitq",
              "ivf_sq8", "ivf_pq", "ivf_pq_m320", "hnsw"]
_CMP_LABELS = ["full\nprec", "TurboQuant\nb1 (19.8x)", "RaBitQ\n(32x)",
               "SQ8\n(4x)", "PQ m16\n(640x)", "PQ m320\n(32x)", "HNSW\n(1x)"]
_CMP_COLORS = ["#7f7f7f", "#1f4e79", "#2e75b6", "#5b9bd5", "#c00000", "#e07b39", "#9e480e"]


def _bar_chart(metric, title, fname):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, ds in zip(axes, ["nfcorpus", "scifact"]):
        vals = []
        for m in _CMP_ORDER:
            r = by(ALL, ds, methods=[m])
            vals.append(r[0][metric] if r else 0)
        bars = ax.bar(range(len(_CMP_ORDER)), vals, color=_CMP_COLORS)
        ax.set_title(f"{title} - {ds}", fontsize=10)
        ax.set_xticks(range(len(_CMP_ORDER)))
        ax.set_xticklabels(_CMP_LABELS, fontsize=6)
        ax.set_ylim(0, max(vals) * 1.15)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=6)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = CHART_DIR / fname
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def chart_method_comparison_ndcg():
    return _bar_chart("ndcg_at_10", "nDCG@10 by method", "method_comparison_ndcg.png")


def chart_method_comparison_ann():
    return _bar_chart("ann_recall_at_100", "ANN recall@100 by method", "method_comparison_ann.png")


# --------------------------------------------------------------------------
# Styles & helpers
# --------------------------------------------------------------------------
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=ACCENT, fontSize=16, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=ACCENT2, fontSize=12.5, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("BODY", parent=styles["Normal"], fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("SMALL", parent=styles["Normal"], fontSize=8, leading=10)
CELL = ParagraphStyle("CELL", parent=styles["Normal"], fontSize=7.5, leading=9.5)
BULLET = ParagraphStyle("BULLET", parent=BODY, leftIndent=12, spaceAfter=2)


def P(text, style=BODY):
    return Paragraph(text, style)


def make_table(header, rows, col_widths=None, font=7.5):
    data = [[Paragraph(f"<b>{h}</b>", ParagraphStyle('h', parent=CELL, fontSize=font, textColor=colors.white)) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), ParagraphStyle('c', parent=CELL, fontSize=font)) for c in r])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREY]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfbfbf")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def kv_table(pairs, col_widths=(5.2 * cm, 11.3 * cm)):
    data = [[Paragraph(f"<b>{k}</b>", CELL), Paragraph(str(v), CELL)] for k, v in pairs]
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, GREY]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfbfbf")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


# --------------------------------------------------------------------------
story = []


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(0.5)
    canvas.line(2 * cm, A4[1] - 1.4 * cm, A4[0] - 2 * cm, A4[1] - 1.4 * cm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, A4[1] - 1.25 * cm, "TurboQuant Vector-Search Quantization Experiment")
    canvas.drawRightString(A4[0] - 2 * cm, A4[1] - 1.25 * cm, "Ankur - Shorthills AI")
    canvas.line(2 * cm, 1.3 * cm, A4[0] - 2 * cm, 1.3 * cm)
    canvas.drawString(2 * cm, 1.0 * cm, "Generated 2026-06-12 (experiments run 2026-06-11)")
    canvas.drawRightString(A4[0] - 2 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---- Cover ----------------------------------------------------------------
story.append(Spacer(1, 3.5 * cm))
story.append(P("Vector-Search Quantization Experiment", ParagraphStyle("title", parent=styles["Title"], fontSize=26, textColor=ACCENT, leading=30)))
story.append(Spacer(1, 4 * mm))
story.append(P("Measuring retrieval recall before vs. after TurboQuant compression, fully local",
               ParagraphStyle("sub", parent=styles["Title"], fontSize=13, textColor=ACCENT2, leading=18)))
story.append(Spacer(1, 6 * mm))
story.append(P("Ankur - Shorthills AI", ParagraphStyle("author", parent=styles["Title"], fontSize=11, textColor=colors.grey, leading=14)))
story.append(Spacer(1, 1.0 * cm))
story.append(kv_table([
    ("Objective", "Quantify recall / nDCG impact of vector quantization (Google TurboQuant) on a local stack"),
    ("Vector DB", "Milvus v2.6.13 (Docker standalone)"),
    ("Embedding model", "Ollama qwen3-embedding:4b - 2560 dimensions"),
    ("Corpora", "BEIR NFCorpus (3,633 docs) + SciFact (5,183 docs) with qrels"),
    ("Approaches", "Reference TurboQuant implementation vs. Milvus native quantizers (FLAT, IVF_RABITQ, IVF_PQ, IVF_SQ8, HNSW)"),
    ("Hardware", "Apple M5 Pro - 15 cores - 48 GB unified memory - Metal 4"),
    ("Date", "Experiments 2026-06-11 - report regenerated 2026-06-12"),
]))
story.append(Spacer(1, 1.0 * cm))
story.append(P("<b>Headline result:</b> TurboQuant keeps qrels-based retrieval quality statistically "
               "indistinguishable from full precision (nDCG@10 within ~1%, inside query-sampling noise at "
               "300-323 queries) even at ~20x compression, on both datasets. The data-oblivious quantizer "
               "requires no training and quantizes the entire corpus in ~1 second.", ParagraphStyle("hl", parent=BODY, fontSize=10.5, textColor=ACCENT, leading=15)))
story.append(PageBreak())

# ---- 1. Objective & background -------------------------------------------
story.append(P("1. Objective &amp; Background", H1))
story.append(P("This experiment measures how much retrieval quality is lost when high-dimensional embedding "
               "vectors are compressed with <b>TurboQuant</b>, a vector quantization algorithm published by Google "
               "(arXiv:2504.19874, accepted at ICLR 2026). The goal was a fully <b>local</b> pipeline: a real vector "
               "database (Milvus on Docker), a local embedding model (Ollama), a standard IR evaluation corpus with "
               "ground-truth relevance judgments, and complete instrumentation of time, memory, dimensions and "
               "compression."))
story.append(P("What TurboQuant is", H2))
story.append(P("TurboQuant is a <b>data-oblivious</b> quantizer: it needs no training data, no learned codebooks and "
               "no preprocessing pass over the corpus. Its pipeline is (1) a random rotation of the vector, which makes "
               "the coordinates near-Gaussian and near-independent; (2) a per-coordinate scalar quantizer that is "
               "near distortion-optimal for that known distribution (the MSE variant); and (3) a 1-bit residual sketch "
               "that debiases the inner-product estimate (the inner-product / &quot;prod&quot; variant). Because the same "
               "orthonormal rotation is applied to both queries and documents, estimated inner products preserve "
               "ranking."))
story.append(P("Honest caveat", H2))
story.append(P("There is <b>no official TurboQuant implementation</b>, and <b>Milvus does not support it natively</b>. "
               "Most community ports target LLM KV-cache compression, not vector search. There is also an active "
               "priority dispute between the TurboQuant and RaBitQ authors, and TurboQuant's <i>vector-search</i> "
               "superiority over PQ/RaBitQ is contested (its strongest, uncontested results are for KV-cache). We "
               "therefore treat it as a <b>hypothesis to test</b>, and include Milvus's <font face='Courier'>IVF_RABITQ</font> "
               "(the closest native analogue - also rotation + 1-bit) as the fair baseline."))
story.append(P("Two distinct recall measures", H2))
story.append(P("<b>1. Qrels-based recall</b> (vs. human judgments): nDCG@10 and Recall@10/100 computed against BEIR "
               "qrels using pytrec_eval - the real &quot;did we retrieve relevant documents&quot; quality.", BULLET))
story.append(P("<b>2. ANN recall</b> (vs. exact search): the fraction of the exact full-precision top-k that a "
               "quantized method still returns - the direct &quot;did quantization change which documents we retrieve&quot; "
               "number.", BULLET))
story.append(PageBreak())

# ---- 2. System configuration ---------------------------------------------
story.append(P("2. System Configuration", H1))
story.append(P("All work ran locally on Apple Silicon; no cloud services or external APIs were used for indexing or "
               "search. Embedding inference ran on the integrated GPU via Ollama/Metal."))
story.append(kv_table([
    ("CPU / SoC", "Apple M5 Pro (15 cores, arm64)"),
    ("Memory", "48 GB unified memory"),
    ("GPU", "Apple M5 Pro integrated GPU, Metal 4"),
    ("Disk free", "561 GB"),
    ("OS", "macOS 26.5.1 (build 25F80)"),
    ("Docker", "client 28.2.2 / server 29.5.3, Compose v2.37"),
    ("Vector DB", "milvusdb/milvus:v2.6.13 (standalone: milvus + etcd + minio)"),
    ("Ollama", "0.30.5"),
    ("Python", "3.12.11 (uv-managed venv; system default 3.14 incompatible with beir/pymilvus)"),
    ("Key libraries", "pymilvus 2.6.15, beir 2.x, markitdown, numpy, scipy, reportlab, matplotlib"),
]))
story.append(Spacer(1, 4 * mm))
story.append(P("Note on Python version: the project is pinned to Python 3.12 via a uv virtual environment because "
               "<font face='Courier'>beir</font> and <font face='Courier'>pymilvus</font> do not yet target Python 3.14 "
               "(the machine's system default).", SMALL))
story.append(PageBreak())

# ---- 3. Tools & components -------------------------------------------------
story.append(P("3. Tools &amp; Components - What Was Used and How", H1))
comp = [
    ("Milvus v2.6.13", "Vector database (Docker)",
     "Brought up via docker-compose (milvus + etcd + minio). Used to host the corpus and run the native-quantizer "
     "baselines FLAT, IVF_RABITQ, IVF_PQ (two code-budget configs), IVF_SQ8 and HNSW. v2.6 specifically chosen because "
     "IVF_RABITQ - the closest native analogue to TurboQuant - requires Milvus 2.6+. Corpus row position stored as "
     "integer primary key so search results map directly to the exact-search ground truth."),
    ("Ollama + qwen3-embedding:4b", "Local embedding model (2560-dim)",
     "Selected as the best Ollama model clearly above the 1000-dim requirement (only model already pulled, "
     "nomic-embed-text, was 768-dim). Queries are wrapped with the Qwen3 instruction prefix; passages use no prefix. "
     "Vectors L2-normalized so inner product equals cosine. A retry + per-item fallback wrapper handles the model's "
     "intermittent Ollama backend crashes."),
    ("BEIR (NFCorpus, SciFact)", "Evaluation corpora + qrels",
     "Provide documents, queries and ground-truth relevance judgments. Loaded via the HuggingFace datasets route "
     "(BeIR/* + BeIR/*-qrels) because the canonical TU-Darmstadt zip endpoint was SSL-blocked on this network. "
     "Queries filtered to the judged test set."),
    ("Reference TurboQuant", "From-paper implementation",
     "A correctness-first NumPy implementation of the paper: randomized fast Walsh-Hadamard rotation, Lloyd-Max "
     "optimal scalar quantizer per coordinate, optional 1-bit residual sketch. Swept over 1-4 bits/coord, both mse "
     "and prod variants."),
    ("markitdown", "Document reading + chunking",
     "Microsoft's file-to-markdown converter. Demonstrated on a separate folder of real HTML files (BEIR ships "
     "pre-extracted plain text and cannot exercise markitdown): convert -> sliding-window chunk -> embed -> retrieve."),
    ("uv", "Environment / package manager",
     "Created the Python 3.12 virtual environment and installed all dependencies."),
]
for name, role, how in comp:
    story.append(P(f"{name} <font color='#888888'>- {role}</font>", H2))
    story.append(P(how))
story.append(PageBreak())

# ---- 4. Methodology / pipeline --------------------------------------------
story.append(P("4. Methodology &amp; Pipeline", H1))
story.append(P("Shared pipeline", H2))
story.append(P("1. <b>Load corpus</b> (BEIR via HuggingFace) -> documents, queries, qrels.", BULLET))
story.append(P("2. <b>Embed once</b> with qwen3-embedding:4b and cache to disk (.npy), so every quantization "
               "configuration is scored on the identical vectors and embedding is not repeated.", BULLET))
story.append(P("3. <b>Full-precision exact search</b> (brute-force inner product) -> baseline qrels metrics and the "
               "ground-truth top-k used for ANN recall.", BULLET))
story.append(P("4. <b>Quantize &amp; search</b> with each method/configuration; compute qrels metrics + ANN recall; "
               "log timings, memory, dimensions and compression.", BULLET))
story.append(P("5. The reference TurboQuant sweep and the Milvus native baselines run in one pass; a separate "
               "markitdown demo follows; then a combined summary table is printed.", BULLET))
story.append(P("Reference TurboQuant algorithm", H2))
story.append(P("Per vector x (already unit-norm): (a) pad 2560 -> 4096 and apply a randomized fast Walsh-Hadamard "
               "rotation (random sign flips + FWHT, 3 rounds), an orthonormal O(d log d) transform that preserves norms "
               "and inner products (verified to ~1e-7); (b) standardize coordinates and quantize each with a precomputed "
               "Lloyd-Max optimal codebook for the induced Gaussian (b bits -> 2^b levels); (c) optionally store the "
               "sign of each residual (1 bit) plus a mean-magnitude scale to refine reconstruction (prod variant). "
               "Inner products are estimated from the decoded vectors; because the same orthonormal rotation is "
               "applied to queries, the only error in this estimate is quantization distortion. Note: the paper's "
               "prod variant achieves an <i>unbiased</i> inner-product estimator via a 1-bit QJL transform on the "
               "residual; this reference instead uses the simpler reconstruction-based (plug-in) estimate, which "
               "is consistent but not exactly the paper's estimator. Queries are never quantized (asymmetric "
               "search), matching the <font face='Courier'>rbq_query_bits=0</font> setting used for IVF_RABITQ."))
story.append(P("Index / search configuration (Milvus baselines)", H2))
story.append(P("Metric: inner product (IP) on L2-normalized vectors. IVF indexes use nlist=128 with nprobe=64 (half "
               "the lists) so the coarse quantizer scans most of the corpus and the recall delta vs. FLAT reflects the "
               "<i>quantizer</i> rather than IVF partitioning. HNSW uses M=16, efConstruction=200, search ef=256. "
               "IVF_PQ is run at two budgets: m=16 sub-quantizers (16 code bytes/vec, ~640x - far harsher than any "
               "TurboQuant config) and m=320 (320 code bytes/vec, 32x - byte-comparable to IVF_RABITQ's 1 bit/dim "
               "and TurboQuant b1), both with nbits=8.", SMALL))
story.append(PageBreak())

# ---- 5. Datasets -----------------------------------------------------------
story.append(P("5. Datasets &amp; Embedding Cost", H1))
story.append(make_table(
    ["Dataset", "Documents", "Test queries", "Qrels judgments", "Embed time (passages)*", "Throughput"],
    [
        ["NFCorpus", "3,633", "323", "12,334", "891.5 s (~14.9 min)", "4.1 docs/s"],
        ["SciFact", "5,183", "300", "339", "1,235.5 s (~20.6 min)", "4.2 docs/s"],
    ],
    col_widths=[2.6*cm, 2.3*cm, 2.4*cm, 2.8*cm, 3.6*cm, 2.3*cm]))
story.append(Spacer(1, 2 * mm))
story.append(P("* Embed times/throughput were observed on the console during the one-time initial embedding pass and "
               "are approximate; they are not captured in the JSONL logs (every logged run hit the on-disk embedding "
               "cache, so the logged <font face='Courier'>indexing_time_s</font> there reflects cache-read time).", SMALL))
story.append(Spacer(1, 3 * mm))
story.append(P("NFCorpus (medical IR) is densely judged (~38 relevant docs/query), making nDCG/recall statistically "
               "stable - ideal for detecting the small quality changes quantization causes. SciFact (scientific "
               "claim verification) is sparsely judged (~1.1 relevant docs/query over the 300-query test split) and "
               "serves as the canonical clean sanity check. Embedding is a one-time cost: vectors are "
               "cached, so every subsequent run (all quantization methods, all bit widths) is effectively instant on "
               "the embedding side. Each 2560-dim float32 vector is 10,240 bytes uncompressed."))
story.append(PageBreak())

# ---- 6. Results ------------------------------------------------------------
TQ_COLS = ["Method", "Bits", "Resid.", "Comp.", "Bytes/vec", "nDCG@10", "R@10", "R@100", "ANN@10", "ANN@100", "Quant s", "Search s"]
TQ_W = [3.0*cm, 0.9*cm, 1.0*cm, 1.0*cm, 1.3*cm, 1.3*cm, 1.0*cm, 1.0*cm, 1.1*cm, 1.2*cm, 1.1*cm, 1.2*cm]


def tq_rows(dataset):
    rows = []
    fpr = fp(dataset)
    rows.append(["full_precision", "-", "-", "1.0x", int(fpr.get("bytes_per_vector", 10240)),
                 f"{fpr['ndcg_at_10']:.4f}", f"{fpr['recall_at_10']:.4f}", f"{fpr['recall_at_100']:.4f}",
                 "1.0000", "1.0000", "0.00", f"{fpr['search_time_s']:.3f}"])
    for r in sorted(by(EXP1, dataset, method_prefix="turboquant"),
                    key=lambda r: (r["bits_per_coord"], r.get("residual_1bit"))):
        rows.append([
            r["method"], r["bits_per_coord"], "yes" if r.get("residual_1bit") else "no",
            f"{r['compression_ratio']}x", int(r["bytes_per_vector"]),
            f"{r['ndcg_at_10']:.4f}", f"{r['recall_at_10']:.4f}", f"{r['recall_at_100']:.4f}",
            f"{r['ann_recall_at_10']:.4f}", f"{r['ann_recall_at_100']:.4f}",
            f"{r['quantization_time_s']:.2f}", f"{r['search_time_s']:.3f}"])
    return rows


story.append(P("6. Results", H1))
story.append(P("6.1 Reference TurboQuant - NFCorpus", H2))
story.append(make_table(TQ_COLS, tq_rows("nfcorpus"), TQ_W, font=7))
story.append(Spacer(1, 3 * mm))
story.append(P("6.2 Reference TurboQuant - SciFact", H2))
story.append(make_table(TQ_COLS, tq_rows("scifact"), TQ_W, font=7))
story.append(Spacer(1, 3 * mm))
story.append(P("Across both datasets, qrels metrics (nDCG@10, Recall@100) stay essentially flat from 1x to ~20x "
               "compression. At 300-323 queries, nDCG@10 differences of +-0.003 are well within query-sampling noise - "
               "indeed some quantized configs nominally <i>exceed</i> full precision (e.g. SciFact b3_prod 0.7747 vs "
               "0.7730), which is the tell that these deltas are noise; the correct reading is &quot;statistically "
               "indistinguishable from full precision&quot;, not improvement or degradation. ANN recall (agreement with "
               "exact search) is the sensitive signal: it rises monotonically "
               "with bit budget, and at equal bits the <b>prod variant (1-bit residual) consistently beats mse</b> - "
               "e.g. on NFCorpus, b1_mse@19.8x gives ANN@100=0.862 while b1_prod@9.9x gives 0.925. Quantizing the whole "
               "corpus takes well under one second (data-oblivious, no training).", BODY))
story.append(PageBreak())

# 6.3 Milvus baselines
story.append(P("6.3 Milvus Native Quantizer Baselines", H2))
MV_COLS = ["Dataset", "Index", "Code B/vec", "nDCG@10", "R@10", "R@100", "ANN@10", "ANN@100", "Insert s", "Build s", "Search s", "DB mem MB"]
MV_W = [1.7*cm, 1.9*cm, 1.3*cm, 1.2*cm, 1.0*cm, 1.0*cm, 1.0*cm, 1.1*cm, 1.0*cm, 1.0*cm, 1.1*cm, 1.3*cm]
MV_CODE_BYTES = {"flat": "10,240", "ivf_rabitq": "320", "ivf_sq8": "2,560",
                 "ivf_pq": "16", "ivf_pq_m320": "320", "hnsw": "10,240"}
mv_rows = []
mv_order = ["flat", "ivf_rabitq", "ivf_sq8", "ivf_pq", "ivf_pq_m320", "hnsw"]
for ds in ["nfcorpus", "scifact"]:
    for m in mv_order:
        r = by(EXP1, ds, methods=[m])
        if not r:
            continue
        r = r[0]
        mv_rows.append([ds, m, MV_CODE_BYTES.get(m, "-"), f"{r['ndcg_at_10']:.4f}", f"{r['recall_at_10']:.4f}", f"{r['recall_at_100']:.4f}",
                        f"{r['ann_recall_at_10']:.4f}", f"{r['ann_recall_at_100']:.4f}",
                        f"{r.get('insert_time_s', 0):.2f}", f"{r['index_build_time_s']:.2f}",
                        f"{r['search_time_s']:.4f}", f"{r.get('vectordb_memory_mb', '-')}"])
story.append(make_table(MV_COLS, mv_rows, MV_W, font=7))
story.append(Spacer(1, 2 * mm))
story.append(P("FLAT (exact) matches full precision, confirming the Milvus pipeline. The &quot;Code B/vec&quot; column is "
               "essential context: the quantizers sit at very different compression budgets, so quality is only "
               "comparable at similar bytes/vector. IVF_SQ8 (2,560 B) is nearly lossless. At the ~320-byte budget, "
               "IVF_RABITQ (ANN@100 0.842/0.870) leads IVF_PQ m=320 (0.820/0.812), and both trail TurboQuant b1_mse "
               "(516 B incl. padding, 0.862/0.883). IVF_PQ at m=16 collapses (ANN@100 ~0.49) - but that config stores "
               "only 16 code bytes/vec (~640x), a far harsher budget than anything else here, so its poor showing is "
               "a budget artifact rather than evidence against PQ per se. HNSW (a graph index, not a quantizer) "
               "is essentially lossless but stores full vectors. DB memory is the Milvus container RSS sampled during "
               "the run.", BODY))
story.append(PageBreak())

# ---- 7. Tradeoff analysis with charts -------------------------------------
story.append(P("7. Tradeoff Analysis", H1))
story.append(P("7.1 Compression vs. quality", H2))
story.append(Image(str(chart_compression_vs_ndcg()), width=17 * cm, height=6.8 * cm))
story.append(P("nDCG@10 is remarkably flat across compression ratios for both TurboQuant variants, "
               "tracking the full-precision dashed line down to ~20x. This is the core finding: <b>aggressive "
               "quantization barely touches qrels-based retrieval quality</b>.", SMALL))
story.append(Spacer(1, 3 * mm))
story.append(P("7.2 Effect of the 1-bit residual (mse vs prod)", H2))
story.append(Image(str(chart_bits_vs_annrecall()), width=17 * cm, height=6.8 * cm))
story.append(P("ANN recall@100 (agreement with exact search) rises with bits, and the prod variant's 1-bit residual "
               "sketch lifts it at every bit budget - the residual stage is doing real work, at the cost of one extra "
               "bit per coordinate.", SMALL))
story.append(PageBreak())
story.append(P("7.3 Method comparison", H2))
story.append(Image(str(chart_method_comparison_ndcg()), width=17 * cm, height=7.0 * cm))
story.append(P("nDCG@10 across methods. Bars are labelled with each method's compression ratio - note these are NOT "
               "iso-budget, so read alongside the ANN-recall chart and the byte budgets below.", SMALL))
story.append(Spacer(1, 2 * mm))
story.append(Image(str(chart_method_comparison_ann()), width=17 * cm, height=7.0 * cm))
story.append(P("ANN recall@100 across methods - the sensitive measure of how much each quantizer perturbs the exact "
               "ranking. At a comparable ~320-byte budget, TurboQuant b1 leads IVF_RABITQ, which leads IVF_PQ m=320; "
               "IVF_PQ m=16's collapse is a 16-byte-budget artifact.", SMALL))
story.append(PageBreak())
story.append(P("Key tradeoffs", H2))
story.append(P("<b>Quantization time:</b> the data-oblivious reference quantizes the whole corpus in ~0.6-1.1 s with "
               "no training; Milvus IVF builds take 3-5 s (clustering + index).", BULLET))
story.append(P("<b>Search latency:</b> Milvus indexed search is ~0.2-1.9 ms/query; the reference impl's brute-force "
               "decoded scan is ~130-190 ms for the full query batch (it is correctness-first, not SIMD-optimized).", BULLET))
story.append(P("<b>Compression vs ANN recall:</b> 19.8x (b1_mse) costs ~12-14% ANN@100; 5x (b3_prod) costs only "
               "~2-3%; the prod variant shifts the whole curve up.", BULLET))
story.append(P("<b>Quantizer quality ranking at comparable byte budgets</b> (~320-516 code bytes/vec, ANN@100): "
               "TurboQuant b1 (0.862/0.883) &gt; IVF_RABITQ (0.842/0.870) &gt; IVF_PQ m=320 (0.820/0.812). IVF_SQ8 is "
               "nearly lossless but uses 2,560 bytes. The dramatic IVF_PQ m=16 collapse (ANN@100 ~0.49) reflects its "
               "16-byte (~640x) budget, not PQ's quality at a fair budget.", BULLET))
story.append(P("<b>Memory:</b> a full-precision 2560-d vector is 10,240 bytes; at b1 that drops to ~516-1032 bytes "
               "(reference, incl. padding/residual), an order-of-magnitude saving with near-identical retrieval.", BULLET))
story.append(PageBreak())

# ---- 8. Integrations -------------------------------------------------------
story.append(P("8. Integrations &amp; Data Flow", H1))
story.append(P("The components are wired through a small shared Python layer (common/) so the experiment and the "
               "markitdown demo share configuration, embedding cache, evaluation and logging:"))
flow = [
    ("BEIR (HuggingFace datasets)", "-> common/corpus.py", "downloads/loads corpus, queries, qrels as plain dicts"),
    ("common/corpus.py", "-> common/embed.py", "passages/queries text"),
    ("Ollama (qwen3-embedding:4b)", "<-> common/embed.py", "HTTP /api/embed; vectors cached to embeddings_cache/*.npy"),
    ("embedding cache", "-> exp1, markitdown", "identical vectors reused by all consumers"),
    ("common/evaluate.py", "uses qrels + results", "EvaluateRetrieval (pytrec_eval) + ANN recall vs exact"),
    ("common/milvus_utils.py", "<-> Milvus (gRPC 19530)", "create collection, insert, build index, search"),
    ("common/metrics_logger.py", "-> logs/*.jsonl", "per-run record; Milvus mem via `docker stats`"),
    ("common/summary.py", "<- logs/*.jsonl", "combined before/after table"),
    ("run_all.sh", "orchestrates", "compose up -> embed once -> exp1 -> markitdown -> summary"),
]
story.append(make_table(["Component", "Connection", "Role"],
                        [[a, b, c] for a, b, c in flow],
                        col_widths=[5.0*cm, 4.6*cm, 7.0*cm], font=8))
story.append(Spacer(1, 4 * mm))
story.append(P("Notably, all indexing and search are local: Ollama serves embeddings on localhost, Milvus runs in "
               "Docker, and no document or vector leaves the machine. Embeddings are computed once up front and read "
               "from the on-disk cache by every downstream step.", SMALL))
story.append(PageBreak())

# ---- 9. Findings -----------------------------------------------------------
story.append(P("9. Key Findings &amp; Conclusions", H1))
findings = [
    "TurboQuant keeps qrels-based retrieval quality statistically indistinguishable from full precision even at "
    "~20x compression on both datasets (NFCorpus nDCG@10 0.4019 -> 0.3987 at 19.8x; SciFact 0.7730 -> 0.7662; "
    "deltas of this size are within query-sampling noise at 300-323 queries).",
    "The 1-bit residual ('prod') stage consistently improves ANN recall at the same bit budget - the algorithm's "
    "second stage measurably helps ranking fidelity.",
    "Quantization is effectively free to compute: the whole corpus is quantized in ~1 s with no training pass, "
    "confirming the data-oblivious property in practice.",
    "The result is not an artifact of one implementation: Milvus's IVF_RABITQ - an independent, production-grade "
    "rotation-plus-1-bit quantizer - lands close to the reference TurboQuant at a comparable byte budget "
    "(ANN@100 0.842/0.870 vs 0.862/0.883).",
    "Against Milvus natives at a comparable ~320-516 byte/vec budget, TurboQuant b1 edges out IVF_RABITQ and both "
    "beat IVF_PQ m=320 (0.820/0.812); IVF_SQ8 is nearly lossless at 2,560 bytes. Consistent with the "
    "contested-superiority caveat: TurboQuant is strong, not a step change, for ANN search.",
    "The dominant real cost in this local stack is embedding inference (~4 docs/s on the 4B model), not "
    "quantization or indexing.",
]
for f in findings:
    story.append(P(f"&bull; {f}", BULLET))
story.append(Spacer(1, 3 * mm))
story.append(P("Bottom line", H2))
story.append(P("For a local RAG / vector-search stack on Apple Silicon, TurboQuant-style scalar-plus-residual "
               "quantization is a practical way to cut vector memory by ~10-20x with negligible loss in retrieval "
               "quality, and Milvus's IVF_RABITQ / IVF_SQ8 offer the same benefit natively today."))

# ---- 10. Caveats -----------------------------------------------------------
story.append(P("10. Caveats &amp; Limitations", H1))
caveats = [
    "<b>No official TurboQuant / contested claims:</b> Milvus has no native TurboQuant; the reference impl is "
    "correctness-first and faithful in spirit. TurboQuant's vector-search superiority over RaBitQ is disputed.",
    "<b>Plug-in estimator:</b> the prod variant here estimates inner products from the decoded reconstruction "
    "rather than the paper's unbiased 1-bit QJL estimator, so it is faithful in spirit but not identical.",
    "<b>Reference search is brute-force:</b> exp1 decodes and scans all vectors (no SIMD/ANN structure), so its "
    "search latency is not representative of a production index - only its recall/compression are.",
    "<b>Padding overhead:</b> the Hadamard rotation pads 2560 -> 4096, inflating the reference impl's stored bytes; "
    "compression ratios are reported against the original float32 vector.",
    "<b>Embedding-model fragility:</b> qwen3-embedding:4b crashes intermittently on Ollama (EOF/400); a retry + "
    "per-item fallback was required for reliable indexing.",
    "<b>Scale:</b> results are on few-thousand-document BEIR subsets; behavior at millions of vectors (where IVF "
    "partitioning and disk indexes matter more) was not tested.",
    "<b>markitdown is qualitative:</b> BEIR ships plain text, so markitdown was demonstrated on a separate small "
    "file set and not scored against qrels.",
    "<b>No formal significance testing:</b> qrels metrics are means over 300-323 queries with no confidence "
    "intervals or paired tests; nDCG@10 deltas of +-0.003 between configs should be read as ties. ANN-recall "
    "trends (monotone in bits, prod &gt; mse everywhere) are consistent across both datasets, which is the "
    "stronger evidence.",
    "<b>One PQ tuning point:</b> IVF_PQ was run at m=16 and m=320 only; intermediate budgets and OPQ-style "
    "rotations were not explored, so the PQ comparison is indicative rather than exhaustive.",
]
for c in caveats:
    story.append(P(f"&bull; {c}", BULLET))
story.append(PageBreak())

# ---- Appendix --------------------------------------------------------------
story.append(P("Appendix A - Reproduction", H1))
story.append(P("From the project root (vector_exp/):", SMALL))
repro = ("uv venv --python 3.12<br/>"
         "uv pip install pymilvus numpy scipy psutil pyyaml tabulate ollama \"beir&gt;=2.0\" \"markitdown[all]\"<br/>"
         "ollama pull qwen3-embedding:4b<br/>"
         "docker compose up -d        # Milvus v2.6.13 (requires Docker Desktop running)<br/>"
         "./run_all.sh                # embed once, run exp1, markitdown, summary<br/>"
         "python -m common.summary    # combined before/after table<br/>"
         "python -m report.generate_report   # this PDF")
story.append(Paragraph(repro, ParagraphStyle("code", parent=SMALL, fontName="Courier", fontSize=7.5, leading=12,
                                              backColor=GREY, borderPadding=6, leftIndent=2)))
story.append(Spacer(1, 4 * mm))
story.append(P("Appendix B - Log record schema", H1))
story.append(P("Each run appends one JSON object to logs/&lt;experiment&gt;.jsonl with the fields below. Source files: "
               "logs/exp1.jsonl (30 records), logs/markitdown.jsonl (1).", SMALL))
schema = [
    ("dataset, method, dim", "which corpus, which quantizer/config, embedding dimension"),
    ("rotated_dim, bits_per_coord, residual_1bit", "TurboQuant internals (padded dim, bit budget, residual on/off)"),
    ("compression_ratio, bytes_per_vector", "size reduction vs float32 vector"),
    ("indexing_time_s, quantization_time_s", "embedding/build time and pure quantization time. CAVEAT: on cached "
     "runs (all logged runs) indexing_time_s is the embedding cache-read time, not true embedding time"),
    ("insert_time_s, index_build_time_s, search_time_s", "Milvus insert/build times. UNITS CAVEAT for search_time_s: "
     "per-query mean latency for Milvus rows, but whole-query-batch wall time for exp1 turboquant_* and "
     "full_precision rows (brute-force decoded scan)"),
    ("device_memory_mb, vectordb_memory_mb", "process RSS and Milvus container memory (deltas are noisy; "
     "indicative only)"),
    ("ndcg_at_10, recall_at_10, recall_at_100, map_at_10", "qrels-based metrics (pytrec_eval)"),
    ("ann_recall_at_10, ann_recall_at_100", "agreement with exact full-precision top-k"),
]
story.append(kv_table(schema, col_widths=(6.5 * cm, 10.0 * cm)))

# --------------------------------------------------------------------------
doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4,
                        topMargin=1.8 * cm, bottomMargin=1.6 * cm,
                        leftMargin=2 * cm, rightMargin=2 * cm,
                        title="TurboQuant Vector-Search Quantization Experiment Report",
                        author="Ankur - Shorthills AI")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")
