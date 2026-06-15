"""markitdown demo (separate axis).

BEIR ships pre-extracted plain text, so it does NOT exercise markitdown. This
demo shows the *document-reading + chunking* pipeline on real files:

    real files (HTML/DOCX/PDF/MD)  --markitdown-->  markdown
        --> chunk --> embed (same Ollama model) --> retrieve

It is a qualitative demonstration (chunk stats + sample retrievals), not scored
against qrels. If sample_docs/ is empty, we seed it with a few real HTML files
built from NFCorpus passages so the demo is runnable out of the box.

Usage:  python -m markitdown_demo.run
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from common import config, corpus as corpus_mod, embed, evaluate
from common import metrics_logger as mlog

EXP = "markitdown"
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_docs"
CHUNK_CHARS = 600
CHUNK_OVERLAP = 100


def seed_sample_docs(n: int = 6):
    """If sample_docs/ is empty, write a few real HTML files from NFCorpus."""
    SAMPLE_DIR.mkdir(exist_ok=True)
    if any(SAMPLE_DIR.iterdir()):
        return
    print(f"[{EXP}] seeding {n} sample HTML files from NFCorpus ...")
    corpus, _, _ = corpus_mod.load("nfcorpus")
    for i, (doc_id, doc) in enumerate(corpus.items()):
        if i >= n:
            break
        title = html.escape(doc.get("title") or doc_id)
        body = html.escape(doc.get("text") or "")
        (SAMPLE_DIR / f"{doc_id}.html").write_text(
            f"<html><head><title>{title}</title></head><body>"
            f"<h1>{title}</h1><p>{body}</p></body></html>"
        )


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window chunker over paragraph-joined text."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return [c for c in chunks if c.strip()]


def main():
    from markitdown import MarkItDown

    seed_sample_docs()
    files = sorted(p for p in SAMPLE_DIR.iterdir() if p.is_file())
    print(f"[{EXP}] {len(files)} source files in {SAMPLE_DIR}")

    model, dim = embed.smoke_test()
    md = MarkItDown()

    all_chunks: list[str] = []
    chunk_source: list[str] = []
    mem0 = mlog.device_rss_mb()
    with mlog.Timer() as conv_t:
        for f in files:
            try:
                text = md.convert(str(f)).text_content
            except Exception as e:  # noqa: BLE001
                print(f"[{EXP}] markitdown failed on {f.name}: {e}")
                continue
            cs = chunk_text(text)
            all_chunks.extend(cs)
            chunk_source.extend([f.name] * len(cs))
            print(f"[{EXP}]   {f.name}: {len(text)} chars -> {len(cs)} chunks")

    if not all_chunks:
        print(f"[{EXP}] no chunks produced; aborting.")
        return

    with mlog.Timer() as emb_t:
        chunk_vecs = embed.embed_texts(all_chunks, model=model, is_query=False)

    # qualitative retrieval demo
    sample_queries = ["dietary supplements and cancer risk", "vitamin D and mortality"]
    q_vecs = embed.embed_texts(sample_queries, model=model, is_query=True)
    idx, scores = evaluate.exact_search(chunk_vecs, q_vecs, top_k=3)

    print(f"\n[{EXP}] sample retrievals:")
    for qi, q in enumerate(sample_queries):
        print(f"  Q: {q}")
        for r in range(idx.shape[1]):
            ci = int(idx[qi, r])
            preview = all_chunks[ci][:120].replace("\n", " ")
            print(f"     #{r+1} [{scores[qi, r]:.3f}] ({chunk_source[ci]}) {preview}...")

    sizes = [len(c) for c in all_chunks]
    mlog.log_run(EXP, {
        "method": "markitdown_pipeline", "embed_model": model, "dim": dim,
        "n_files": len(files), "n_chunks": len(all_chunks),
        "avg_chunk_chars": round(float(np.mean(sizes)), 1),
        "convert_time_s": conv_t.elapsed, "embed_time_s": emb_t.elapsed,
        "indexing_time_s": round(conv_t.elapsed + emb_t.elapsed, 3),
        "device_memory_mb": mlog.device_rss_mb(),
        "device_memory_delta_mb": round(mlog.device_rss_mb() - mem0, 1),
    })
    print(f"\n[{EXP}] done: {len(files)} files -> {len(all_chunks)} chunks "
          f"(convert {conv_t.elapsed:.2f}s, embed {emb_t.elapsed:.2f}s)")


if __name__ == "__main__":
    main()
