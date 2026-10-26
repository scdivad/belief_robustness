"""Shared helpers for the neuron and OV-circuit lenses (2026-10-27): a generic text corpus from the local Hugging Face cache (NeelNanda/pile-10k,
offline) and context-window rendering for top-activating examples."""
import glob, os, pathlib
import pandas as pd


def pile_texts(n_docs=1000, min_chars=400):
    """the first n_docs documents of pile-10k with at least min_chars characters (from the cached parquet; no download)"""
    files = sorted(glob.glob(os.path.join(os.environ.get("PILE_DIR", os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")), "datasets--NeelNanda--pile-10k/snapshots/*/data/*.parquet")))
    assert files, "pile-10k parquet not found in the local cache"
    df = pd.read_parquet(files[0]); col = "text" if "text" in df.columns else df.columns[0]
    texts = [t for t in df[col].tolist() if isinstance(t, str) and len(t) >= min_chars]
    return texts[:n_docs]


def window(tok, ids, pos, left=12, right=6):
    """the context around position pos with the token at pos marked by [[ ]]"""
    a, b = max(0, pos - left), min(len(ids), pos + right + 1)
    return (tok.decode(ids[a:pos]) + "[[" + tok.decode(ids[pos:pos + 1]) + "]]" + tok.decode(ids[pos + 1:b])).replace("\n", "⏎")
