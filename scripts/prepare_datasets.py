#!/usr/bin/env python3
"""
Prépare des datasets compacts et puissants pour HIA-Model.
Télécharge, nettoie et unifie au format {"text": ...} puis écrit data/train.jsonl et data/val.jsonl.
"""
import os
import json
from pathlib import Path
from typing import List, Dict
import random
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger("prepare_datasets")

# Eviter dépendances lourdes si non installées
try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False
    logger.warning("datasets (HF) non disponible. Installez avec: pip install datasets")

DATA_DIR = Path("data")
TRAIN_OUT = DATA_DIR / "train.jsonl"
VAL_OUT = DATA_DIR / "val.jsonl"
random.seed(42)


def to_jsonl(path: Path, rows: List[Dict[str, str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sample_texts(items: List[str], max_items: int) -> List[str]:
    """Échantillonne en mémoire (utilisé quand on a déjà la liste)."""
    items = [t for t in items if isinstance(t, str) and len(t.strip()) > 0]
    random.shuffle(items)
    return items[:max_items]


def stream_collect_texts(ds_iter, to_text_fn, limit: int) -> List[str]:
    """Collecte jusqu'à 'limit' textes depuis un dataset en streaming (sans télécharger tout)."""
    out: List[str] = []
    for ex in ds_iter:
        try:
            txt = to_text_fn(ex)
            if isinstance(txt, str) and txt.strip():
                out.append(txt)
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


def fetch_wikitext2(max_train=5000, max_val=1000):
    if not HF_AVAILABLE:
        return [], []
    tr_it = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
    vl_it = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation", streaming=True)
    to_txt = lambda ex: ex.get("text", "")
    tr = stream_collect_texts(tr_it, to_txt, max_train)
    vl = stream_collect_texts(vl_it, to_txt, max_val)
    return tr, vl


def fetch_tinystories(max_train=8000, max_val=2000):
    if not HF_AVAILABLE:
        return [], []
    try:
        tr_it = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        # TinyStories n'a pas toujours de split validation → on re-sample depuis train pour val légère
        to_txt = lambda ex: ex.get("text", "")
        tr = stream_collect_texts(tr_it, to_txt, max_train + max_val)
        return tr[:max_train], tr[max_train:max_train+max_val]
    except Exception:
        return [], []


def fetch_dolly15k(max_train=12000, max_val=3000):
    if not HF_AVAILABLE:
        return [], []
    it = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    def to_txt(x):
        return (x.get("instruction", "") + "\n\n" + x.get("response", "")).strip()
    all_txt = stream_collect_texts(it, to_txt, max_train + max_val)
    return all_txt[:max_train], all_txt[max_train:max_train+max_val]


def fetch_squad(max_train=8000, max_val=2000):
    if not HF_AVAILABLE:
        return [], []
    tr_it = load_dataset("squad", split="train", streaming=True)
    vl_it = load_dataset("squad", split="validation", streaming=True)
    def to_txt(ex):
        ans = ex.get('answers', {}).get('text', [])
        ans0 = ans[0] if ans else ''
        return f"Context: {ex.get('context','')}\nQuestion: {ex.get('question','')}\nAnswer: {ans0}"
    tr = stream_collect_texts(tr_it, to_txt, max_train)
    vl = stream_collect_texts(vl_it, to_txt, max_val)
    return tr, vl


def fetch_gsm8k(max_train=7000, max_val=500):
    if not HF_AVAILABLE:
        return [], []
    tr_it = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    vl_it = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
    to_txt = lambda x: f"Problem: {x.get('question','')}\nSolution: {x.get('answer','')}"
    tr = stream_collect_texts(tr_it, to_txt, max_train)
    vl = stream_collect_texts(vl_it, to_txt, max_val)
    return tr, vl


def fetch_mbpp(max_train=900, max_val=200):
    if not HF_AVAILABLE:
        return [], []
    it = load_dataset("google-research-datasets/mbpp", split="train", streaming=True)
    to_txt = lambda x: f"Prompt: {x.get('text','')}\nCode: {x.get('code','')}"
    all_txt = stream_collect_texts(it, to_txt, max_train + max_val)
    return all_txt[:max_train], all_txt[max_train:max_train+max_val]


def fetch_xnli_fr(max_train=5000, max_val=1000):
    if not HF_AVAILABLE:
        return [], []
    tr_it = load_dataset("xnli", split="train", streaming=True)
    vl_it = load_dataset("xnli", split="validation", streaming=True)
    def to_txt_fr(x):
        if x.get("language") == "fr":
            return f"Premise: {x.get('premise','')}\nHypothesis: {x.get('hypothesis','')}\nLabel: {x.get('label','')}"
        return ""
    tr = stream_collect_texts(tr_it, to_txt_fr, max_train)
    vl = stream_collect_texts(vl_it, to_txt_fr, max_val)
    return tr, vl


def fetch_allocine(max_train=20000, max_val=5000):
    if not HF_AVAILABLE:
        return [], []
    try:
        tr_it = load_dataset("allocine", split="train", streaming=True)
        vl_it = load_dataset("allocine", split="validation", streaming=True)
        to_txt = lambda x: f"Review: {x.get('review','')}\nLabel: {x.get('label','')}"
        tr = stream_collect_texts(tr_it, to_txt, max_train)
        vl = stream_collect_texts(vl_it, to_txt, max_val)
        return tr, vl
    except Exception:
        return [], []


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_train: List[str] = []
    all_val: List[str] = []

    fetchers = [
        fetch_wikitext2,
        fetch_tinystories,
        fetch_dolly15k,
        fetch_squad,
        fetch_gsm8k,
        fetch_mbpp,
        fetch_xnli_fr,
        fetch_allocine,
    ]

    for fn in fetchers:
        try:
            tr, vl = fn()
            logger.info(f"{fn.__name__}: {len(tr)} train, {len(vl)} val")
            all_train.extend(tr)
            all_val.extend(vl)
        except Exception as e:
            logger.warning(f"Skip {fn.__name__}: {e}")

    # Mélange et découpe raisonnable
    random.shuffle(all_train)
    random.shuffle(all_val)
    # Cap total pour rester léger
    all_train = all_train[:50000]
    all_val = all_val[:5000]

    # Conversion format {"text": ...}
    train_rows = [{"text": t} for t in all_train]
    val_rows = [{"text": t} for t in all_val]

    logger.info(f"Total final: train={len(train_rows)}, val={len(val_rows)}")
    to_jsonl(TRAIN_OUT, train_rows)
    to_jsonl(VAL_OUT, val_rows)
    logger.info(f"Écrits: {TRAIN_OUT} et {VAL_OUT}")


if __name__ == "__main__":
    main()