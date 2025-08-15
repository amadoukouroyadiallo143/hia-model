#!/usr/bin/env python3
"""
Script d'entraînement pour HIA-Tokenizer

Usage:
  python scripts/train_tokenizer.py \
    --data data/train.jsonl \
    --output_dir outputs/hia_tokenizer \
    --vocab_size 50000 \
    --bit_level \
    --byte_epochs 3 \
    --num_merges 20000
"""

import argparse
import json
from pathlib import Path
import logging
from typing import List

from src.tokenizer import HIATokenizer, TokenizerConfig


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("train_tokenizer")


def read_jsonl(path: str, max_samples: int = None) -> List[str]:
    texts = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            try:
                obj = json.loads(line)
                text = obj.get('text') or obj.get('content') or obj.get('input') or ""
                if text:
                    texts.append(text)
            except Exception:
                continue
            if isinstance(max_samples, int) and max_samples > 0 and len(texts) >= max_samples:
                break
    return texts


def parse_args():
    p = argparse.ArgumentParser(description="Entraîne le HIA-Tokenizer sur un corpus JSONL")
    p.add_argument('--data', type=str, required=True, help='Chemin vers data JSONL (un objet par ligne)')
    p.add_argument('--output_dir', type=str, default='outputs/hia_tokenizer', help='Répertoire de sortie')
    p.add_argument('--vocab_size', type=int, default=50000)
    p.add_argument('--num_merges', type=int, default=None, help='Fusions NeuralBPE (None = jusqu\'à vocab_size)')
    p.add_argument('--max_samples', type=int, default=200000, help='Limiter le nombre de lignes chargées')
    p.add_argument('--bit_level', action='store_true', help='Entraîner aussi BitLevelBPE')
    p.add_argument('--byte_epochs', type=int, default=0, help='Époques pour modèle de prédictibilité byte-level')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--use_gpu', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Chargement du corpus depuis {args.data} ...")
    texts = read_jsonl(args.data, max_samples=args.max_samples)
    logger.info(f"Corpus chargé: {len(texts)} textes")

    logger.info("Initialisation du HIA-Tokenizer ...")
    tok_config = TokenizerConfig(
        vocab_size=args.vocab_size,
        adaptive_compression=True,
        use_gpu=args.use_gpu,
    )
    tokenizer = HIATokenizer(tok_config)

    logger.info("Entraînement du tokenizer ...")
    tokenizer.train(
        texts,
        num_merges=args.num_merges,
        train_bit_level=args.bit_level,
        byte_predictor_epochs=args.byte_epochs,
        batch_size=args.batch_size,
    )

    logger.info("Sauvegarde du tokenizer ...")
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Terminé ✅")


if __name__ == '__main__':
    main()

