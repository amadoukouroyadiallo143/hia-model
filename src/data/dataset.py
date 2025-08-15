"""
Dataset pour HIA-Model
"""

import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class HIADataset(Dataset):
    """Dataset pour l'entraînement HIA-Model"""
    
    def __init__(
        self,
        data_path: str,
        max_length: int = 2048,
        tokenizer_path: Optional[str] = None,
        tokenizer = None,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ):
        self.data_path = Path(data_path)
        self.max_length = max_length
        
        # Chargement du tokenizer
        if tokenizer is not None:
            self.tokenizer = tokenizer
            logger.info("Tokenizer fourni directement")
        elif tokenizer_path:
            from src.tokenizer.hia_tokenizer import HIATokenizer
            self.tokenizer = HIATokenizer.from_pretrained(tokenizer_path)
            logger.info(f"Tokenizer chargé depuis {tokenizer_path}")
        else:
            self.tokenizer = None
            logger.warning("Aucun tokenizer fourni, utilisation de la tokenisation basique")
        
        self.max_samples = max_samples
        self.cache_dir = cache_dir
        
        # Chargement des données
        self.examples = self._load_data()
        
        logger.info(f"Dataset chargé: {len(self.examples)} exemples depuis {data_path}")

    def _load_data(self) -> List[Dict[str, Any]]:
        """Charge les données depuis le fichier"""
        examples = []
        
        if self.data_path.suffix == '.jsonl':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if line.strip():
                        examples.append(json.loads(line))
                        # Limiter le nombre d'exemples si spécifié
                        if self.max_samples and len(examples) >= self.max_samples:
                            break
        
        elif self.data_path.suffix == '.json':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    examples = data
                    # Limiter le nombre d'exemples si spécifié
                    if self.max_samples:
                        examples = examples[:self.max_samples]
                else:
                    examples = [data]
        
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Retourne un exemple tokenisé"""
        example = self.examples[idx]
        
        # Extraction du texte
        if 'text' in example:
            text = example['text']
        elif 'prompt' in example and 'completion' in example:
            text = example['prompt'] + example['completion']
        else:
            # Fallback : prendre la première clé string
            text = next(v for v in example.values() if isinstance(v, str))
        
        # Utiliser le vrai tokenizer si disponible
        if self.tokenizer:
            tokens = self.tokenizer.encode(text)
            if not tokens:
                tokens = [0]  # PAD token
        else:
            tokens = self._simple_tokenize(text)
        
        # Filtrer les tokens hors limites
        if self.tokenizer:
            vocab_size = self.tokenizer.get_vocab_size()
            tokens = [t for t in tokens if 0 <= t < vocab_size]
            if not tokens:
                tokens = [0]  # PAD token
        
        # Troncature et padding à longueur fixe
        original_length = len(tokens)
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            original_length = self.max_length
        elif len(tokens) < self.max_length:
            # Padding avec token PAD (0)
            tokens = tokens + [0] * (self.max_length - len(tokens))
        
        input_ids = torch.tensor(tokens, dtype=torch.long)
        attention_mask = torch.ones(self.max_length, dtype=torch.long)
        
        # Masquer les tokens de padding dans attention_mask
        if original_length < self.max_length:
            attention_mask[original_length:] = 0
        
        return {
            'input_ids': input_ids,
            'labels': input_ids.clone(),  # Pour causal LM
            'attention_mask': attention_mask,
        }

    def _simple_tokenize(self, text: str) -> List[int]:
        """Tokenisation simple - à remplacer par un vrai tokenizer"""
        # Pour le moment, utilise une tokenisation basique
        # TODO: Intégrer un vrai tokenizer (SentencePiece, etc.)
        
        # Conversion en bytes puis en tokens
        tokens = []
        for char in text:
            tokens.append(ord(char) % 32000)  # Map dans le vocabulaire
        
        return tokens[:self.max_length]