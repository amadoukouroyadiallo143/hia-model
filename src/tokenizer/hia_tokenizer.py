"""
HIA-Tokenizer: Tokenizer révolutionnaire avec architecture hybride multi-niveaux
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Any
import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class TokenizerConfig:
    """Configuration pour le HIA-Tokenizer"""
    # Vocabulaire
    vocab_size: int = 50000
    byte_vocab_size: int = 256
    special_tokens: List[str] = None
    
    # Compression adaptative
    adaptive_compression: bool = True
    min_compression_ratio: float = 2.0
    max_compression_ratio: float = 8.0
    
    # Granularité
    use_bit_level: bool = True
    use_byte_level: bool = True
    use_char_level: bool = True
    use_subword_level: bool = True
    use_word_level: bool = True
    
    # Performance
    use_gpu: bool = True
    parallel_threads: int = 8
    cache_size: int = 10000
    
    def __post_init__(self):
        if self.special_tokens is None:
            self.special_tokens = ["<pad>", "<unk>", "<s>", "</s>", "<mask>"]


class HIATokenizer:
    """
    Tokenizer révolutionnaire avec architecture hybride multi-niveaux
    
    Innovations:
    - Compression adaptative multi-granularité
    - Parallélisation GPU (BlockBPE)
    - Robustesse universelle
    - Performance ultra-rapide
    """
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        
        # Vocabulaires
        self.vocab = {}
        self.inverse_vocab = {}
        self.special_tokens = {}
        
        # Encodeurs multi-niveaux
        self._init_encoders()
        
        # Métriques de performance
        self.stats = {
            "encode_calls": 0,
            "decode_calls": 0,
            "cache_hits": 0,
            "compression_ratios": []
        }
        
        logger.info(f"🚀 HIA-Tokenizer initialisé avec {len(self.vocab)} tokens")
    
    def _init_encoders(self):
        """Initialise les encodeurs multi-niveaux"""
        from .bit_level_bpe import BitLevelBPE
        from .byte_span_encoder import ByteSpanEncoder
        from .neural_bpe import NeuralBPE
        from .granularity_predictor import GranularityPredictor
        
        # Encodeurs par granularité
        self.bit_encoder = BitLevelBPE() if self.config.use_bit_level else None
        self.byte_encoder = ByteSpanEncoder() if self.config.use_byte_level else None
        self.neural_bpe = NeuralBPE(vocab_size=self.config.vocab_size)
        
        # Prédicteur de granularité optimale
        self.granularity_predictor = GranularityPredictor()
        
        # GPU Engine (si disponible)
        if self.config.use_gpu and torch.cuda.is_available():
            from .gpu_engine import BlockBPEEngine
            self.gpu_engine = BlockBPEEngine()
        else:
            self.gpu_engine = None
            
        # Cache pour accélérer les encodages répétés
        self.cache = {}

    def train(
        self,
        texts: List[str],
        num_merges: Optional[int] = None,
        train_bit_level: bool = False,
        byte_predictor_epochs: int = 0,
        batch_size: int = 32,
    ) -> None:
        """Entraîne les sous-composants et synchronise le vocabulaire principal.

        Args:
            texts: Corpus sous forme de liste de chaînes
            num_merges: Nombre de fusions BPE (None = jusqu'à vocab_size)
            train_bit_level: Si vrai, entraîne BitLevelBPE sur le corpus
            byte_predictor_epochs: Nombre d'époques pour le modèle ByteSpan
            batch_size: Batch size pour l'entraînement byte-level
        """
        # Byte-level predictability model
        if self.config.use_byte_level and byte_predictor_epochs > 0 and self.byte_encoder is not None:
            try:
                self.byte_encoder.train_predictability_model(
                    texts, epochs=byte_predictor_epochs, batch_size=batch_size
                )
            except Exception as exc:
                logger.warning(f"Échec entraînement ByteSpanEncoder: {exc}")

        # Bit-level BPE (optionnel)
        if self.config.use_bit_level and train_bit_level and self.bit_encoder is not None:
            try:
                self.bit_encoder.train(texts)
            except Exception as exc:
                logger.warning(f"Échec entraînement BitLevelBPE: {exc}")

        # Neural BPE principal
        try:
            self.neural_bpe.train(texts, num_merges=num_merges)
        except Exception as exc:
            logger.error(f"Échec entraînement NeuralBPE: {exc}")
            raise

        # Synchronise le vocab principal pour reporting/export
        try:
            self.vocab = dict(self.neural_bpe.vocab)
            self.inverse_vocab = dict(self.neural_bpe.inverse_vocab)
        except Exception:
            pass
    
    def encode(
        self, 
        text: Union[str, List[str]], 
        adaptive: bool = True,
        granularity: Optional[str] = None,
        return_attention_mask: bool = False
    ) -> Union[List[int], Dict[str, torch.Tensor]]:
        """
        Encode le texte en tokens
        
        Args:
            text: Texte à encoder
            adaptive: Utiliser la compression adaptative
            granularity: Granularité forcée ('bit', 'byte', 'char', 'subword', 'word')
            return_attention_mask: Retourner le masque d'attention
            
        Returns:
            Liste de token IDs ou dictionnaire avec tensors
        """
        self.stats["encode_calls"] += 1
        
        # Gestion des listes de textes
        if isinstance(text, list):
            return [self.encode(t, adaptive, granularity, return_attention_mask) for t in text]
        
        # Cache lookup
        cache_key = (text, adaptive, granularity)
        if cache_key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[cache_key]
        
        # Prédiction de la granularité optimale
        if adaptive and granularity is None:
            granularity = self.granularity_predictor.predict(text)
        elif granularity is None:
            granularity = "subword"  # Default
        
        # Encodage selon la granularité
        if granularity == "bit" and self.bit_encoder:
            tokens = self.bit_encoder.encode(text)
        elif granularity == "byte" and self.byte_encoder:
            tokens = self.byte_encoder.encode(text)
        else:
            # Encodage BPE neuronal (default)
            tokens = self.neural_bpe.encode(text)
        
        # Calcul du ratio de compression
        compression_ratio = len(text.encode('utf-8')) / len(tokens) if tokens else 1.0
        self.stats["compression_ratios"].append(compression_ratio)
        
        # Cache du résultat
        if len(self.cache) < self.config.cache_size:
            self.cache[cache_key] = tokens
        
        # Format de retour
        if return_attention_mask:
            return {
                "input_ids": torch.tensor(tokens, dtype=torch.long),
                "attention_mask": torch.ones(len(tokens), dtype=torch.long)
            }
        
        return tokens
    
    def decode(
        self, 
        tokens: Union[List[int], torch.Tensor], 
        skip_special_tokens: bool = True
    ) -> str:
        """
        Décode les tokens en texte
        
        Args:
            tokens: Liste de token IDs ou tensor
            skip_special_tokens: Ignorer les tokens spéciaux
            
        Returns:
            Texte décodé
        """
        self.stats["decode_calls"] += 1
        
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        
        # Utilise le décodeur BPE neuronal par défaut
        return self.neural_bpe.decode(tokens, skip_special_tokens)
    
    def encode_batch(
        self, 
        texts: List[str], 
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_attention_mask: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Encode un batch de textes avec optimisations GPU
        
        Args:
            texts: Liste de textes
            max_length: Longueur max des séquences
            padding: Appliquer le padding
            truncation: Appliquer la troncature
            return_attention_mask: Retourner les masques d'attention
            
        Returns:
            Dictionnaire avec tensors batch
        """
        # GPU acceleration si disponible
        if self.gpu_engine and len(texts) > 10:
            return self.gpu_engine.encode_batch(
                texts, max_length, padding, truncation, return_attention_mask
            )
        
        # Fallback CPU
        encoded = [self.encode(text) for text in texts]
        
        # Déterminer la longueur max
        if max_length is None:
            max_length = max(len(seq) for seq in encoded) if encoded else 0
        
        # Padding et truncation
        input_ids = []
        attention_masks = []
        
        for seq in encoded:
            # Truncation
            if truncation and len(seq) > max_length:
                seq = seq[:max_length]
            
            # Padding
            if padding:
                pad_length = max_length - len(seq)
                seq = seq + [self.get_pad_token_id()] * pad_length
                attention_mask = [1] * len(seq) + [0] * pad_length
            else:
                attention_mask = [1] * len(seq)
            
            input_ids.append(seq)
            attention_masks.append(attention_mask[:max_length])
        
        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long)
        }
        
        if return_attention_mask:
            result["attention_mask"] = torch.tensor(attention_masks, dtype=torch.long)
        
        return result
    
    def get_vocab_size(self) -> int:
        """Retourne la taille du vocabulaire"""
        if self.vocab:
            return len(self.vocab)
        try:
            # Fallback vers NeuralBPE si disponible
            size = self.neural_bpe.get_vocab_size()
            if size:
                return size
        except Exception:
            pass
        return self.config.vocab_size
    
    def get_pad_token_id(self) -> int:
        """Retourne l'ID du token de padding"""
        return self.special_tokens.get("<pad>", 0)
    
    def get_unk_token_id(self) -> int:
        """Retourne l'ID du token unknown"""
        return self.special_tokens.get("<unk>", 1)
    
    def save_pretrained(self, save_directory: str):
        """Sauvegarde le tokenizer"""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarde de la configuration
        config_path = save_path / "tokenizer_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config.__dict__, f, indent=2, ensure_ascii=False)
        
        # Sauvegarde du vocabulaire complet (NeuralBPE + fallback simple)
        try:
            # Exporte NeuralBPE complet (vocab, règles, modèle)
            self.neural_bpe.save_vocab(str(save_path / "neural_bpe.json"))
        except Exception as exc:
            logger.warning(f"Impossible de sauvegarder NeuralBPE: {exc}")
        # Exporte aussi un vocab simple pour compatibilité
        vocab_path = save_path / "vocab.json"
        try:
            with open(vocab_path, 'w', encoding='utf-8') as f:
                json.dump(self.vocab, f, indent=2, ensure_ascii=False)
        except Exception:
            pass
        
        # Sauvegarde des statistiques
        stats_path = save_path / "tokenizer_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            stats = self.stats.copy()
            stats["avg_compression_ratio"] = np.mean(stats["compression_ratios"]) if stats["compression_ratios"] else 0
            del stats["compression_ratios"]  # Trop volumineux
            json.dump(stats, f, indent=2)
        
        logger.info(f"💾 HIA-Tokenizer sauvegardé dans {save_directory}")
    
    @classmethod
    def from_pretrained(cls, load_directory: str) -> "HIATokenizer":
        """Charge un tokenizer pré-entraîné"""
        load_path = Path(load_directory)
        
        # Chargement de la configuration
        config_path = load_path / "tokenizer_config.json"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
                config = TokenizerConfig(**config_dict)
        else:
            config = TokenizerConfig()
        
        # Création du tokenizer
        tokenizer = cls(config)
        
        # Chargement NeuralBPE prioritaire, sinon vocab simple
        nbpe_path = load_path / "neural_bpe.json"
        if nbpe_path.exists():
            try:
                tokenizer.neural_bpe.load_vocab(str(nbpe_path))
                tokenizer.vocab = dict(tokenizer.neural_bpe.vocab)
                tokenizer.inverse_vocab = dict(tokenizer.neural_bpe.inverse_vocab)
            except Exception as exc:
                logger.warning(f"Échec chargement NeuralBPE: {exc}")
        if not tokenizer.vocab:
            vocab_path = load_path / "vocab.json"
            if vocab_path.exists():
                with open(vocab_path, 'r', encoding='utf-8') as f:
                    tokenizer.vocab = json.load(f)
                    tokenizer.inverse_vocab = {v: k for k, v in tokenizer.vocab.items()}
        
        logger.info(f"📂 HIA-Tokenizer chargé depuis {load_directory}")
        return tokenizer
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de performance"""
        stats = self.stats.copy()
        if stats["compression_ratios"]:
            stats["avg_compression_ratio"] = np.mean(stats["compression_ratios"])
            stats["min_compression_ratio"] = np.min(stats["compression_ratios"])
            stats["max_compression_ratio"] = np.max(stats["compression_ratios"])
        
        stats["cache_hit_rate"] = stats["cache_hits"] / max(stats["encode_calls"], 1)
        stats["vocab_size"] = self.get_vocab_size()
        
        return stats
    
    def __repr__(self) -> str:
        return f"HIATokenizer(vocab_size={self.get_vocab_size()}, adaptive={self.config.adaptive_compression})"


def create_hia_tokenizer(
    vocab_size: int = 50000,
    adaptive: bool = True,
    use_gpu: bool = True
) -> HIATokenizer:
    """Factory function pour créer un HIA-Tokenizer"""
    config = TokenizerConfig(
        vocab_size=vocab_size,
        adaptive_compression=adaptive,
        use_gpu=use_gpu and torch.cuda.is_available()
    )
    return HIATokenizer(config)