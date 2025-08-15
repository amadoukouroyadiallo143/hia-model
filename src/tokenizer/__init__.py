"""
HIA-Tokenizer: Révolutionnaire Tokenizer du Futur
================================================

Tokenizer hybride multi-niveaux avec compression adaptative et parallélisation GPU.

Innovations:
- Tokenisation adaptative multi-granularité (bit/byte/char/subword/word)
- Compression dynamique intelligente
- Parallélisation GPU ultra-rapide (BlockBPE)
- Universalité totale (support tous langages)
- Robustesse aux erreurs et au bruit
"""

from .hia_tokenizer import HIATokenizer, TokenizerConfig
from .bit_level_bpe import BitLevelBPE
from .byte_span_encoder import ByteSpanEncoder
from .neural_bpe import NeuralBPE
from .gpu_engine import BlockBPEEngine
from .granularity_predictor import GranularityPredictor

__version__ = "0.1.0"
__author__ = "Hakille Team"

__all__ = [
    "HIATokenizer",
    "TokenizerConfig",
    "BitLevelBPE", 
    "ByteSpanEncoder",
    "NeuralBPE",
    "BlockBPEEngine",
    "GranularityPredictor"
]