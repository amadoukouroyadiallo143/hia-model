"""
HIA-Model v2 : Architecture Hybride Innovante Ultra-Optimisée
Architecture complète avec optimisations avancées
"""

# HIA - Architecture ultra-optimisée
from .architecture import (
    HIAConfig,
    HIAModel,
    HIAForCausalLM,
    RMSNormOptimized,
    DynamicRotaryEmbedding,
    HierarchicalAttention,
    MicroMambaBlock,
    AdaptiveMLPBlock,
    AdaptiveHIALayer,
    ComplexityDetector,
    ExpertRouter,
    MemoryTokens,
    CrossLayerMemory,
    create_hia_model,
    get_efficiency_config
)

# Import du tokenizer HIA
from ..tokenizer import HIATokenizer

__all__ = [
    # HIA - Architecture ultra-optimisée
    "HIAConfig",
    "HIAModel", 
    "HIAForCausalLM",
    "RMSNormOptimized",
    "DynamicRotaryEmbedding",
    "HierarchicalAttention",
    "MicroMambaBlock",
    "AdaptiveMLPBlock",
    "AdaptiveHIALayer",
    "ComplexityDetector",
    "ExpertRouter",
    "MemoryTokens",
    "CrossLayerMemory",
    "create_hia_model",
    "get_efficiency_config",
    
    # Tokenizer HIA
    "HIATokenizer"
]

# Version information
__version__ = "2.0.0"
__author__ = "HIA Team"
__description__ = "Hybrid Innovative Architecture v2 - Ultra-optimized Language Models"

def get_model_info():
    """Retourne les informations sur le modèle HIA v2"""
    return {
        "version": "2.0.0",
        "description": "Architecture ultra-optimisée 75M paramètres",
        "parameters": "75M (-40% vs v1)",
        "features": [
            "MicroMamba", "Hierarchical Attention", "Adaptive Routing",
            "Memory Tokens", "Expert Routing", "Early Exit",
            "Multi-Modal Support", "Speculative Decoding"
        ],
        "config_class": "HIAConfig", 
        "model_class": "HIAForCausalLM"
    }

def create_model(config_path=None, efficiency_mode="balanced", **kwargs):
    """
    Factory function pour créer un modèle HIA v2
    
    Args:
        config_path (str): Chemin vers fichier de configuration
        efficiency_mode (str): "rapid", "balanced", ou "quality"
        **kwargs: Arguments additionnels pour la configuration
    
    Returns:
        HIAForCausalLM: Instance du modèle HIA
    """
    return create_hia_model(config_path, efficiency_mode)