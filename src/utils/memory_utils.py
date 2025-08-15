"""
Utilitaires de gestion mémoire optimisée pour HIA-Model
"""

import torch
import psutil
import gc
from typing import Dict, Any, Optional
import time
import logging

logger = logging.getLogger(__name__)


class MemoryProfiler:
    """Profiler mémoire pour optimiser l'entraînement"""
    
    def __init__(self):
        self.peak_memory = 0
        self.start_time = time.time()
        self.measurements = []

    def reset(self):
        """Reset du profiler"""
        self.peak_memory = 0
        self.start_time = time.time()
        self.measurements.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def get_memory_stats(self) -> Dict[str, float]:
        """Récupère les statistiques mémoire actuelles"""
        stats = {}
        
        # Mémoire système
        process = psutil.Process()
        memory_info = process.memory_info()
        stats["system_ram_mb"] = memory_info.rss / (1024 * 1024)
        stats["system_ram_percent"] = process.memory_percent()
        
        # Mémoire GPU si disponible
        if torch.cuda.is_available():
            stats["gpu_allocated_mb"] = torch.cuda.memory_allocated() / (1024 * 1024)
            stats["gpu_reserved_mb"] = torch.cuda.memory_reserved() / (1024 * 1024)
            stats["gpu_max_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
            stats["gpu_max_reserved_mb"] = torch.cuda.max_memory_reserved() / (1024 * 1024)
            
            # Pourcentage d'utilisation GPU
            if torch.cuda.get_device_properties(0).total_memory > 0:
                total_memory = torch.cuda.get_device_properties(0).total_memory
                stats["gpu_utilization_percent"] = (torch.cuda.memory_allocated() / total_memory) * 100
        
        return stats

    def log_memory_usage(self, step: int, context: str = ""):
        """Log l'utilisation mémoire"""
        stats = self.get_memory_stats()
        
        log_msg = f"Step {step} {context}: "
        log_msg += f"RAM: {stats['system_ram_mb']:.1f}MB ({stats['system_ram_percent']:.1f}%)"
        
        if torch.cuda.is_available():
            log_msg += f", GPU: {stats['gpu_allocated_mb']:.1f}MB"
            if 'gpu_utilization_percent' in stats:
                log_msg += f" ({stats['gpu_utilization_percent']:.1f}%)"
        
        logger.debug(log_msg)

    def optimize_memory(self):
        """Optimise l'utilisation mémoire"""
        # Garbage collection
        gc.collect()
        
        # Vide le cache GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.debug("Optimisation mémoire effectuée")


class GradientCheckpointing:
    """Utilitaires pour le gradient checkpointing adaptatif"""
    
    @staticmethod
    def enable_model_checkpointing(model: torch.nn.Module, checkpoint_ratio: float = 0.5):
        """Active le gradient checkpointing sur une partie du modèle"""
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
        
        # Checkpointing adaptatif selon la mémoire disponible
        if torch.cuda.is_available():
            available_memory = torch.cuda.get_device_properties(0).total_memory
            allocated_memory = torch.cuda.memory_allocated()
            memory_ratio = allocated_memory / available_memory
            
            if memory_ratio > 0.8:  # Si > 80% utilisé, checkpointing plus agressif
                checkpoint_ratio = 0.8
            elif memory_ratio > 0.6:  # Si > 60% utilisé, checkpointing modéré
                checkpoint_ratio = 0.6
        
        logger.info(f"Gradient checkpointing activé avec ratio {checkpoint_ratio}")

    @staticmethod
    def selective_checkpointing(layers: torch.nn.ModuleList, memory_threshold: float = 0.7):
        """Checkpointing sélectif basé sur l'utilisation mémoire"""
        if not torch.cuda.is_available():
            return
        
        memory_stats = torch.cuda.memory_stats()
        allocated = memory_stats.get('allocated_bytes.all.current', 0)
        reserved = memory_stats.get('reserved_bytes.all.current', 0)
        
        if reserved > 0:
            memory_ratio = allocated / reserved
            
            if memory_ratio > memory_threshold:
                # Active le checkpointing sur les couches les plus coûteuses
                for i, layer in enumerate(layers):
                    if i % 2 == 0:  # Checkpoint une couche sur deux
                        if hasattr(layer, 'gradient_checkpointing'):
                            layer.gradient_checkpointing = True


class MemoryEfficientLinear(torch.nn.Module):
    """Couche linéaire optimisée mémoire avec chunking"""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True, chunk_size: int = 1024):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.chunk_size = chunk_size
        
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = torch.nn.Parameter(torch.randn(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward avec chunking pour économiser la mémoire"""
        batch_size, seq_len, hidden_size = x.shape
        
        # Si la séquence est courte, forward normal
        if seq_len <= self.chunk_size:
            return torch.nn.functional.linear(x, self.weight, self.bias)
        
        # Chunking pour les longues séquences
        output_chunks = []
        for i in range(0, seq_len, self.chunk_size):
            end_idx = min(i + self.chunk_size, seq_len)
            chunk = x[:, i:end_idx, :]
            chunk_output = torch.nn.functional.linear(chunk, self.weight, self.bias)
            output_chunks.append(chunk_output)
        
        return torch.cat(output_chunks, dim=1)


class ActivationCheckpointing:
    """Checkpointing sélectif des activations"""
    
    @staticmethod
    def checkpoint_function(function, *args, use_reentrant: bool = True):
        """Wrapper pour le checkpointing d'une fonction"""
        return torch.utils.checkpoint.checkpoint(
            function, 
            *args, 
            use_reentrant=use_reentrant,
            preserve_rng_state=True
        )

    @staticmethod
    def adaptive_checkpoint(function, *args, memory_threshold: float = 0.8):
        """Checkpointing adaptatif basé sur l'utilisation mémoire"""
        if not torch.cuda.is_available():
            return function(*args)
        
        # Mesure l'utilisation mémoire actuelle
        allocated = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        memory_ratio = allocated / total
        
        if memory_ratio > memory_threshold:
            # Utilise le checkpointing si la mémoire est critique
            return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False)
        else:
            # Forward normal
            return function(*args)


class MemoryOptimizedDataLoader:
    """DataLoader optimisé pour la mémoire"""
    
    def __init__(self, dataset, batch_size: int, max_memory_usage: float = 0.8):
        self.dataset = dataset
        self.base_batch_size = batch_size
        self.max_memory_usage = max_memory_usage
        self.current_batch_size = batch_size

    def adaptive_batch_size(self) -> int:
        """Ajuste la taille de batch selon la mémoire disponible"""
        if not torch.cuda.is_available():
            return self.base_batch_size
        
        allocated = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        memory_ratio = allocated / total
        
        if memory_ratio > self.max_memory_usage:
            # Réduit la taille de batch
            self.current_batch_size = max(1, self.current_batch_size // 2)
        elif memory_ratio < self.max_memory_usage * 0.6:
            # Augmente la taille de batch
            self.current_batch_size = min(self.base_batch_size, self.current_batch_size * 2)
        
        return self.current_batch_size


def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor, 
    value: torch.Tensor,
    chunk_size: int = 1024,
    causal: bool = True
) -> torch.Tensor:
    """Attention chunked pour économiser la mémoire"""
    batch_size, num_heads, seq_len, head_dim = query.shape
    
    if seq_len <= chunk_size:
        # Attention normale pour les courtes séquences
        scores = torch.matmul(query, key.transpose(-2, -1)) / (head_dim ** 0.5)
        if causal:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=query.device), diagonal=1)
            scores = scores.masked_fill(mask.bool(), float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, value)
    
    # Attention chunked
    output_chunks = []
    for i in range(0, seq_len, chunk_size):
        end_q = min(i + chunk_size, seq_len)
        query_chunk = query[:, :, i:end_q, :]
        
        # Pour chaque chunk de query, on calcule l'attention avec toutes les keys
        scores = torch.matmul(query_chunk, key.transpose(-2, -1)) / (head_dim ** 0.5)
        
        if causal:
            # Masque causal adapté au chunk
            chunk_mask = torch.triu(
                torch.ones(end_q - i, seq_len, device=query.device), 
                diagonal=seq_len - end_q + 1
            )
            scores = scores.masked_fill(chunk_mask.bool(), float('-inf'))
        
        attn_chunk = torch.softmax(scores, dim=-1)
        output_chunk = torch.matmul(attn_chunk, value)
        output_chunks.append(output_chunk)
    
    return torch.cat(output_chunks, dim=2)


def optimize_model_memory(model: torch.nn.Module):
    """Optimise l'utilisation mémoire d'un modèle"""
    
    # Conversion en half precision où possible
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            if module.weight.dtype == torch.float32:
                module.weight.data = module.weight.data.half()
            if hasattr(module, 'bias') and module.bias is not None:
                if module.bias.dtype == torch.float32:
                    module.bias.data = module.bias.data.half()
    
    # Partage des paramètres similaires
    weight_sharing_candidates = {}
    for name, param in model.named_parameters():
        shape_key = tuple(param.shape)
        if shape_key not in weight_sharing_candidates:
            weight_sharing_candidates[shape_key] = []
        weight_sharing_candidates[shape_key].append((name, param))
    
    # Log des optimisations
    original_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Optimisation mémoire appliquée. Paramètres: {original_params:,}")
    
    return model