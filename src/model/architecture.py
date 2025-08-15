"""
HIA-Model v2 : Architecture Hybride Innovante Optimisée
Combine MicroMamba + Hierarchical Attention + Adaptive Features + Multi-Modal Support
Version ultra-optimisée 75M paramètres avec fonctionnalités avancées
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List, Union
import math
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class HIAConfig:
    """Configuration pour le modèle HIA"""
    # Architecture de base optimisée
    vocab_size: int = 3261
    hidden_size: int = 512          # Réduit pour efficacité
    num_layers: int = 24            # Réduit mais optimisé
    num_attention_heads: int = 8    # Réduit
    num_key_value_heads: int = 2    # GQA agressif
    intermediate_size: int = 1024   # Réduit
    max_position_embeddings: int = 16384
    
    # Configuration Mamba optimisée
    mamba_d_state: int = 12
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    
    # Configuration Attention hiérarchique
    sliding_window_size: int = 1024
    hierarchical_levels: int = 3
    dynamic_window: bool = True
    memory_tokens: int = 64
    
    # Ratios architecture adaptative
    mamba_ratio: float = 0.6
    attention_ratio: float = 0.3
    mlp_ratio: float = 0.1
    adaptive_routing: bool = True
    
    # Optimisations
    attn_impl: str = "hierarchical_sdpa"
    rope_theta: float = 10000.0
    rope_scaling: str = "dynamic"
    layer_norm_epsilon: float = 1e-5
    use_cache: bool = True
    tie_word_embeddings: bool = True
    
    # Nouvelles fonctionnalités v2
    complexity_detection: bool = True
    expert_routing: bool = True
    early_exit: bool = True
    cross_layer_sharing: bool = True
    
    # Optimisations mémoire
    low_rank_decomposition: bool = True
    dynamic_sparsity: float = 0.1
    shared_embeddings: bool = True
    gradient_checkpointing: str = "selective"
    activation_checkpointing: bool = True
    
    # Support multi-modal
    multimodal_support: bool = True
    visual_tokens: bool = True
    audio_tokens: bool = True
    code_tokens: bool = True
    structured_tokens: bool = True
    
    # Efficiency features
    speculative_decoding: bool = True
    parallel_sampling: int = 4
    cache_compression: str = "adaptive"
    early_exit_threshold: float = 0.95
    
    # Modes d'efficacité
    efficiency_mode: str = "balanced"  # rapid/balanced/quality


class RMSNormOptimized(nn.Module):
    """RMS Normalization optimisée avec cache et fusion"""
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.hidden_size = hidden_size
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        # Optimisation: éviter la conversion si déjà en float32
        if hidden_states.dtype != torch.float32:
            hidden_states = hidden_states.to(torch.float32)
        
        # Optimisation: calcul vectorisé
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        
        return (self.weight * hidden_states).to(input_dtype)


class DynamicRotaryEmbedding(nn.Module):
    """Rotary Embedding avec scaling adaptatif et cache optimisé"""
    def __init__(self, dim: int, max_position_embeddings: int = 16384, 
                 base: float = 10000.0, scaling: str = "dynamic"):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.scaling = scaling
        
        # Précalcul optimisé des fréquences
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # Cache multi-niveau
        self._cache = {}
        
    def _get_scaling_factor(self, seq_len: int) -> float:
        """Calcule le facteur de scaling adaptatif"""
        if self.scaling == "dynamic" and seq_len > self.max_position_embeddings:
            return seq_len / self.max_position_embeddings
        return 1.0
        
    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        device = x.device
        scaling_factor = self._get_scaling_factor(seq_len)
        cache_key = (str(device), seq_len, scaling_factor)
        
        if cache_key in self._cache:
            return self._cache[cache_key]
            
        # Calcul avec scaling adaptatif
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        if scaling_factor != 1.0:
            t = t / scaling_factor
            
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        
        # Cache avec limite de taille
        if len(self._cache) < 10:  # Limite cache
            self._cache[cache_key] = (cos, sin)
            
        return cos, sin


def apply_rotary_pos_emb_optimized(q: torch.Tensor, k: torch.Tensor, 
                                 cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Version optimisée de l'application RoPE avec fusion d'opérations"""
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    
    # Ensure proper broadcasting
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    
    # Fusion des opérations pour meilleure performance
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    
    return q_embed, k_embed


class ComplexityDetector(nn.Module):
    """Détecteur de complexité de séquence pour routage adaptatif"""
    def __init__(self, hidden_size: int, window_size: int = 64):
        super().__init__()
        self.window_size = window_size
        self.complexity_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 3),  # Simple/Moyen/Complexe
            nn.Softmax(dim=-1)
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Analyse par fenêtres glissantes
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        if seq_len <= self.window_size:
            # Séquence courte: analyse globale
            complexity = self.complexity_head(hidden_states.mean(dim=1))
        else:
            # Séquence longue: analyse par fenêtres
            num_windows = seq_len // self.window_size
            windows = hidden_states[:, :num_windows * self.window_size].view(
                batch_size, num_windows, self.window_size, hidden_size
            )
            window_complexities = self.complexity_head(windows.mean(dim=2))
            complexity = window_complexities.mean(dim=1)
            
        return complexity


class ExpertRouter(nn.Module):
    """Routeur d'experts pour architecture adaptative"""
    def __init__(self, hidden_size: int, num_experts: int = 3):
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.Linear(hidden_size, num_experts)
        self.load_balancing = True
        
    def forward(self, hidden_states: torch.Tensor, complexity_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Calcul des poids de routage
        routing_weights = F.softmax(self.gate(hidden_states.mean(dim=1)), dim=-1)
        
        # Combinaison avec scores de complexité
        if complexity_scores is not None:
            routing_weights = 0.7 * routing_weights + 0.3 * complexity_scores
            
        # Load balancing
        if self.load_balancing and self.training:
            # Encourager distribution équilibrée
            balance_loss = torch.var(routing_weights.mean(dim=0))
            return routing_weights, balance_loss
            
        return routing_weights, torch.tensor(0.0, device=hidden_states.device)


class MemoryTokens(nn.Module):
    """Tokens de mémoire pour contexte long"""
    def __init__(self, hidden_size: int, num_memory_tokens: int = 64):
        super().__init__()
        self.num_memory_tokens = num_memory_tokens
        self.memory_embeddings = nn.Parameter(torch.randn(num_memory_tokens, hidden_size) * 0.02)
        self.memory_gate = nn.Linear(hidden_size, 1)
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Expansion des memory tokens pour le batch
        memory_tokens = self.memory_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Gating adaptatif basé sur le contexte
        context_vector = hidden_states.mean(dim=1, keepdim=True)
        gate = torch.sigmoid(self.memory_gate(context_vector))
        memory_tokens = memory_tokens * gate
        
        # Concaténation avec les tokens d'entrée
        return torch.cat([memory_tokens, hidden_states], dim=1)


class HierarchicalAttention(nn.Module):
    """Attention hiérarchique multi-échelle"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.hierarchical_levels = config.hierarchical_levels
        self.dynamic_window = config.dynamic_window
        
        # Projections avec décomposition low-rank si activée
        if config.low_rank_decomposition:
            rank = max(self.hidden_size // 8, 32)
            self.q_proj = nn.Sequential(
                nn.Linear(self.hidden_size, rank, bias=False),
                nn.Linear(rank, self.num_heads * self.head_dim, bias=False)
            )
            self.k_proj = nn.Sequential(
                nn.Linear(self.hidden_size, rank, bias=False),
                nn.Linear(rank, self.num_key_value_heads * self.head_dim, bias=False)
            )
            self.v_proj = nn.Sequential(
                nn.Linear(self.hidden_size, rank, bias=False),
                nn.Linear(rank, self.num_key_value_heads * self.head_dim, bias=False)
            )
        else:
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
            
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # Rotary embedding dynamique
        self.rotary_emb = DynamicRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            scaling=config.rope_scaling
        )
        
        # Attention hiérarchique multi-niveau
        self.level_projections = nn.ModuleList([
            nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            for _ in range(self.hierarchical_levels)
        ])
        
        # Sparsité dynamique
        if config.dynamic_sparsity > 0:
            self.sparsity_threshold = config.dynamic_sparsity
        else:
            self.sparsity_threshold = None
            
    def _apply_dynamic_sparsity(self, attn_weights: torch.Tensor) -> torch.Tensor:
        """Applique la sparsité dynamique aux poids d'attention - VERSION CORRIGÉE"""
        if self.sparsity_threshold is None or not self.training:
            return attn_weights
            
        # CORRECTION: S'assurer que le tensor est en float pour quantile
        original_dtype = attn_weights.dtype
        if attn_weights.dtype not in [torch.float32, torch.float64]:
            attn_weights_float = attn_weights.float()
        else:
            attn_weights_float = attn_weights
            
        # Calcul du seuil adaptatif avec gestion des cas limites
        try:
            flattened = attn_weights_float.flatten()
            if flattened.numel() == 0:
                return attn_weights
                
            threshold = torch.quantile(flattened, self.sparsity_threshold)
            
            # Application du masque de sparsité
            sparse_mask = attn_weights_float > threshold
            result = attn_weights_float * sparse_mask
            
            # Retour au type original
            return result.to(original_dtype)
            
        except Exception as e:
            # Fallback sécurisé en cas d'erreur
            print(f"Sparsity fallback: {e}")
            return attn_weights
        
    def _hierarchical_attention(self, hidden_states: torch.Tensor, level: int) -> torch.Tensor:
        """Attention à un niveau hiérarchique spécifique"""
        # Projection spécifique au niveau
        if level < len(self.level_projections):
            hidden_states = self.level_projections[level](hidden_states)
            
        # Fenêtre adaptative selon le niveau
        window_size = self.config.sliding_window_size // (2 ** level)
        window_size = max(window_size, 32)  # Fenêtre minimum
        
        return hidden_states, window_size
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        
        bsz, q_len, _ = hidden_states.size()
        
        # Projections Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape pour multi-head
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # Rotary embedding dynamique
        cos, sin = self.rotary_emb(value_states, q_len)
        query_states, key_states = apply_rotary_pos_emb_optimized(query_states, key_states, cos, sin)
        
        # Gestion du cache KV
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
            
        past_key_value = (key_states, value_states) if use_cache else None
        
        # Grouped Query Attention
        if self.num_heads != self.num_key_value_heads:
            key_states = key_states.repeat_interleave(self.num_heads // self.num_key_value_heads, dim=1)
            value_states = value_states.repeat_interleave(self.num_heads // self.num_key_value_heads, dim=1)
        
        # Attention hiérarchique multi-niveau
        attn_outputs = []
        for level in range(self.hierarchical_levels):
            level_hidden, window_size = self._hierarchical_attention(hidden_states, level)
            
            # Attention avec fenêtre adaptative
            attn_output = self._sliding_window_attention(
                query_states, key_states, value_states, 
                attention_mask, window_size
            )
            attn_outputs.append(attn_output)
        
        # Fusion des niveaux hiérarchiques
        if len(attn_outputs) > 1:
            attn_output = torch.stack(attn_outputs).mean(dim=0)
        else:
            attn_output = attn_outputs[0]
        
        # Sparsité dynamique
        if self.sparsity_threshold is not None:
            attn_output = self._apply_dynamic_sparsity(attn_output)
        
        # Output projection
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, past_key_value
    
    def _sliding_window_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        window_size: int = None
    ) -> torch.Tensor:
        """Attention avec fenêtre glissante optimisée"""
        if window_size is None:
            window_size = self.config.sliding_window_size
            
        bsz, num_heads, q_len, head_dim = query.shape
        kv_seq_len = key.shape[-2]
        
        # Construction du masque de fenêtre glissante
        sliding_mask = None
        if q_len > window_size:
            sliding_mask = torch.triu(
                torch.ones(q_len, kv_seq_len, device=query.device, dtype=torch.bool),
                diagonal=kv_seq_len - q_len + window_size + 1
            )
            sliding_mask = sliding_mask | torch.tril(
                torch.ones(q_len, kv_seq_len, device=query.device, dtype=torch.bool),
                diagonal=kv_seq_len - q_len - window_size
            )
            sliding_mask = sliding_mask.unsqueeze(0).unsqueeze(1)
        
        # Fusion des masques
        combined_mask = sliding_mask
        if attention_mask is not None:
            attn_mask_bool = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            if combined_mask is not None:
                combined_mask = combined_mask | attn_mask_bool
            else:
                combined_mask = attn_mask_bool
        
        # SDPA optimisé
        try:
            if combined_mask is not None:
                # Ajustement des dimensions du masque
                if combined_mask.shape[-1] != kv_seq_len:
                    if combined_mask.shape[-1] < kv_seq_len:
                        pad_size = kv_seq_len - combined_mask.shape[-1]
                        padding = torch.zeros(*combined_mask.shape[:-1], pad_size, 
                                            device=combined_mask.device, dtype=combined_mask.dtype)
                        combined_mask = torch.cat([combined_mask, padding], dim=-1)
                    else:
                        combined_mask = combined_mask[..., :kv_seq_len]
                
                if combined_mask.dim() == 4:
                    combined_mask = combined_mask.expand(bsz, num_heads, q_len, kv_seq_len)
            
            attn_output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=combined_mask, dropout_p=0.0, is_causal=False
            )
        except Exception:
            # Fallback vers attention naïve
            attn_weights = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(head_dim)
            if combined_mask is not None:
                attn_weights = attn_weights.masked_fill(combined_mask, float('-inf'))
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_output = torch.matmul(attn_weights, value)
        
        return attn_output


class MicroMambaBlock(nn.Module):
    """Version ultra-optimisée du bloc Mamba"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.expand = config.mamba_expand
        self.d_inner = int(self.expand * self.hidden_size)
        
        # Optimisation: utilisation de groupes convolutionnels
        self.in_proj = nn.Linear(self.hidden_size, self.d_inner * 2, bias=False)
        
        # Convolution dépthwise séparable pour efficacité
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            bias=False,
            groups=self.d_inner,  # Depthwise
            padding=self.d_conv - 1,
        )
        
        # Optimisation des projections SSM
        if config.low_rank_decomposition:
            rank = max(self.d_inner // 4, 16)
            self.x_proj = nn.Sequential(
                nn.Linear(self.d_inner, rank, bias=False),
                nn.Linear(rank, self.d_state * 2, bias=False)
            )
            self.dt_proj = nn.Sequential(
                nn.Linear(self.d_inner, rank, bias=True),
                nn.Linear(rank, self.d_state, bias=False)
            )
        else:
            self.x_proj = nn.Linear(self.d_inner, self.d_state * 2, bias=False)
            self.dt_proj = nn.Linear(self.d_inner, self.d_state, bias=True)
        
        # Paramètres SSM optimisés
        A = torch.eye(self.d_state) * 0.9 + 0.05 * torch.randn(self.d_state, self.d_state)
        self.A_log = nn.Parameter(torch.log(torch.abs(A) + 1e-8))
        self.D = nn.Parameter(torch.ones(self.d_inner) * 0.05)
        
        # Projection état optimisée
        self.x_to_state_proj = nn.Linear(self.d_inner, self.d_state, bias=False)
        self.out_proj = nn.Linear(self.d_inner, self.hidden_size, bias=False)
        
        # Cache pour optimiser les calculs répétitifs
        self._state_cache = None
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Projection d'entrée optimisée
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        
        # Convolution 1D avec gestion optimisée du padding
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seq_len]
        x = x.transpose(1, 2)
        
        # Activation SiLU fusionnée
        x = F.silu(x)
        
        # Paramètres SSM avec optimisations
        dt_B_C = self.x_proj(x)
        dt = self.dt_proj(x)
        B, C = dt_B_C.split(self.d_state, dim=-1)
        
        # State Space computation optimisé
        y = self._selective_scan_optimized(x, dt, B, C)
        
        # Gating final avec fusion
        output = self.out_proj(y * F.silu(z))
        
        return output
    
    def _selective_scan_optimized(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor
    ) -> torch.Tensor:
        """Version optimisée du scan sélectif avec cache et vectorisation"""
        batch_size, seq_len, d_inner = x.shape
        
        # Paramètres discretisés optimisés
        A = -torch.exp(self.A_log.float())[:self.d_state, :self.d_state]
        
        # Optimisation: calcul vectorisé quand possible
        if seq_len <= 64:  # Séquences courtes: calcul parallèle
            return self._parallel_scan(x, dt, B, C, A)
        else:  # Séquences longues: scan séquentiel optimisé
            return self._sequential_scan_optimized(x, dt, B, C, A)
    
    def _parallel_scan(self, x, dt, B, C, A):
        """Calcul parallèle pour séquences courtes"""
        batch_size, seq_len, d_inner = x.shape
        
        # Projection vers l'espace d'état
        x_state = self.x_to_state_proj(x)  # (B, L, d_state)
        
        # Calcul matriciel parallèle
        dt_clamped = torch.clamp(dt, -5, 5)
        A_discrete = torch.exp(dt_clamped.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        
        # Convolution avec les paramètres B
        state_updates = B * x_state
        
        # Application récursive simplifiée
        outputs = []
        h = torch.zeros(batch_size, self.d_state, device=x.device, dtype=x.dtype)
        
        for i in range(seq_len):
            h = h * A_discrete[:, i].mean(dim=-1, keepdim=True) + state_updates[:, i]
            y_t = torch.sum(C[:, i] * h, dim=-1, keepdim=True)
            y_t = y_t.expand(-1, d_inner) + self.D * x[:, i]
            outputs.append(y_t)
        
        return torch.stack(outputs, dim=1)
    
    def _sequential_scan_optimized(self, x, dt, B, C, A):
        """Scan séquentiel optimisé pour séquences longues"""
        batch_size, seq_len, d_inner = x.shape
        
        # Initialisation optimisée
        h = torch.zeros(batch_size, self.d_state, device=x.device, dtype=x.dtype)
        outputs = torch.zeros_like(x)
        
        # Projection une seule fois
        x_proj = self.x_to_state_proj(x)
        
        # Scan optimisé par chunks
        chunk_size = 32
        for start_idx in range(0, seq_len, chunk_size):
            end_idx = min(start_idx + chunk_size, seq_len)
            chunk_len = end_idx - start_idx
            
            for i in range(start_idx, end_idx):
                local_i = i - start_idx
                
                # Paramètres pour ce timestep
                dt_i = torch.clamp(dt[:, i], -5, 5)
                B_i = B[:, i]
                C_i = C[:, i]
                x_i = x[:, i]
                x_proj_i = x_proj[:, i]
                
                # Mise à jour d'état optimisée
                A_discrete = torch.exp(dt_i.mean(dim=-1, keepdim=True) * A.diagonal())
                h = h * A_discrete.unsqueeze(-1) + 0.1 * B_i * x_proj_i
                h = torch.clamp(h, -10, 10)
                
                # Sortie
                y_state = torch.sum(C_i * h, dim=-1)  # [batch, d_state]
                # Projection vers d_inner si nécessaire
                if y_state.size(-1) != d_inner:
                    y_state = y_state.sum(dim=-1, keepdim=True).expand(-1, d_inner)
                outputs[:, i] = y_state + self.D * x_i
        
        return outputs


class AdaptiveMLPBlock(nn.Module):
    """MLP adaptatif avec experts spécialisés"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.expert_routing = config.expert_routing
        
        if self.expert_routing:
            # Experts spécialisés
            self.experts = nn.ModuleDict({
                'simple': self._create_expert(config, 'simple'),
                'complex': self._create_expert(config, 'complex'),
                'mixed': self._create_expert(config, 'mixed')
            })
            self.router = ExpertRouter(config.hidden_size, len(self.experts))
        else:
            # MLP standard optimisé
            self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
            self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
            self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
    
    def _create_expert(self, config: HIAConfig, expert_type: str):
        """Crée un expert spécialisé selon le type"""
        if expert_type == 'simple':
            # Expert simple: architecture réduite
            intermediate_size = self.intermediate_size // 2
        elif expert_type == 'complex':
            # Expert complexe: architecture étendue
            intermediate_size = self.intermediate_size * 2
        else:  # mixed
            intermediate_size = self.intermediate_size
        
        return nn.ModuleDict({
            'gate_proj': nn.Linear(self.hidden_size, intermediate_size, bias=False),
            'up_proj': nn.Linear(self.hidden_size, intermediate_size, bias=False),
            'down_proj': nn.Linear(intermediate_size, self.hidden_size, bias=False)
        })
    
    def forward(self, x: torch.Tensor, complexity_scores: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.expert_routing and complexity_scores is not None:
            return self._expert_forward(x, complexity_scores)
        else:
            return self._standard_forward(x)
    
    def _standard_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward standard avec SwiGLU"""
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        intermediate = F.silu(gate) * up
        return self.down_proj(intermediate)
    
    def _expert_forward(self, x: torch.Tensor, complexity_scores: torch.Tensor) -> torch.Tensor:
        """Forward avec routage d'experts"""
        routing_weights, balance_loss = self.router(x, complexity_scores)
        
        expert_outputs = {}
        for expert_name, expert in self.experts.items():
            gate = expert['gate_proj'](x)
            up = expert['up_proj'](x)
            intermediate = F.silu(gate) * up
            expert_outputs[expert_name] = expert['down_proj'](intermediate)
        
        # Combinaison pondérée des sorties d'experts
        output = torch.zeros_like(x)
        for i, (expert_name, expert_output) in enumerate(expert_outputs.items()):
            weight = routing_weights[:, i].unsqueeze(-1).unsqueeze(-1)
            output += weight * expert_output
        
        return output


class AdaptiveHIALayer(nn.Module):
    """Couche HIA adaptative avec détection de complexité et routage d'experts"""
    def __init__(self, config: HIAConfig, layer_type: str, layer_idx: int):
        super().__init__()
        self.layer_type = layer_type
        self.layer_idx = layer_idx
        self.config = config
        self.hidden_size = config.hidden_size
        
        # Normalisation optimisée
        self.input_layernorm = RMSNormOptimized(config.hidden_size, eps=config.layer_norm_epsilon)
        
        # Détecteur de complexité
        if config.complexity_detection:
            self.complexity_detector = ComplexityDetector(config.hidden_size)
        else:
            self.complexity_detector = None
        
        # Composant principal selon le type
        if layer_type == "mamba":
            self.main_component = MicroMambaBlock(config)
        elif layer_type == "attention":
            self.main_component = HierarchicalAttention(config)
        elif layer_type == "mlp":
            self.main_component = AdaptiveMLPBlock(config)
        else:
            raise ValueError(f"Type de couche non reconnu: {layer_type}")
        
        # Post-normalisation et MLP pour couches non-Mamba
        if layer_type != "mamba":
            self.post_attention_layernorm = RMSNormOptimized(config.hidden_size, eps=config.layer_norm_epsilon)
            self.mlp = AdaptiveMLPBlock(config)
        
        # Early exit head si activé
        if config.early_exit and layer_idx > config.num_layers // 2:
            self.early_exit_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.early_exit_threshold = config.early_exit_threshold
        else:
            self.early_exit_head = None
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]], Optional[torch.Tensor]]:
        
        # Détection de complexité
        complexity_scores = None
        if self.complexity_detector is not None:
            complexity_scores = self.complexity_detector(hidden_states)
        
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # Application du composant principal avec checkpointing sélectif
        if self.layer_type == "mamba":
            if (self.config.gradient_checkpointing == "selective" and 
                self.training and hidden_states.requires_grad):
                hidden_states = checkpoint(self.main_component, hidden_states)
            else:
                hidden_states = self.main_component(hidden_states)
            past_key_value = None
        elif self.layer_type == "attention":
            hidden_states, past_key_value = self.main_component(
                hidden_states, attention_mask, position_ids, past_key_value, use_cache
            )
        else:  # mlp
            if (self.config.gradient_checkpointing == "selective" and 
                self.training and hidden_states.requires_grad):
                hidden_states = checkpoint(self.main_component, hidden_states, complexity_scores)
            else:
                hidden_states = self.main_component(hidden_states, complexity_scores)
            past_key_value = None
        
        # Connexion résiduelle
        hidden_states = residual + hidden_states
        
        # Deuxième sous-couche pour attention et mlp
        if self.layer_type != "mamba":
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states, complexity_scores)
            hidden_states = residual + hidden_states
        
        # Early exit si activé et confiant
        early_exit_logits = None
        if (self.early_exit_head is not None and not self.training and 
            complexity_scores is not None):
            # Vérifier si le modèle est confiant (complexité faible)
            confidence = complexity_scores[:, 0].mean()  # Score "simple"
            if confidence > self.early_exit_threshold:
                early_exit_logits = self.early_exit_head(hidden_states)
        
        return hidden_states, past_key_value, early_exit_logits


class CrossLayerMemory(nn.Module):
    """Système de mémoire cross-layer pour partage de contexte"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.memory_size = config.memory_tokens
        self.compression_ratio = 4
        
        # Mémoire partagée entre couches
        self.shared_memory = nn.Parameter(
            torch.zeros(self.memory_size, self.hidden_size)
        )
        
        # Mécanisme de compression/décompression
        compressed_size = self.hidden_size // self.compression_ratio
        self.compress = nn.Linear(self.hidden_size, compressed_size)
        self.decompress = nn.Linear(compressed_size, self.hidden_size)
        
        # Mécanisme d'attention pour la mémoire
        self.memory_attention = nn.MultiheadAttention(
            self.hidden_size, num_heads=4, batch_first=True
        )
        
    def update_memory(self, hidden_states: torch.Tensor, layer_idx: int):
        """Met à jour la mémoire partagée"""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Compression du contexte
        compressed = self.compress(hidden_states.mean(dim=1))
        decompressed = self.decompress(compressed)
        
        # Mise à jour progressive de la mémoire
        update_weight = 0.1 + 0.05 * layer_idx  # Plus de mise à jour dans les couches profondes
        memory_idx = layer_idx % self.memory_size
        self.shared_memory.data[memory_idx] = (
            (1 - update_weight) * self.shared_memory.data[memory_idx] + 
            update_weight * decompressed.mean(dim=0)
        )
    
    def retrieve_memory(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Récupère des informations de la mémoire"""
        batch_size = hidden_states.shape[0]
        
        # Expansion de la mémoire pour le batch
        memory_expanded = self.shared_memory.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Attention entre état actuel et mémoire
        attended_memory, _ = self.memory_attention(
            hidden_states, memory_expanded, memory_expanded
        )
        
        return attended_memory


class HIAModel(nn.Module):
    """Modèle HIA v2 complet avec toutes les optimisations"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        
        # Embeddings avec support multi-modal
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Tokens spéciaux multi-modaux si activés
        if config.multimodal_support:
            self.visual_token_embedding = nn.Embedding(1, config.hidden_size) if config.visual_tokens else None
            self.audio_token_embedding = nn.Embedding(1, config.hidden_size) if config.audio_tokens else None
            self.code_token_embedding = nn.Embedding(1, config.hidden_size) if config.code_tokens else None
            self.structured_token_embedding = nn.Embedding(1, config.hidden_size) if config.structured_tokens else None
        
        # Memory tokens pour contexte long
        if config.memory_tokens > 0:
            self.memory_tokens = MemoryTokens(config.hidden_size, config.memory_tokens)
        else:
            self.memory_tokens = None
        
        # Cross-layer memory si activé
        if config.cross_layer_sharing:
            self.cross_layer_memory = CrossLayerMemory(config)
        else:
            self.cross_layer_memory = None
        
        # Détermination de l'architecture adaptative
        layer_types = self._determine_adaptive_architecture(config)
        
        # Couches du modèle
        self.layers = nn.ModuleList([
            AdaptiveHIALayer(config, layer_type, i) 
            for i, layer_type in enumerate(layer_types)
        ])
        
        # Normalisation finale
        self.norm = RMSNormOptimized(config.hidden_size, eps=config.layer_norm_epsilon)
        
        # LM Head avec partage d'embeddings si configuré
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialisation des poids optimisée
        self._init_weights()
    
    def _init_weights(self):
        """Initialisation optimisée des poids"""
        # Initialisation spéciale pour embeddings
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        
        # Initialisation pour couches spécifiques
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _determine_adaptive_architecture(self, config: HIAConfig) -> List[str]:
        """Détermine l'architecture adaptative optimisée"""
        total_layers = config.num_layers
        
        # Calcul adaptatif des ratios
        num_mamba = int(total_layers * config.mamba_ratio)
        num_attention = int(total_layers * config.attention_ratio)
        num_mlp = total_layers - num_mamba - num_attention
        
        # Stratégie de placement optimisée pour v2
        layer_types = []
        
        # Pattern optimisé: alternance intelligente
        for i in range(total_layers):
            # Couches d'attention régulièrement espacées
            if i % 6 == 0 and len([t for t in layer_types if t == "attention"]) < num_attention:
                layer_types.append("attention")
            # Couches MLP pour diversité
            elif i % 12 == 11 and len([t for t in layer_types if t == "mlp"]) < num_mlp:
                layer_types.append("mlp")
            # Mamba par défaut
            else:
                layer_types.append("mamba")
        
        # Ajustement final pour respecter les ratios exacts
        current_counts = {
            "mamba": layer_types.count("mamba"),
            "attention": layer_types.count("attention"),
            "mlp": layer_types.count("mlp")
        }
        
        target_counts = {
            "mamba": num_mamba,
            "attention": num_attention,
            "mlp": num_mlp
        }
        
        # Correction des écarts
        for layer_type, target in target_counts.items():
            while current_counts[layer_type] > target:
                # Trouver une position à convertir
                idx = layer_types.index(layer_type)
                # Convertir vers le type le plus déficitaire
                deficit_type = min(target_counts.keys(), 
                                 key=lambda x: current_counts[x] - target_counts[x])
                layer_types[idx] = deficit_type
                current_counts[layer_type] -= 1
                current_counts[deficit_type] += 1
        
        return layer_types
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        token_type_ids: Optional[torch.LongTensor] = None,  # Pour multi-modal
    ) -> Dict[str, Any]:
        
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        
        # Embeddings avec support multi-modal
        hidden_states = self.embed_tokens(input_ids)
        
        # Ajout des embeddings multi-modaux si spécifiés
        if token_type_ids is not None and self.config.multimodal_support:
            hidden_states = self._add_multimodal_embeddings(hidden_states, token_type_ids)
        
        # Ajout des memory tokens si activés
        if self.memory_tokens is not None:
            hidden_states = self.memory_tokens(hidden_states)
            # Ajustement du masque d'attention pour inclure les memory tokens
            if attention_mask is not None:
                memory_mask = torch.ones(
                    attention_mask.shape[0], self.config.memory_tokens,
                    device=attention_mask.device, dtype=attention_mask.dtype
                )
                attention_mask = torch.cat([memory_mask, attention_mask], dim=1)
        
        # Préparation du cache
        if use_cache and past_key_values is None:
            past_key_values = [None] * len(self.layers)
        
        next_cache = [] if use_cache else None
        all_hidden_states = [] if output_hidden_states else None
        early_exit_triggered = False
        
        # Passage dans les couches avec optimisations
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            
            # Mise à jour de la mémoire cross-layer
            if self.cross_layer_memory is not None:
                self.cross_layer_memory.update_memory(hidden_states, i)
                # Récupération du contexte de la mémoire
                memory_context = self.cross_layer_memory.retrieve_memory(hidden_states)
                hidden_states = hidden_states + 0.1 * memory_context
            
            past_key_value = past_key_values[i] if past_key_values is not None else None
            
            # Forward de la couche
            hidden_states, past_key_value, early_exit_logits = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            
            # Gestion early exit
            if early_exit_logits is not None and not self.training:
                # Sortie précoce si confiant
                early_exit_triggered = True
                break
            
            if use_cache:
                next_cache.append(past_key_value)
        
        # Normalisation finale
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        return {
            "last_hidden_state": hidden_states,
            "past_key_values": next_cache,
            "hidden_states": all_hidden_states,
            "early_exit_triggered": early_exit_triggered,
        }
    
    def _add_multimodal_embeddings(self, hidden_states: torch.Tensor, token_type_ids: torch.LongTensor) -> torch.Tensor:
        """Ajoute les embeddings multi-modaux selon les types de tokens"""
        # Type 0: text (défaut), Type 1: visual, Type 2: audio, Type 3: code, Type 4: structured
        
        if self.visual_token_embedding is not None:
            visual_mask = (token_type_ids == 1)
            if visual_mask.any():
                visual_emb = self.visual_token_embedding(torch.zeros_like(token_type_ids[visual_mask]))
                hidden_states[visual_mask] += visual_emb
        
        if self.audio_token_embedding is not None:
            audio_mask = (token_type_ids == 2)
            if audio_mask.any():
                audio_emb = self.audio_token_embedding(torch.zeros_like(token_type_ids[audio_mask]))
                hidden_states[audio_mask] += audio_emb
        
        if self.code_token_embedding is not None:
            code_mask = (token_type_ids == 3)
            if code_mask.any():
                code_emb = self.code_token_embedding(torch.zeros_like(token_type_ids[code_mask]))
                hidden_states[code_mask] += code_emb
        
        if self.structured_token_embedding is not None:
            struct_mask = (token_type_ids == 4)
            if struct_mask.any():
                struct_emb = self.structured_token_embedding(torch.zeros_like(token_type_ids[struct_mask]))
                hidden_states[struct_mask] += struct_emb
        
        return hidden_states
    
    def get_input_embeddings(self):
        return self.embed_tokens
    
    def set_input_embeddings(self, value):
        self.embed_tokens = value


class HIAForCausalLM(nn.Module):
    """HIA v2 Model pour la génération de texte causal avec toutes les optimisations"""
    def __init__(self, config: HIAConfig):
        super().__init__()
        self.config = config
        self.model = HIAModel(config)
        
        # Compilation optionnelle optimisée
        if getattr(config, "use_compile", False):
            try:
                compile_mode = getattr(config, "compile_mode", "default")
                self.model = torch.compile(self.model, mode=compile_mode, dynamic=True)
            except Exception as e:
                print(f"⚠️ Compilation failed: {e}")
        
        # LM Head avec partage d'embeddings
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Support pour décodage spéculatif
        if config.speculative_decoding:
            self.draft_model = self._create_draft_model()
        else:
            self.draft_model = None
    
    def _create_draft_model(self):
        """Crée un modèle draft simplifié pour le décodage spéculatif"""
        draft_config = HIAConfig(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size // 2,
            num_layers=self.config.num_layers // 4,
            num_attention_heads=self.config.num_attention_heads // 2,
            num_key_value_heads=self.config.num_key_value_heads,
        )
        return HIAModel(draft_config)
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
    ) -> Dict[str, Any]:
        
        # Forward du modèle
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            token_type_ids=token_type_ids,
        )
        
        hidden_states = outputs["last_hidden_state"]
        
        # Calcul des logits avec optimisations
        if self.config.tie_word_embeddings:
            # Partage de poids optimisé
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)
        
        # Calcul de la loss avec label smoothing optionnel
        loss = None
        if labels is not None:
            # S'assurer que les séquences ont la même longueur
            min_len = min(logits.size(1) - 1, labels.size(1) - 1)
            shift_logits = logits[..., :min_len, :].contiguous()
            shift_labels = labels[..., 1:min_len+1].contiguous()
            
            # Masquer les tokens de padding (-100)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.0)
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
        
        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": outputs["past_key_values"],
            "hidden_states": outputs["hidden_states"],
            "early_exit_triggered": outputs.get("early_exit_triggered", False),
        }
    
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_length: int = 100,
        max_new_tokens: Optional[int] = None,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        num_beams: int = 1,
        **kwargs
    ) -> torch.LongTensor:
        """Génération optimisée avec support décodage spéculatif et parallèle"""
        
        # Paramètres par défaut
        if pad_token_id is None:
            pad_token_id = 0
        if eos_token_id is None:
            eos_token_id = 1
        
        # Calcul de la longueur cible
        if max_new_tokens is not None:
            max_length = input_ids.shape[1] + max_new_tokens
        
        # Masque d'attention initial
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        # Génération selon la méthode choisie
        if self.config.speculative_decoding and self.draft_model is not None:
            return self._speculative_generate(
                input_ids, attention_mask, max_length, temperature, top_k, top_p,
                repetition_penalty, pad_token_id, eos_token_id, use_cache
            )
        elif self.config.parallel_sampling > 1 and do_sample:
            return self._parallel_generate(
                input_ids, attention_mask, max_length, temperature, top_k, top_p,
                repetition_penalty, pad_token_id, eos_token_id, use_cache
            )
        else:
            return self._standard_generate(
                input_ids, attention_mask, max_length, do_sample, temperature,
                top_k, top_p, repetition_penalty, pad_token_id, eos_token_id, use_cache
            )
    
    def _standard_generate(
        self, input_ids, attention_mask, max_length, do_sample, temperature,
        top_k, top_p, repetition_penalty, pad_token_id, eos_token_id, use_cache
    ):
        """Génération standard optimisée"""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        past_key_values = None
        
        # Cache de compression adaptatif
        if self.config.cache_compression == "adaptive":
            cache_compression_ratio = 1
        
        for step in range(max_length - input_ids.shape[1]):
            # Forward pass avec optimisations
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                return_dict=True
            )
            
            logits = outputs["logits"]
            past_key_values = outputs["past_key_values"]
            
            # Early exit si déclenché
            if outputs.get("early_exit_triggered", False):
                break
            
            # Traitement des logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Optimisations de sampling
            next_token_logits = self._apply_sampling_optimizations(
                next_token_logits, input_ids, top_k, top_p, repetition_penalty, pad_token_id
            )
            
            # Sampling
            if do_sample:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Mise à jour des séquences
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)
            
            # Compression adaptative du cache
            if (self.config.cache_compression == "adaptive" and 
                step % 16 == 15 and past_key_values is not None):
                past_key_values = self._compress_cache(past_key_values)
            
            # Vérification de fin
            if eos_token_id in next_token:
                break
        
        return input_ids
    
    def _speculative_generate(
        self, input_ids, attention_mask, max_length, temperature, top_k, top_p,
        repetition_penalty, pad_token_id, eos_token_id, use_cache
    ):
        """Génération avec décodage spéculatif"""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        past_key_values = None
        draft_past_key_values = None
        
        lookahead_steps = 4  # Nombre de tokens spéculatifs
        
        for step in range(max_length - input_ids.shape[1]):
            # Phase 1: Génération spéculative avec modèle draft
            draft_tokens = []
            draft_input_ids = input_ids.clone()
            draft_attention_mask = attention_mask.clone()
            
            for lookahead in range(lookahead_steps):
                draft_outputs = self.draft_model(
                    input_ids=draft_input_ids,
                    attention_mask=draft_attention_mask,
                    past_key_values=draft_past_key_values,
                    use_cache=use_cache,
                )
                
                draft_logits = draft_outputs["last_hidden_state"]
                draft_logits = F.linear(draft_logits, self.model.embed_tokens.weight)
                
                next_token_logits = draft_logits[:, -1, :] / temperature
                next_token_logits = self._apply_sampling_optimizations(
                    next_token_logits, draft_input_ids, top_k, top_p, repetition_penalty, pad_token_id
                )
                
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                draft_tokens.append(next_token)
                draft_input_ids = torch.cat([draft_input_ids, next_token], dim=-1)
                draft_attention_mask = torch.cat([draft_attention_mask, torch.ones_like(next_token)], dim=-1)
            
            # Phase 2: Vérification avec modèle principal
            verification_input = torch.cat([input_ids] + draft_tokens, dim=-1)
            verification_mask = torch.cat([attention_mask] + [torch.ones_like(t) for t in draft_tokens], dim=-1)
            
            outputs = self.forward(
                input_ids=verification_input,
                attention_mask=verification_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            
            logits = outputs["logits"]
            past_key_values = outputs["past_key_values"]
            
            # Vérification de la qualité des prédictions
            accepted_tokens = 0
            for i, draft_token in enumerate(draft_tokens):
                token_logits = logits[:, input_ids.shape[1] + i - 1, :] / temperature
                token_logits = self._apply_sampling_optimizations(
                    token_logits, verification_input[:, :input_ids.shape[1] + i], 
                    top_k, top_p, repetition_penalty, pad_token_id
                )
                
                probs = F.softmax(token_logits, dim=-1)
                acceptance_prob = probs.gather(1, draft_token).squeeze()
                
                if torch.rand(1, device=device) < acceptance_prob:
                    accepted_tokens += 1
                else:
                    break
            
            # Acceptation des tokens validés
            if accepted_tokens > 0:
                accepted_draft = draft_tokens[:accepted_tokens]
                input_ids = torch.cat([input_ids] + accepted_draft, dim=-1)
                attention_mask = torch.cat([attention_mask] + [torch.ones_like(t) for t in accepted_draft], dim=-1)
            
            # Si aucun token accepté, génération normale
            if accepted_tokens == 0:
                next_token_logits = logits[:, -1, :] / temperature
                next_token_logits = self._apply_sampling_optimizations(
                    next_token_logits, input_ids, top_k, top_p, repetition_penalty, pad_token_id
                )
                
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)
            
            # Vérification de fin
            if eos_token_id in input_ids[:, -accepted_tokens-1:]:
                break
        
        return input_ids
    
    def _parallel_generate(
        self, input_ids, attention_mask, max_length, temperature, top_k, top_p,
        repetition_penalty, pad_token_id, eos_token_id, use_cache
    ):
        """Génération avec échantillonnage parallèle"""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        num_parallel = self.config.parallel_sampling
        
        # Expansion pour échantillonnage parallèle
        expanded_input_ids = input_ids.repeat_interleave(num_parallel, dim=0)
        expanded_attention_mask = attention_mask.repeat_interleave(num_parallel, dim=0)
        past_key_values = None
        
        for step in range(max_length - input_ids.shape[1]):
            outputs = self.forward(
                input_ids=expanded_input_ids,
                attention_mask=expanded_attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            
            logits = outputs["logits"]
            past_key_values = outputs["past_key_values"]
            
            next_token_logits = logits[:, -1, :] / temperature
            
            # Application des filtres de sampling
            for i in range(0, expanded_input_ids.shape[0], num_parallel):
                batch_logits = next_token_logits[i:i+num_parallel]
                batch_input_ids = expanded_input_ids[i:i+num_parallel]
                
                batch_logits = self._apply_sampling_optimizations(
                    batch_logits, batch_input_ids, top_k, top_p, repetition_penalty, pad_token_id
                )
                next_token_logits[i:i+num_parallel] = batch_logits
            
            # Sampling parallèle
            probs = F.softmax(next_token_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)
            
            # Mise à jour
            expanded_input_ids = torch.cat([expanded_input_ids, next_tokens], dim=-1)
            expanded_attention_mask = torch.cat([expanded_attention_mask, torch.ones_like(next_tokens)], dim=-1)
            
            # Vérification de fin
            if eos_token_id in next_tokens:
                break
        
        # Sélection des meilleures séquences (score de vraisemblance)
        sequences = expanded_input_ids.view(batch_size, num_parallel, -1)
        
        # Calcul des scores pour chaque séquence
        scores = []
        for b in range(batch_size):
            batch_scores = []
            for p in range(num_parallel):
                seq = sequences[b, p]
                # Score simple basé sur la longueur et la diversité
                length_penalty = len(seq) ** 0.6
                diversity_penalty = len(set(seq.tolist())) / len(seq)
                score = length_penalty * diversity_penalty
                batch_scores.append(score)
            scores.append(batch_scores)
        
        # Sélection des meilleures séquences
        best_sequences = []
        for b in range(batch_size):
            best_idx = torch.argmax(torch.tensor(scores[b]))
            best_sequences.append(sequences[b, best_idx])
        
        return torch.stack(best_sequences)
    
    def _apply_sampling_optimizations(
        self, logits, input_ids, top_k, top_p, repetition_penalty, pad_token_id
    ):
        """Applique les optimisations de sampling"""
        # Top-k filtering
        if top_k > 0:
            top_k_logits, top_k_indices = torch.topk(logits, top_k)
            logits = torch.full_like(logits, float('-inf'))
            logits.scatter_(1, top_k_indices, top_k_logits)
        
        # Top-p (nucleus) sampling
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
        
        # Répétition penalty optimisé
        if repetition_penalty != 1.0:
            for i in range(logits.shape[0]):
                # Historique récent pour pénalité
                recent_tokens = input_ids[i, -50:] if input_ids.shape[1] > 50 else input_ids[i]
                for token in set(recent_tokens.tolist()):
                    if token != pad_token_id:
                        logits[i, token] /= repetition_penalty
        
        return logits
    
    def _compress_cache(self, past_key_values):
        """Compression adaptative du cache KV"""
        if past_key_values is None:
            return None
        
        compressed_cache = []
        for layer_cache in past_key_values:
            if layer_cache is not None:
                key_states, value_states = layer_cache
                # Compression simple: garde seulement les 75% derniers tokens
                seq_len = key_states.shape[2]
                keep_len = int(seq_len * 0.75)
                if seq_len > 128:  # Seulement si assez long
                    key_states = key_states[:, :, -keep_len:]
                    value_states = value_states[:, :, -keep_len:]
                compressed_cache.append((key_states, value_states))
            else:
                compressed_cache.append(None)
        
        return compressed_cache
    
    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, use_cache=None, **kwargs
    ):
        """Prépare les inputs pour la génération optimisée"""
        if past_key_values:
            input_ids = input_ids[:, -1:]
        
        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -1].unsqueeze(-1)
        
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }
    
    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        """Réordonne le cache pour beam search"""
        reordered_past = ()
        for layer_past in past_key_values:
            if layer_past is not None:
                reordered_past += (
                    tuple(past_state.index_select(0, beam_idx) for past_state in layer_past),
                )
            else:
                reordered_past += (None,)
        return reordered_past


# Fonctions utilitaires pour l'efficacité
def get_efficiency_config(mode: str = "balanced") -> HIAConfig:
    """Retourne une configuration optimisée selon le mode d'efficacité"""
    base_config = HIAConfig()
    
    if mode == "rapid":
        base_config.early_exit_threshold = 0.9
        base_config.dynamic_sparsity = 0.2
        base_config.num_layers = 18
        base_config.hidden_size = 384
        base_config.speculative_decoding = True
        base_config.parallel_sampling = 2
    elif mode == "quality":
        base_config.early_exit_threshold = 0.99
        base_config.dynamic_sparsity = 0.05
        base_config.num_layers = 28
        base_config.hidden_size = 640
        base_config.speculative_decoding = False
        base_config.parallel_sampling = 1
    # mode == "balanced" uses default values
    
    return base_config


def create_hia_model(config_path: str = None, efficiency_mode: str = "balanced") -> HIAForCausalLM:
    """Crée un modèle HIA avec la configuration spécifiée"""
    if config_path is not None:
        # Charger depuis fichier de config
        import yaml
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        model_config = config_dict.get("model", {})
        config = HIAConfig(**model_config)
    else:
        # Configuration par défaut selon le mode d'efficacité
        config = get_efficiency_config(efficiency_mode)
    
    return HIAForCausalLM(config)