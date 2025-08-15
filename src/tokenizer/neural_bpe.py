"""
Neural BPE: BPE amélioré avec apprentissage neuronal des fusions optimales
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
import logging
from collections import defaultdict, Counter
import json
import re

logger = logging.getLogger(__name__)


class MergeOptimizer(nn.Module):
    """
    Réseau neuronal pour optimiser les décisions de fusion BPE
    """
    
    def __init__(self, vocab_size: int = 256, embed_dim: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # Embeddings pour les tokens
        self.token_embedding = nn.Embedding(vocab_size + 1000, embed_dim)  # Extra space for new tokens
        
        # Réseau pour évaluer la qualité d'une fusion
        self.merge_evaluator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Réseau pour prédire l'utilité future d'un token
        self.utility_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1)
        )
    
    def forward(self, token1_ids: torch.Tensor, token2_ids: torch.Tensor) -> torch.Tensor:
        """
        Évalue la qualité d'une fusion entre des paires de tokens
        
        Args:
            token1_ids: IDs des premiers tokens de chaque paire
            token2_ids: IDs des seconds tokens de chaque paire
            
        Returns:
            Scores de qualité pour chaque fusion (0-1)
        """
        # Embeddings des tokens
        emb1 = self.token_embedding(token1_ids)  # (batch, embed_dim)
        emb2 = self.token_embedding(token2_ids)  # (batch, embed_dim)
        
        # Concatène les embeddings
        pair_embedding = torch.cat([emb1, emb2], dim=-1)  # (batch, embed_dim * 2)
        
        # Évalue la qualité de la fusion
        merge_score = self.merge_evaluator(pair_embedding)  # (batch, 1)
        
        return merge_score.squeeze(-1)  # (batch,)


class NeuralBPE:
    """
    BPE neuronal qui optimise les fusions via un réseau de neurones
    """
    
    def __init__(self, vocab_size: int = 50000, use_neural_optimization: bool = True):
        self.vocab_size = vocab_size
        self.use_neural_optimization = use_neural_optimization
        
        # Vocabulaires
        self.vocab = {}  # token_string -> token_id
        self.inverse_vocab = {}  # token_id -> token_string
        self.token_counter = 0
        
        # Règles de fusion BPE
        self.merge_rules = []  # Liste de (token1, token2) -> nouveau_token
        self.merge_priorities = {}  # Priorités neuronales des fusions
        
        # Modèle neuronal pour optimiser les fusions
        if use_neural_optimization:
            self.merge_optimizer = MergeOptimizer()
            self.optimizer = torch.optim.AdamW(self.merge_optimizer.parameters(), lr=1e-3)
        else:
            self.merge_optimizer = None
        
        # Statistiques
        self.training_stats = {
            "merges_performed": 0,
            "neural_optimizations": 0,
            "compression_improvements": []
        }
        
        # Initialisation du vocabulaire de base
        self._init_base_vocab()
        
        logger.info(f"🧠 NeuralBPE initialisé (neuronal: {use_neural_optimization})")

    def _ensure_optimizer_capacity(self, max_token_id: int):
        """Agrandit dynamiquement l'embedding du MergeOptimizer si nécessaire."""
        if not self.use_neural_optimization or self.merge_optimizer is None:
            return
        try:
            current = self.merge_optimizer.token_embedding.num_embeddings
            if max_token_id + 1 > current:
                # Augmente la capacité avec marge de sécurité
                new_size = max(max_token_id + 1, int(current * 1.5))
                embed_dim = self.merge_optimizer.token_embedding.embedding_dim
                new_emb = nn.Embedding(new_size, embed_dim)
                with torch.no_grad():
                    new_emb.weight[:current].copy_(self.merge_optimizer.token_embedding.weight)
                    nn.init.normal_(new_emb.weight[current:], std=0.02)
                self.merge_optimizer.token_embedding = new_emb
                # Réinitialise l'optimiseur pour prendre en compte les nouveaux paramètres
                self.optimizer = torch.optim.AdamW(self.merge_optimizer.parameters(), lr=1e-3)
        except Exception:
            # En cas de problème, laisser tel quel (fallback: risque de modulo ailleurs)
            pass
    
    def _init_base_vocab(self):
        """Initialise le vocabulaire de base avec bytes et tokens spéciaux"""
        # Bytes de base (0-255)
        for i in range(256):
            byte_token = chr(i) if 32 <= i <= 126 else f"<{i:02x}>"
            self.vocab[byte_token] = self.token_counter
            self.inverse_vocab[self.token_counter] = byte_token
            self.token_counter += 1
        
        # Tokens spéciaux
        special_tokens = ["<pad>", "<unk>", "<s>", "</s>", "<mask>"]
        for token in special_tokens:
            self.vocab[token] = self.token_counter
            self.inverse_vocab[self.token_counter] = token
            self.token_counter += 1
    
    def _get_word_tokens(self, text: str) -> List[List[str]]:
        """Divise le texte en unités (y compris espaces) puis en tokens de base.

        Note: on conserve explicitement les espaces (\\s) pour préserver la mise en forme
        à l'encodage/décodage. """
        # Capture aussi les runs d'espaces pour ne pas les perdre
        words = re.findall(r'\s+|\w+|\S', text)
        
        word_tokens = []
        for word in words:
            # Convertit chaque caractère en token de base
            tokens = []
            for char in word:
                if char in self.vocab:
                    tokens.append(char)
                else:
                    # Fallback pour caractères non-ASCII
                    for byte in char.encode('utf-8'):
                        byte_token = f"<{byte:02x}>"
                        tokens.append(byte_token)
            word_tokens.append(tokens)
        
        return word_tokens
    
    def _get_pair_frequencies(self, word_tokens: List[List[str]]) -> Counter:
        """Compte les fréquences des paires de tokens adjacents"""
        pairs = Counter()
        
        for tokens in word_tokens:
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pairs[pair] += 1
        
        return pairs
    
    def _neural_rank_pairs(self, pair_frequencies: Counter) -> List[Tuple[Tuple[str, str], int]]:
        """Classe les paires selon leur potentiel neuronal"""
        if not self.use_neural_optimization or not pair_frequencies:
            # Fallback: tri par fréquence
            return pair_frequencies.most_common()
        
        # Prépare les données pour le modèle neuronal
        pairs = list(pair_frequencies.keys())
        frequencies = list(pair_frequencies.values())
        
        # Convertit les tokens en IDs
        token1_ids = []
        token2_ids = []
        
        for token1, token2 in pairs:
            id1 = self.vocab.get(token1, self.vocab.get("<unk>", 1))
            id2 = self.vocab.get(token2, self.vocab.get("<unk>", 1))
            token1_ids.append(id1)
            token2_ids.append(id2)
        
        # Évaluation neuronale
        self.merge_optimizer.eval()
        # Assure une capacité d'embedding suffisante
        if token1_ids and token2_ids:
            try:
                max_id = max(max(token1_ids), max(token2_ids))
                self._ensure_optimizer_capacity(max_id)
            except Exception:
                pass
        with torch.no_grad():
            token1_tensor = torch.tensor(token1_ids, dtype=torch.long)
            token2_tensor = torch.tensor(token2_ids, dtype=torch.long)
            
            merge_scores = self.merge_optimizer(token1_tensor, token2_tensor)
            neural_scores = merge_scores.cpu().numpy()
        
        # Combine score neuronal et fréquence
        combined_scores = []
        for i, (pair, freq) in enumerate(zip(pairs, frequencies)):
            # Score combiné: neural_score * log(frequency)
            combined_score = neural_scores[i] * np.log(freq + 1)
            combined_scores.append((pair, freq, combined_score))
        
        # Trie par score combiné décroissant
        ranked_pairs = sorted(combined_scores, key=lambda x: x[2], reverse=True)
        
        # Retourne au format standard
        return [(pair, freq) for pair, freq, _ in ranked_pairs]
    
    def _apply_merge(self, word_tokens: List[List[str]], pair: Tuple[str, str], new_token: str):
        """Applique une fusion à toutes les occurrences d'une paire"""
        token1, token2 = pair
        
        for i, tokens in enumerate(word_tokens):
            new_tokens = []
            j = 0
            while j < len(tokens):
                if (j < len(tokens) - 1 and 
                    tokens[j] == token1 and 
                    tokens[j + 1] == token2):
                    # Fusion trouvée
                    new_tokens.append(new_token)
                    j += 2
                else:
                    new_tokens.append(tokens[j])
                    j += 1
            word_tokens[i] = new_tokens
    
    def train(self, texts: List[str], num_merges: Optional[int] = None):
        """
        Entraîne le BPE neuronal sur un corpus
        
        Args:
            texts: Corpus d'entraînement
            num_merges: Nombre de fusions à effectuer (None = jusqu'à vocab_size)
        """
        logger.info(f"🧠 Entraînement NeuralBPE sur {len(texts)} textes...")
        
        if num_merges is None:
            num_merges = self.vocab_size - len(self.vocab)
        
        # Pré-tokenisation de tous les textes
        all_word_tokens = []
        for text in texts:
            word_tokens = self._get_word_tokens(text)
            all_word_tokens.extend(word_tokens)
        
        # Processus BPE avec optimisation neuronale
        for merge_idx in range(num_merges):
            # Compte les paires
            pair_frequencies = self._get_pair_frequencies(all_word_tokens)
            
            if not pair_frequencies:
                break
            
            # Classement neuronal des paires
            ranked_pairs = self._neural_rank_pairs(pair_frequencies)
            
            if not ranked_pairs:
                break
            
            # Sélectionne la meilleure paire
            best_pair, freq = ranked_pairs[0]
            
            # Crée le nouveau token
            new_token = best_pair[0] + best_pair[1]
            
            # Évite les duplicatas
            if new_token in self.vocab:
                # Ajoute un suffixe unique
                suffix = 1
                while f"{new_token}_{suffix}" in self.vocab:
                    suffix += 1
                new_token = f"{new_token}_{suffix}"
            
            # Ajoute au vocabulaire
            self.vocab[new_token] = self.token_counter
            self.inverse_vocab[self.token_counter] = new_token
            self.token_counter += 1
            
            # Enregistre la règle de fusion
            self.merge_rules.append((best_pair, new_token))
            
            # Applique la fusion
            self._apply_merge(all_word_tokens, best_pair, new_token)
            
            # Statistiques
            self.training_stats["merges_performed"] += 1
            
            if (merge_idx + 1) % 1000 == 0:
                logger.info(f"  Fusion {merge_idx + 1}/{num_merges}: {best_pair} -> {new_token} (freq: {freq})")
        
        logger.info(f"✅ Entraînement NeuralBPE terminé!")
        logger.info(f"   Vocabulaire final: {len(self.vocab)} tokens")
        logger.info(f"   Fusions effectuées: {len(self.merge_rules)}")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode un texte en tokens
        
        Args:
            text: Texte à encoder
            
        Returns:
            Liste de token IDs
        """
        if not text:
            return []
        
        # Pré-tokenisation
        word_tokens = self._get_word_tokens(text)
        
        # Applique toutes les règles de fusion dans l'ordre
        for (token1, token2), new_token in self.merge_rules:
            self._apply_merge(word_tokens, (token1, token2), new_token)
        
        # Convertit en IDs
        token_ids = []
        for tokens in word_tokens:
            for token in tokens:
                if token in self.vocab:
                    token_ids.append(self.vocab[token])
                else:
                    # Fallback vers <unk>
                    token_ids.append(self.vocab.get("<unk>", 1))
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Décode des token IDs en texte
        
        Args:
            token_ids: Liste de token IDs
            skip_special_tokens: Ignorer les tokens spéciaux
            
        Returns:
            Texte décodé
        """
        if not token_ids:
            return ""
        
        special_tokens = {"<pad>", "<unk>", "<s>", "</s>", "<mask>"}
        
        tokens = []
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                if skip_special_tokens and token in special_tokens:
                    continue
                tokens.append(token)
        
        # Reconstruction du texte
        text = "".join(tokens)
        
        # Décode les tokens hexadécimaux
        import re
        hex_pattern = r'<([0-9a-f]{2})>'
        
        def hex_replace(match):
            hex_value = match.group(1)
            byte_value = int(hex_value, 16)
            try:
                return bytes([byte_value]).decode('utf-8', errors='ignore')
            except:
                return f"<{hex_value}>"
        
        text = re.sub(hex_pattern, hex_replace, text)
        
        return text
    
    def get_vocab_size(self) -> int:
        """Retourne la taille du vocabulaire"""
        return len(self.vocab)
    
    def save_vocab(self, filepath: str):
        """Sauvegarde le vocabulaire et les règles de fusion"""
        vocab_data = {
            "vocab": self.vocab,
            "inverse_vocab": {str(k): v for k, v in self.inverse_vocab.items()},
            "merge_rules": self.merge_rules,
            "token_counter": self.token_counter,
            "training_stats": self.training_stats,
            "config": {
                "vocab_size": self.vocab_size,
                "use_neural_optimization": self.use_neural_optimization
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)
        
        # Sauvegarde le modèle neuronal si présent
        if self.merge_optimizer:
            model_path = filepath.replace('.json', '_neural_model.pt')
            torch.save(self.merge_optimizer.state_dict(), model_path)
        
        logger.info(f"💾 NeuralBPE sauvegardé: {filepath}")
    
    def load_vocab(self, filepath: str):
        """Charge un vocabulaire pré-entraîné"""
        with open(filepath, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        self.vocab = vocab_data["vocab"]
        self.inverse_vocab = {int(k): v for k, v in vocab_data["inverse_vocab"].items()}
        self.merge_rules = vocab_data["merge_rules"]
        self.token_counter = vocab_data["token_counter"]
        self.training_stats = vocab_data.get("training_stats", {})
        
        config = vocab_data.get("config", {})
        self.vocab_size = config.get("vocab_size", self.vocab_size)
        self.use_neural_optimization = config.get("use_neural_optimization", True)
        
        # Charge le modèle neuronal si présent
        if self.use_neural_optimization:
            model_path = filepath.replace('.json', '_neural_model.pt')
            try:
                state_dict = torch.load(model_path, map_location='cpu')
                # Dimension cible de l'embedding
                if "token_embedding.weight" in state_dict:
                    target_num_embeddings, embed_dim = state_dict["token_embedding.weight"].shape
                    # (Re)crée l'optimizer avec capacité suffisante
                    target_vocab_param = max(1, target_num_embeddings - 1000)
                    self.merge_optimizer = MergeOptimizer(vocab_size=target_vocab_param, embed_dim=embed_dim)
                    # Charge les poids
                    self.merge_optimizer.load_state_dict(state_dict, strict=True)
                    # Re-crée l'optimiseur
                    self.optimizer = torch.optim.AdamW(self.merge_optimizer.parameters(), lr=1e-3)
                else:
                    # Fallback si clé absente
                    if self.merge_optimizer is None:
                        self.merge_optimizer = MergeOptimizer()
                    self.merge_optimizer.load_state_dict(state_dict, strict=False)
                    self.optimizer = torch.optim.AdamW(self.merge_optimizer.parameters(), lr=1e-3)
            except FileNotFoundError:
                logger.warning(f"Modèle neuronal non trouvé: {model_path}")
            except Exception as exc:
                logger.warning(f"Échec chargement MergeOptimizer: {exc}")
        
        logger.info(f"📂 NeuralBPE chargé: {filepath}")
        logger.info(f"   Vocabulaire: {len(self.vocab)} tokens")
        logger.info(f"   Règles de fusion: {len(self.merge_rules)}")


# Fonctions utilitaires
def create_neural_bpe(vocab_size: int = 50000, use_neural: bool = True) -> NeuralBPE:
    """Factory function pour créer un NeuralBPE"""
    return NeuralBPE(vocab_size=vocab_size, use_neural_optimization=use_neural)