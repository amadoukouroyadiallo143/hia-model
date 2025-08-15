"""
ByteSpan Encoder: Tokenisation information-driven basée sur la prédictibilité
Inspiré de: "ByteSpan: Information-Driven Subword Tokenisation" (2025)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
import logging
from collections import defaultdict
import math

logger = logging.getLogger(__name__)


class PredictabilityModel(nn.Module):
    """
    Modèle neuronal pour prédire la probabilité des bytes
    Utilisé pour identifier les séquences prédictibles à grouper
    """
    
    def __init__(self, vocab_size: int = 256, hidden_size: int = 128, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        # Embedding des bytes
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        
        # LSTM pour modéliser les dépendances séquentielles
        self.lstm = nn.LSTM(
            hidden_size, 
            hidden_size, 
            num_layers, 
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Tête de prédiction
        self.output_proj = nn.Linear(hidden_size, vocab_size)
        
        # Critère de perte
        self.criterion = nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass pour prédire les bytes suivants
        
        Args:
            input_ids: (batch_size, seq_len) tensor de byte IDs
            
        Returns:
            logits: (batch_size, seq_len, vocab_size) prédictions
            losses: (batch_size, seq_len-1) pertes par position
        """
        batch_size, seq_len = input_ids.shape
        
        # Embedding
        embeddings = self.embedding(input_ids)  # (B, L, H)
        
        # LSTM
        lstm_out, _ = self.lstm(embeddings)  # (B, L, H)
        
        # Prédictions
        logits = self.output_proj(lstm_out)  # (B, L, V)
        
        # Calcul des pertes (prédire le byte suivant)
        if seq_len > 1:
            pred_logits = logits[:, :-1, :]  # (B, L-1, V)
            target_ids = input_ids[:, 1:]    # (B, L-1)
            
            # Reshape pour CrossEntropyLoss
            pred_logits = pred_logits.reshape(-1, self.vocab_size)  # (B*(L-1), V)
            target_ids = target_ids.reshape(-1)  # (B*(L-1))
            
            losses = self.criterion(pred_logits, target_ids)  # (B*(L-1))
            losses = losses.reshape(batch_size, seq_len - 1)  # (B, L-1)
        else:
            losses = torch.zeros(batch_size, 0, device=input_ids.device)
        
        return logits, losses


class ByteSpanEncoder:
    """
    Encodeur ByteSpan qui groupe les séquences de bytes prédictibles
    
    Innovation: Utilise un modèle de langue byte-level pour identifier
    les frontières naturelles basées sur la prédictibilité
    """
    
    def __init__(
        self,
        vocab_size: int = 50000,
        min_span_length: int = 2,
        max_span_length: int = 16,
        predictability_threshold: float = 2.0,
        device: str = "cpu"
    ):
        self.vocab_size = vocab_size
        self.min_span_length = min_span_length
        self.max_span_length = max_span_length
        self.predictability_threshold = predictability_threshold  # Seuil d'entropie
        self.device = device
        
        # Vocabulaires
        self.byte_to_id = {i: i for i in range(256)}  # Mapping byte -> ID
        self.span_vocab = {}  # Mapping span -> token_id
        self.id_to_span = {}  # Mapping token_id -> span
        self.token_counter = 256  # Commence après les bytes de base
        
        # Modèle de prédictibilité
        self.predictability_model = PredictabilityModel().to(device)
        self.is_trained = False
        
        # Statistiques
        self.span_frequencies = defaultdict(int)
        self.compression_stats = {"spans_created": 0, "total_savings": 0}
        
        logger.info(f"🔍 ByteSpanEncoder initialisé (seuil: {predictability_threshold})")
    
    def _text_to_bytes(self, text: str) -> List[int]:
        """Convertit le texte en liste de byte IDs"""
        return list(text.encode('utf-8'))
    
    def _bytes_to_text(self, byte_ids: List[int]) -> str:
        """Convertit une liste de byte IDs en texte"""
        try:
            return bytes(byte_ids).decode('utf-8', errors='ignore')
        except Exception:
            return ""
    
    def _calculate_predictability(self, byte_sequence: List[int]) -> List[float]:
        """
        Calcule la prédictibilité (inverse de la perplexité) pour chaque position
        
        Args:
            byte_sequence: Séquence de byte IDs
            
        Returns:
            Liste des scores de prédictibilité (plus bas = plus prédictible)
        """
        if not self.is_trained or len(byte_sequence) < 2:
            return [float('inf')] * len(byte_sequence)
        
        self.predictability_model.eval()
        with torch.no_grad():
            # Prépare l'input
            input_tensor = torch.tensor([byte_sequence], dtype=torch.long, device=self.device)
            
            # Forward pass
            logits, losses = self.predictability_model(input_tensor)
            
            # Convertit les pertes en scores de prédictibilité
            predictability_scores = losses[0].cpu().numpy().tolist()
            
            # Ajoute un score par défaut pour le premier byte
            predictability_scores = [float('inf')] + predictability_scores
            
        return predictability_scores
    
    def _find_predictable_spans(self, byte_sequence: List[int]) -> List[Tuple[int, int]]:
        """
        Identifie les spans de bytes prédictibles
        
        Args:
            byte_sequence: Séquence de byte IDs
            
        Returns:
            Liste de (start_idx, end_idx) pour les spans prédictibles
        """
        if len(byte_sequence) < self.min_span_length:
            return []
        
        # Calcule la prédictibilité
        predictability = self._calculate_predictability(byte_sequence)
        
        spans = []
        i = 0
        
        while i < len(byte_sequence):
            # Cherche le début d'un span prédictible
            if i + self.min_span_length <= len(byte_sequence):
                # Évalue la prédictibilité moyenne dans une fenêtre
                window_end = min(i + self.max_span_length, len(byte_sequence))
                
                best_span_end = i + self.min_span_length
                best_predictability = float('inf')
                
                # Teste différentes longueurs de span
                for end_idx in range(i + self.min_span_length, window_end + 1):
                    if end_idx > len(predictability):
                        break
                    
                    # Prédictibilité moyenne dans ce span
                    span_predictability = np.mean(predictability[i+1:end_idx])
                    
                    if span_predictability < self.predictability_threshold:
                        # Ce span est assez prédictible
                        if span_predictability < best_predictability:
                            best_predictability = span_predictability
                            best_span_end = end_idx
                
                # Si un span prédictible a été trouvé
                if best_predictability < self.predictability_threshold:
                    spans.append((i, best_span_end))
                    i = best_span_end
                else:
                    i += 1
            else:
                i += 1
        
        return spans
    
    def _merge_overlapping_spans(self, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Fusionne les spans qui se chevauchent"""
        if not spans:
            return []
        
        # Trie par position de début
        spans = sorted(spans)
        merged = [spans[0]]
        
        for start, end in spans[1:]:
            last_start, last_end = merged[-1]
            
            if start <= last_end:  # Chevauchement
                # Fusionne en étendant le dernier span
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        
        return merged
    
    def train_predictability_model(self, texts: List[str], epochs: int = 5, batch_size: int = 32):
        """
        Entraîne le modèle de prédictibilité sur un corpus
        
        Args:
            texts: Corpus d'entraînement
            epochs: Nombre d'époques
            batch_size: Taille des batches
        """
        logger.info(f"🏋️ Entraînement du modèle de prédictibilité sur {len(texts)} textes...")
        
        # Prépare les données d'entraînement
        byte_sequences = []
        for text in texts:
            byte_seq = self._text_to_bytes(text)
            if len(byte_seq) >= 2:  # Besoin d'au moins 2 bytes pour prédire
                byte_sequences.append(byte_seq)
        
        if not byte_sequences:
            logger.warning("Aucune séquence valide pour l'entraînement")
            return
        
        # Configuration de l'entraînement
        optimizer = torch.optim.AdamW(self.predictability_model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
        
        self.predictability_model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            # Traite par batches
            for i in range(0, len(byte_sequences), batch_size):
                batch_sequences = byte_sequences[i:i+batch_size]
                
                # Padding des séquences
                max_len = min(max(len(seq) for seq in batch_sequences), 512)  # Limite la longueur
                
                batch_inputs = []
                for seq in batch_sequences:
                    if len(seq) > max_len:
                        seq = seq[:max_len]
                    else:
                        seq = seq + [0] * (max_len - len(seq))  # Padding avec 0
                    batch_inputs.append(seq)
                
                # Convertit en tensor
                input_tensor = torch.tensor(batch_inputs, dtype=torch.long, device=self.device)
                
                # Forward pass
                optimizer.zero_grad()
                logits, losses = self.predictability_model(input_tensor)
                
                # Perte moyenne (ignore le padding)
                mask = (input_tensor[:, 1:] != 0).float()  # Masque pour ignorer le padding
                loss = (losses * mask).sum() / mask.sum()
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.predictability_model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / max(num_batches, 1)
            scheduler.step(avg_loss)
            
            logger.info(f"  Époque {epoch+1}/{epochs}: Loss = {avg_loss:.4f}")
        
        self.is_trained = True
        logger.info("✅ Entraînement du modèle de prédictibilité terminé!")
    
    def train(self, texts: List[str]):
        """
        Entraîne l'encodeur ByteSpan sur un corpus
        
        Args:
            texts: Corpus d'entraînement
        """
        logger.info(f"🔍 Analyse des spans prédictibles sur {len(texts)} textes...")
        
        # D'abord, entraîne le modèle de prédictibilité
        if not self.is_trained:
            self.train_predictability_model(texts)
        
        # Ensuite, identifie et collecte les spans fréquents
        all_spans = defaultdict(int)
        
        for text in texts:
            byte_sequence = self._text_to_bytes(text)
            spans = self._find_predictable_spans(byte_sequence)
            spans = self._merge_overlapping_spans(spans)
            
            # Collecte les spans trouvés
            for start, end in spans:
                span_bytes = tuple(byte_sequence[start:end])
                all_spans[span_bytes] += 1
        
        # Crée le vocabulaire avec les spans les plus fréquents
        sorted_spans = sorted(all_spans.items(), key=lambda x: x[1], reverse=True)
        
        for span_bytes, frequency in sorted_spans:
            if len(self.span_vocab) >= self.vocab_size - 256:  # Garde de la place pour les bytes
                break
            
            if frequency >= 2:  # Seuil de fréquence minimum
                span_key = bytes(span_bytes)
                if span_key not in self.span_vocab:
                    token_id = self.token_counter
                    self.span_vocab[span_key] = token_id
                    self.id_to_span[token_id] = span_key
                    self.span_frequencies[span_key] = frequency
                    self.token_counter += 1
                    self.compression_stats["spans_created"] += 1
        
        logger.info(f"✅ ByteSpan entraîné!")
        logger.info(f"   Spans identifiés: {len(self.span_vocab)}")
        logger.info(f"   Vocabulaire total: {len(self.span_vocab) + 256}")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode un texte en utilisant les spans prédictibles
        
        Args:
            text: Texte à encoder
            
        Returns:
            Liste de token IDs
        """
        if not text:
            return []
        
        byte_sequence = self._text_to_bytes(text)
        
        if not self.is_trained or not self.span_vocab:
            # Fallback: tokenisation byte-level simple
            return byte_sequence
        
        # Identifie les spans prédictibles
        spans = self._find_predictable_spans(byte_sequence)
        spans = self._merge_overlapping_spans(spans)
        
        tokens = []
        i = 0
        
        while i < len(byte_sequence):
            # Vérifie si on est au début d'un span
            span_found = False
            for start, end in spans:
                if i == start:
                    span_bytes = bytes(byte_sequence[start:end])
                    if span_bytes in self.span_vocab:
                        tokens.append(self.span_vocab[span_bytes])
                        i = end
                        span_found = True
                        break
            
            if not span_found:
                # Utilise le byte individuel
                tokens.append(byte_sequence[i])
                i += 1
        
        return tokens
    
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
        
        byte_sequence = []
        
        for token_id in token_ids:
            if token_id < 256:
                # Byte individuel
                byte_sequence.append(token_id)
            elif token_id in self.id_to_span:
                # Span prédictible
                span_bytes = self.id_to_span[token_id]
                byte_sequence.extend(span_bytes)
        
        return self._bytes_to_text(byte_sequence)
    
    def get_compression_ratio(self, text: str) -> float:
        """Calcule le ratio de compression pour un texte"""
        if not text:
            return 1.0
        
        original_bytes = len(self._text_to_bytes(text))
        encoded_tokens = len(self.encode(text))
        
        return original_bytes / max(encoded_tokens, 1)
    
    def save_vocab(self, filepath: str):
        """Sauvegarde le vocabulaire et le modèle"""
        import json
        import pickle
        
        # Prépare les données à sauvegarder
        vocab_data = {
            "span_vocab": {span.hex(): token_id for span, token_id in self.span_vocab.items()},
            "id_to_span": {token_id: span.hex() for token_id, span in self.id_to_span.items()},
            "span_frequencies": {span.hex(): freq for span, freq in self.span_frequencies.items()},
            "token_counter": self.token_counter,
            "config": {
                "vocab_size": self.vocab_size,
                "min_span_length": self.min_span_length,
                "max_span_length": self.max_span_length,
                "predictability_threshold": self.predictability_threshold
            },
            "compression_stats": self.compression_stats,
            "is_trained": self.is_trained
        }
        
        # Sauvegarde le vocabulaire
        vocab_path = filepath.replace('.pkl', '_vocab.json')
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2)
        
        # Sauvegarde le modèle de prédictibilité
        if self.is_trained:
            model_path = filepath.replace('.pkl', '_model.pt')
            torch.save(self.predictability_model.state_dict(), model_path)
        
        logger.info(f"💾 ByteSpanEncoder sauvegardé: {vocab_path}")


# Fonctions utilitaires
def create_byte_span_encoder(
    vocab_size: int = 50000,
    predictability_threshold: float = 2.0
) -> ByteSpanEncoder:
    """Factory function pour créer un ByteSpanEncoder"""
    return ByteSpanEncoder(
        vocab_size=vocab_size,
        predictability_threshold=predictability_threshold
    )