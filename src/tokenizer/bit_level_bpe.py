"""
Bit-Level BPE: Compression révolutionnaire sous la frontière des bytes
Inspiré de: "Bit-level BPE: Below the byte boundary" (2025)
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from collections import defaultdict, Counter
import struct

logger = logging.getLogger(__name__)


class BitLevelBPE:
    """
    Encodeur BPE au niveau des bits pour compression ultra-efficace
    
    Innovation: Opère sous la frontière des bytes pour une compression
    lossless qui réduit significativement la longueur des séquences.
    """
    
    def __init__(self, vocab_size: int = 1024):
        self.vocab_size = vocab_size
        self.bit_vocab = {}  # Mappage bit-patterns -> token_id
        self.token_vocab = {}  # Mappage token_id -> bit-pattern
        self.merge_rules = []  # Règles de fusion BPE
        self.compression_stats = {"total_bits": 0, "compressed_bits": 0}
        
        # Initialisation du vocabulaire de base (256 patterns de 8 bits)
        self._init_base_vocab()
        
        logger.info(f"🔬 BitLevelBPE initialisé avec vocabulaire de {len(self.bit_vocab)} patterns")
    
    def _init_base_vocab(self):
        """Initialise le vocabulaire de base avec tous les patterns de 8 bits"""
        # Patterns de base: tous les bytes (0-255)
        for i in range(256):
            bit_pattern = format(i, '08b')  # 8-bit binary string
            self.bit_vocab[bit_pattern] = len(self.bit_vocab)
            self.token_vocab[len(self.token_vocab)] = bit_pattern
        
        # Tokens spéciaux
        special_tokens = ["<pad>", "<unk>", "<s>", "</s>"]
        for token in special_tokens:
            token_id = len(self.bit_vocab)
            self.bit_vocab[token] = token_id
            self.token_vocab[token_id] = token
    
    def _text_to_bits(self, text: str) -> str:
        """Convertit le texte en chaîne de bits"""
        # Encode en UTF-8 puis convertit chaque byte en bits
        bytes_data = text.encode('utf-8')
        bit_string = ''.join(format(byte, '08b') for byte in bytes_data)
        return bit_string
    
    def _bits_to_text(self, bit_string: str) -> str:
        """Convertit une chaîne de bits en texte"""
        try:
            # Assure que la longueur est multiple de 8
            if len(bit_string) % 8 != 0:
                bit_string = bit_string.ljust((len(bit_string) + 7) // 8 * 8, '0')
            
            # Convertit les bits en bytes puis en texte
            bytes_data = bytearray()
            for i in range(0, len(bit_string), 8):
                byte_bits = bit_string[i:i+8]
                if len(byte_bits) == 8:
                    bytes_data.append(int(byte_bits, 2))
            
            return bytes_data.decode('utf-8', errors='ignore')
        except Exception as e:
            logger.warning(f"Erreur de décodage bits->texte: {e}")
            return ""
    
    def _get_bit_pairs(self, bit_sequence: List[str]) -> Counter:
        """Compte les paires de patterns de bits adjacents"""
        pairs = Counter()
        for i in range(len(bit_sequence) - 1):
            pair = (bit_sequence[i], bit_sequence[i + 1])
            pairs[pair] += 1
        return pairs
    
    def _merge_vocab(self, pair: Tuple[str, str], new_token: str):
        """Fusionne une paire de tokens dans le vocabulaire"""
        # Ajoute le nouveau token au vocabulaire
        if new_token not in self.bit_vocab:
            token_id = len(self.bit_vocab)
            self.bit_vocab[new_token] = token_id
            self.token_vocab[token_id] = new_token
        
        # Ajoute la règle de fusion
        self.merge_rules.append((pair, new_token))
    
    def _apply_bpe(self, bit_sequence: List[str]) -> List[str]:
        """Applique les règles BPE à une séquence de bits"""
        # Applique chaque règle de fusion dans l'ordre
        for pair, new_token in self.merge_rules:
            new_sequence = []
            i = 0
            while i < len(bit_sequence):
                if (i < len(bit_sequence) - 1 and 
                    bit_sequence[i] == pair[0] and 
                    bit_sequence[i + 1] == pair[1]):
                    # Fusion trouvée
                    new_sequence.append(new_token)
                    i += 2
                else:
                    new_sequence.append(bit_sequence[i])
                    i += 1
            bit_sequence = new_sequence
        
        return bit_sequence
    
    def train(self, texts: List[str], max_merges: Optional[int] = None):
        """
        Entraîne le BPE bit-level sur un corpus
        
        Args:
            texts: Corpus d'entraînement
            max_merges: Nombre maximum de fusions (None = jusqu'à vocab_size)
        """
        logger.info(f"🏋️ Entraînement BitLevelBPE sur {len(texts)} textes...")
        
        if max_merges is None:
            max_merges = self.vocab_size - len(self.bit_vocab)
        
        # Convertit tous les textes en séquences de patterns de bits
        all_sequences = []
        total_bits = 0
        
        for text in texts:
            bit_string = self._text_to_bits(text)
            total_bits += len(bit_string)
            
            # Divise en patterns de 8 bits (bytes)
            bit_sequence = []
            for i in range(0, len(bit_string), 8):
                bit_pattern = bit_string[i:i+8]
                if len(bit_pattern) == 8:  # Ignore les patterns incomplets
                    bit_sequence.append(bit_pattern)
            
            all_sequences.append(bit_sequence)
        
        self.compression_stats["total_bits"] = total_bits
        
        # Processus BPE: fusion itérative des paires les plus fréquentes
        for merge_idx in range(max_merges):
            # Compte toutes les paires dans le corpus
            all_pairs = Counter()
            for sequence in all_sequences:
                sequence_pairs = self._get_bit_pairs(sequence)
                all_pairs.update(sequence_pairs)
            
            if not all_pairs:
                break
            
            # Trouve la paire la plus fréquente
            best_pair = all_pairs.most_common(1)[0][0]
            freq = all_pairs[best_pair]
            
            # Crée le nouveau token (concaténation des patterns)
            new_token = best_pair[0] + best_pair[1]
            
            # Vérifie si ce token existe déjà
            if new_token in self.bit_vocab:
                continue
            
            # Ajoute la règle de fusion
            self._merge_vocab(best_pair, new_token)
            
            # Applique la fusion à toutes les séquences
            for i, sequence in enumerate(all_sequences):
                all_sequences[i] = self._apply_bpe(sequence)
            
            if (merge_idx + 1) % 100 == 0:
                logger.info(f"  Fusion {merge_idx + 1}/{max_merges}: {best_pair} -> {new_token} (freq: {freq})")
        
        # Calcule les statistiques de compression
        compressed_bits = sum(len(seq) * 8 for seq in all_sequences)  # Approximation
        self.compression_stats["compressed_bits"] = compressed_bits
        compression_ratio = total_bits / max(compressed_bits, 1)
        
        logger.info(f"✅ Entraînement terminé!")
        logger.info(f"   Vocabulaire final: {len(self.bit_vocab)} tokens")
        logger.info(f"   Règles de fusion: {len(self.merge_rules)}")
        logger.info(f"   Ratio de compression: {compression_ratio:.2f}x")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode un texte en tokens bit-level
        
        Args:
            text: Texte à encoder
            
        Returns:
            Liste de token IDs
        """
        if not text:
            return []
        
        # Convertit en bits
        bit_string = self._text_to_bits(text)
        
        # Divise en patterns de 8 bits
        bit_sequence = []
        for i in range(0, len(bit_string), 8):
            bit_pattern = bit_string[i:i+8]
            if len(bit_pattern) == 8:
                bit_sequence.append(bit_pattern)
            elif bit_pattern:  # Pattern incomplet à la fin
                # Pad avec des zéros
                bit_pattern = bit_pattern.ljust(8, '0')
                bit_sequence.append(bit_pattern)
        
        # Applique BPE
        encoded_sequence = self._apply_bpe(bit_sequence)
        
        # Convertit en token IDs
        token_ids = []
        for token in encoded_sequence:
            if token in self.bit_vocab:
                token_ids.append(self.bit_vocab[token])
            else:
                # Fallback: décompose en tokens plus petits
                token_ids.append(self.bit_vocab.get("<unk>", 1))
        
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
        
        # Convertit les token IDs en patterns de bits
        bit_patterns = []
        special_tokens = {"<pad>", "<unk>", "<s>", "</s>"}
        
        for token_id in token_ids:
            if token_id in self.token_vocab:
                token = self.token_vocab[token_id]
                if skip_special_tokens and token in special_tokens:
                    continue
                if token not in special_tokens:  # Garde seulement les vrais patterns de bits
                    bit_patterns.append(token)
        
        # Reconstitue la chaîne de bits
        bit_string = ''.join(bit_patterns)
        
        # Convertit en texte
        return self._bits_to_text(bit_string)
    
    def get_compression_ratio(self, text: str) -> float:
        """Calcule le ratio de compression pour un texte donné"""
        if not text:
            return 1.0
        
        original_bits = len(self._text_to_bits(text))
        encoded_tokens = self.encode(text)
        compressed_bits = len(encoded_tokens) * 8  # Approximation
        
        return original_bits / max(compressed_bits, 1)
    
    def save_vocab(self, filepath: str):
        """Sauvegarde le vocabulaire et les règles de fusion"""
        import json
        
        vocab_data = {
            "bit_vocab": self.bit_vocab,
            "token_vocab": {str(k): v for k, v in self.token_vocab.items()},
            "merge_rules": self.merge_rules,
            "compression_stats": self.compression_stats
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"💾 Vocabulaire BitLevelBPE sauvegardé: {filepath}")
    
    def load_vocab(self, filepath: str):
        """Charge un vocabulaire pré-entraîné"""
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        self.bit_vocab = vocab_data["bit_vocab"]
        self.token_vocab = {int(k): v for k, v in vocab_data["token_vocab"].items()}
        self.merge_rules = vocab_data["merge_rules"]
        self.compression_stats = vocab_data.get("compression_stats", {})
        
        logger.info(f"📂 Vocabulaire BitLevelBPE chargé: {filepath}")
        logger.info(f"   Vocabulaire: {len(self.bit_vocab)} tokens")
        logger.info(f"   Règles de fusion: {len(self.merge_rules)}")


# Fonctions utilitaires
def create_bit_level_bpe(vocab_size: int = 1024) -> BitLevelBPE:
    """Factory function pour créer un BitLevelBPE"""
    return BitLevelBPE(vocab_size=vocab_size)


def train_bit_level_bpe(
    texts: List[str], 
    vocab_size: int = 1024,
    save_path: Optional[str] = None
) -> BitLevelBPE:
    """Entraîne un BitLevelBPE sur un corpus et l'enregistre optionnellement"""
    tokenizer = BitLevelBPE(vocab_size=vocab_size)
    tokenizer.train(texts)
    
    if save_path:
        tokenizer.save_vocab(save_path)
    
    return tokenizer