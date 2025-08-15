"""
GPU Engine: Parallélisation GPU ultra-rapide pour tokenisation (BlockBPE)
Inspiré de: "BlockBPE: Parallel BPE Tokenization" (2025)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

logger = logging.getLogger(__name__)


class CUDAKernel:
    """
    Wrapper pour les kernels CUDA optimisés (simulé en PyTorch)
    """
    
    @staticmethod
    def parallel_merge_kernel(
        input_tokens: torch.Tensor,
        merge_table: torch.Tensor,
        output_tokens: torch.Tensor,
        sequence_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Kernel CUDA simulé pour fusion parallèle de tokens
        
        Args:
            input_tokens: (batch_size, max_seq_len) tokens d'entrée
            merge_table: (vocab_size, vocab_size) table de fusion BPE
            output_tokens: (batch_size, max_seq_len) buffer de sortie
            sequence_lengths: (batch_size,) longueurs réelles des séquences
            
        Returns:
            Nouveaux tokens après fusion
        """
        batch_size, max_seq_len = input_tokens.shape
        device = input_tokens.device
        
        # Initialise la sortie
        output_tokens.copy_(input_tokens)
        
        # Simule la parallélisation par batch
        for batch_idx in range(batch_size):
            seq_len = sequence_lengths[batch_idx].item()
            if seq_len < 2:
                continue
            
            sequence = input_tokens[batch_idx, :seq_len]
            new_sequence = []
            i = 0
            
            while i < seq_len:
                if i < seq_len - 1:
                    token1 = sequence[i].item()
                    token2 = sequence[i + 1].item()
                    
                    # Vérifie si une fusion existe
                    if (token1 < merge_table.shape[0] and 
                        token2 < merge_table.shape[1] and
                        merge_table[token1, token2] > 0):
                        # Fusion trouvée
                        merged_token = merge_table[token1, token2].item()
                        new_sequence.append(merged_token)
                        i += 2
                    else:
                        new_sequence.append(token1)
                        i += 1
                else:
                    new_sequence.append(sequence[i].item())
                    i += 1
            
            # Copie la nouvelle séquence
            new_len = len(new_sequence)
            output_tokens[batch_idx, :new_len] = torch.tensor(new_sequence, device=device)
            output_tokens[batch_idx, new_len:] = 0  # Padding
            sequence_lengths[batch_idx] = new_len
        
        return output_tokens
    
    @staticmethod
    def parallel_encode_kernel(
        byte_sequences: torch.Tensor,
        vocab_table: torch.Tensor,
        output_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Kernel pour encodage parallèle de séquences de bytes
        """
        batch_size, max_len = byte_sequences.shape
        
        for batch_idx in range(batch_size):
            for pos in range(max_len):
                byte_val = byte_sequences[batch_idx, pos].item()
                if byte_val > 0:  # Ignore padding
                    token_id = vocab_table[byte_val].item() if byte_val < vocab_table.shape[0] else byte_val
                    output_tokens[batch_idx, pos] = token_id
        
        return output_tokens


class GPUMemoryManager:
    """
    Gestionnaire de mémoire GPU optimisé pour la tokenisation
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.memory_pool = {}
        self.max_pool_size = 1024 * 1024 * 1024  # 1GB
        self.current_pool_size = 0
        self.lock = threading.Lock()
    
    def allocate_tensor(self, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Alloue un tensor avec mise en pool"""
        key = (shape, dtype)
        
        with self.lock:
            if key in self.memory_pool and self.memory_pool[key]:
                return self.memory_pool[key].pop()
        
        # Nouvelle allocation
        tensor = torch.zeros(shape, dtype=dtype, device=self.device)
        return tensor
    
    def deallocate_tensor(self, tensor: torch.Tensor):
        """Libère un tensor dans le pool"""
        if tensor.device.type != 'cuda':
            return
        
        key = (tuple(tensor.shape), tensor.dtype)
        
        with self.lock:
            if key not in self.memory_pool:
                self.memory_pool[key] = []
            
            if self.current_pool_size < self.max_pool_size:
                self.memory_pool[key].append(tensor)
                self.current_pool_size += tensor.numel() * tensor.element_size()
    
    def clear_pool(self):
        """Vide le pool de mémoire"""
        with self.lock:
            self.memory_pool.clear()
            self.current_pool_size = 0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class BlockBPEEngine:
    """
    Moteur BPE parallèle optimisé pour GPU (BlockBPE)
    
    Innovation: Parallélisation massive des opérations de fusion BPE
    avec optimisations mémoire avancées
    """
    
    def __init__(
        self,
        device: str = "auto",
        max_batch_size: int = 64,
        max_sequence_length: int = 1024,
        num_threads: int = 8
    ):
        # Configuration du device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.max_batch_size = max_batch_size
        self.max_sequence_length = max_sequence_length
        self.num_threads = num_threads
        
        # Gestionnaire de mémoire
        self.memory_manager = GPUMemoryManager(self.device)
        
        # Tables de fusion pré-calculées
        self.merge_table = None
        self.vocab_table = None
        
        # Statistiques de performance
        self.stats = {
            "batches_processed": 0,
            "total_tokens": 0,
            "total_time": 0.0,
            "gpu_utilization": []
        }
        
        # Thread pool pour opérations asynchrones
        self.thread_pool = ThreadPoolExecutor(max_workers=num_threads)
        
        logger.info(f"⚡ BlockBPEEngine initialisé (device: {self.device})")
    
    def _prepare_merge_table(self, merge_rules: List[Tuple[Tuple[int, int], int]]) -> torch.Tensor:
        """Prépare la table de fusion pour le GPU"""
        if not merge_rules:
            return torch.zeros((256, 256), dtype=torch.long, device=self.device)
        
        # Détermine la taille max du vocabulaire
        max_token = max(
            max(pair[0], pair[1]) for (pair, _) in merge_rules
        ) if merge_rules else 255
        vocab_size = max(max_token + 1, 256)
        
        # Crée la table de fusion
        merge_table = torch.zeros((vocab_size, vocab_size), dtype=torch.long, device=self.device)
        
        for (token1, token2), new_token in merge_rules:
            if token1 < vocab_size and token2 < vocab_size:
                merge_table[token1, token2] = new_token
        
        return merge_table
    
    def _prepare_vocab_table(self, vocab: Dict[int, int]) -> torch.Tensor:
        """Prépare la table de vocabulaire pour le GPU"""
        max_byte = max(vocab.keys()) if vocab else 255
        vocab_table = torch.arange(max_byte + 1, dtype=torch.long, device=self.device)
        
        for byte_val, token_id in vocab.items():
            if byte_val < len(vocab_table):
                vocab_table[byte_val] = token_id
        
        return vocab_table
    
    def setup_tokenizer(self, merge_rules: List, vocab: Dict[int, int]):
        """Configure le moteur avec les règles BPE"""
        logger.info("🔧 Configuration du moteur BlockBPE...")
        
        self.merge_table = self._prepare_merge_table(merge_rules)
        self.vocab_table = self._prepare_vocab_table(vocab)
        
        logger.info(f"   Table de fusion: {self.merge_table.shape}")
        logger.info(f"   Vocabulaire: {len(vocab)} tokens")
    
    def _text_to_bytes_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convertit un batch de textes en tensors de bytes"""
        byte_sequences = []
        sequence_lengths = []
        
        for text in texts:
            bytes_data = list(text.encode('utf-8'))
            # Limite la longueur
            if len(bytes_data) > self.max_sequence_length:
                bytes_data = bytes_data[:self.max_sequence_length]
            
            byte_sequences.append(bytes_data)
            sequence_lengths.append(len(bytes_data))
        
        # Padding
        max_len = max(sequence_lengths) if sequence_lengths else 0
        padded_sequences = []
        
        for seq in byte_sequences:
            padded = seq + [0] * (max_len - len(seq))
            padded_sequences.append(padded)
        
        # Convertit en tensors
        byte_tensor = torch.tensor(padded_sequences, dtype=torch.long, device=self.device)
        length_tensor = torch.tensor(sequence_lengths, dtype=torch.long, device=self.device)
        
        return byte_tensor, length_tensor
    
    def _apply_bpe_parallel(
        self,
        token_sequences: torch.Tensor,
        sequence_lengths: torch.Tensor,
        max_iterations: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applique BPE en parallèle sur GPU"""
        if self.merge_table is None:
            return token_sequences, sequence_lengths
        
        current_tokens = token_sequences.clone()
        current_lengths = sequence_lengths.clone()
        
        # Buffer de sortie
        output_buffer = self.memory_manager.allocate_tensor(
            current_tokens.shape, current_tokens.dtype
        )
        
        # Itérations de fusion
        for iteration in range(max_iterations):
            # Applique le kernel de fusion parallèle
            new_tokens = CUDAKernel.parallel_merge_kernel(
                current_tokens, self.merge_table, output_buffer, current_lengths
            )
            
            # Vérifie si des changements ont eu lieu
            if torch.equal(current_tokens, new_tokens):
                break  # Convergence atteinte
            
            # Prépare l'itération suivante
            current_tokens, output_buffer = output_buffer, current_tokens
        
        # Libère la mémoire
        self.memory_manager.deallocate_tensor(output_buffer)
        
        return current_tokens, current_lengths
    
    def encode_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_attention_mask: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Encode un batch de textes avec parallélisation GPU
        
        Args:
            texts: Liste de textes à encoder
            max_length: Longueur max des séquences
            padding: Appliquer le padding
            truncation: Appliquer la troncature
            return_attention_mask: Retourner les masques d'attention
            
        Returns:
            Dictionnaire avec tensors encodés
        """
        start_time = time.time()
        
        if not texts:
            return {"input_ids": torch.empty((0, 0), dtype=torch.long)}
        
        # Divise en mini-batches si nécessaire
        if len(texts) > self.max_batch_size:
            results = []
            for i in range(0, len(texts), self.max_batch_size):
                batch_texts = texts[i:i + self.max_batch_size]
                batch_result = self.encode_batch(
                    batch_texts, max_length, padding, truncation, return_attention_mask
                )
                results.append(batch_result)
            
            # Concatène les résultats
            return self._concatenate_batch_results(results)
        
        # Convertit en bytes
        byte_sequences, sequence_lengths = self._text_to_bytes_batch(texts)
        
        # Encodage initial (bytes -> tokens)
        if self.vocab_table is not None:
            token_buffer = self.memory_manager.allocate_tensor(
                byte_sequences.shape, torch.long
            )
            token_sequences = CUDAKernel.parallel_encode_kernel(
                byte_sequences, self.vocab_table, token_buffer
            )
        else:
            token_sequences = byte_sequences  # Fallback
        
        # Applique BPE en parallèle
        final_tokens, final_lengths = self._apply_bpe_parallel(
            token_sequences, sequence_lengths
        )
        
        # Post-traitement (padding, troncature)
        result = self._postprocess_batch(
            final_tokens, final_lengths, max_length, padding, truncation, return_attention_mask
        )
        
        # Statistiques
        end_time = time.time()
        self.stats["batches_processed"] += 1
        self.stats["total_tokens"] += final_tokens.numel()
        self.stats["total_time"] += end_time - start_time
        
        # Nettoyage mémoire
        self.memory_manager.deallocate_tensor(token_sequences)
        
        return result
    
    def _postprocess_batch(
        self,
        token_sequences: torch.Tensor,
        sequence_lengths: torch.Tensor,
        max_length: Optional[int],
        padding: bool,
        truncation: bool,
        return_attention_mask: bool
    ) -> Dict[str, torch.Tensor]:
        """Post-traitement du batch encodé"""
        batch_size, current_max_len = token_sequences.shape
        
        # Détermine la longueur cible
        if max_length is None:
            target_length = sequence_lengths.max().item()
        else:
            target_length = max_length
        
        # Troncature
        if truncation and current_max_len > target_length:
            token_sequences = token_sequences[:, :target_length]
            sequence_lengths = torch.clamp(sequence_lengths, max=target_length)
        
        # Padding
        if padding and token_sequences.shape[1] < target_length:
            pad_size = target_length - token_sequences.shape[1]
            padding_tensor = torch.zeros(
                (batch_size, pad_size), dtype=torch.long, device=self.device
            )
            token_sequences = torch.cat([token_sequences, padding_tensor], dim=1)
        
        result = {"input_ids": token_sequences}
        
        # Masque d'attention
        if return_attention_mask:
            attention_mask = torch.zeros_like(token_sequences, dtype=torch.long)
            for i, length in enumerate(sequence_lengths):
                attention_mask[i, :length] = 1
            result["attention_mask"] = attention_mask
        
        return result
    
    def _concatenate_batch_results(self, results: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Concatène les résultats de plusieurs batches"""
        if not results:
            return {"input_ids": torch.empty((0, 0), dtype=torch.long)}
        
        concatenated = {}
        for key in results[0].keys():
            tensors = [result[key] for result in results]
            concatenated[key] = torch.cat(tensors, dim=0)
        
        return concatenated
    
    def get_throughput(self) -> float:
        """Calcule le débit en tokens/seconde"""
        if self.stats["total_time"] > 0:
            return self.stats["total_tokens"] / self.stats["total_time"]
        return 0.0
    
    def get_stats(self) -> Dict[str, float]:
        """Retourne les statistiques de performance"""
        throughput = self.get_throughput()
        
        return {
            "batches_processed": self.stats["batches_processed"],
            "total_tokens": self.stats["total_tokens"],
            "total_time": self.stats["total_time"],
            "throughput_tokens_per_sec": throughput,
            "avg_batch_time": self.stats["total_time"] / max(self.stats["batches_processed"], 1),
            "gpu_available": torch.cuda.is_available(),
            "gpu_memory_allocated": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
            "gpu_memory_reserved": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
        }
    
    def benchmark(self, test_texts: List[str], iterations: int = 10) -> Dict[str, float]:
        """Benchmark de performance du moteur"""
        logger.info(f"🏁 Benchmark BlockBPE sur {len(test_texts)} textes, {iterations} itérations...")
        
        times = []
        
        for i in range(iterations):
            start_time = time.time()
            result = self.encode_batch(test_texts)
            end_time = time.time()
            
            times.append(end_time - start_time)
            
            if (i + 1) % (iterations // 4) == 0:
                logger.info(f"  Itération {i+1}/{iterations}: {times[-1]:.4f}s")
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        total_tokens = result["input_ids"].numel()
        throughput = total_tokens / avg_time
        
        benchmark_results = {
            "avg_time_seconds": avg_time,
            "std_time_seconds": std_time,
            "min_time_seconds": np.min(times),
            "max_time_seconds": np.max(times),
            "throughput_tokens_per_sec": throughput,
            "total_tokens_processed": total_tokens,
            "device": self.device
        }
        
        logger.info(f"✅ Benchmark terminé!")
        logger.info(f"   Temps moyen: {avg_time:.4f}s ± {std_time:.4f}s")
        logger.info(f"   Débit: {throughput:.0f} tokens/sec")
        
        return benchmark_results
    
    def cleanup(self):
        """Nettoyage des ressources"""
        self.memory_manager.clear_pool()
        self.thread_pool.shutdown(wait=True)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Fonctions utilitaires
def create_gpu_engine(device: str = "auto", max_batch_size: int = 64) -> BlockBPEEngine:
    """Factory function pour créer un moteur GPU"""
    return BlockBPEEngine(device=device, max_batch_size=max_batch_size)