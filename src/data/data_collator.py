"""
Data collator pour HIA-Model
"""

import torch
from typing import List, Dict, Any
from dataclasses import dataclass
import logging


@dataclass
class HIADataCollator:
    """Collator optimisé pour HIA-Model"""
    
    pad_token_id: int = 0
    max_length: int = 2048
    _has_logged_sample: bool = False
    
    def __call__(self, examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Collate une liste d'exemples en batch"""
        
        # Extraction des tenseurs
        input_ids = [example['input_ids'] for example in examples]
        labels = [example.get('labels', example['input_ids']) for example in examples]
        attention_masks = [example.get('attention_mask') for example in examples]
        
        # Padding
        input_ids = self._pad_sequences(input_ids)
        labels = self._pad_sequences(labels, pad_value=-100)  # -100 ignoré par CrossEntropyLoss
        
        # Attention mask
        if attention_masks[0] is not None:
            attention_mask = self._pad_sequences(attention_masks, pad_value=0)
        else:
            # Génère attention mask basé sur padding
            attention_mask = (input_ids != self.pad_token_id).long()
        
        # Logging d'un échantillon une seule fois
        if not self._has_logged_sample:
            try:
                logger = logging.getLogger(__name__)
                sample_ids = input_ids[0][:64].tolist()
                logger.info(
                    f"📦 Batch sample | seq_len={input_ids.shape[1]} | first_ids={sample_ids}"
                )
            except Exception:
                pass
            self._has_logged_sample = True

        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
        }
    
    def _pad_sequences(self, sequences: List[torch.Tensor], pad_value: int = None) -> torch.Tensor:
        """Pad les séquences à la même longueur"""
        if pad_value is None:
            pad_value = self.pad_token_id
        
        # Trouve la longueur max
        max_len = min(max(len(seq) for seq in sequences), self.max_length)
        
        # Padding
        padded = []
        for seq in sequences:
            if len(seq) > max_len:
                seq = seq[:max_len]
            elif len(seq) < max_len:
                padding = torch.full((max_len - len(seq),), pad_value, dtype=seq.dtype)
                seq = torch.cat([seq, padding])
            padded.append(seq)
        
        return torch.stack(padded)