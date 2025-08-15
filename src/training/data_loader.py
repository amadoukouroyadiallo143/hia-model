"""
HIA Data Loader: un fin wrapper sur torch.utils.data.DataLoader
"""

from typing import Optional, Callable, Iterator
import torch
from torch.utils.data import DataLoader, Dataset

# Ré-exporte le collator existant depuis src.data
from ..data.data_collator import HIADataCollator  # noqa: F401


class HIADataLoader:
    """
    Fin wrapper sur torch.utils.data.DataLoader pour homogénéité API.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 4,
        shuffle: bool = True,
        num_workers: int = 4,
        pin_memory: bool = True,
        collate_fn: Optional[Callable] = None,
        drop_last: bool = False,
    ) -> None:
        self._dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )

    def __iter__(self) -> Iterator:
        return iter(self._dataloader)

    def __len__(self) -> int:
        return len(self._dataloader)

    @property
    def batch_size(self) -> int:
        return self._dataloader.batch_size