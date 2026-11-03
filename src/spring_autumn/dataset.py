from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .corpus import Corpus, Work
from .tokenizer import CharTokenizer


@dataclass(slots=True)
class ChunkData:
    seqs: np.ndarray  # int32 [N, block_size + 1]
    style_ids: np.ndarray  # int16 [N]
    style_counts: dict[int, int]


class ChunkDataset(Dataset):
    def __init__(self, data: ChunkData):
        self.data = data

    def __len__(self) -> int:
        return len(self.data.seqs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = torch.from_numpy(self.data.seqs[index].astype(np.int64))
        return seq[:-1], seq[1:]


def _split_works(corpus: Corpus, val_ratio: float, seed: int) -> tuple[list[Work], list[Work]]:
    rng = random.Random(seed)
    by_style: dict[int, list[Work]] = {}
    for work in corpus.works:
        if work.style_id >= 0:
            by_style.setdefault(work.style_id, []).append(work)
    train: list[Work] = []
    val: list[Work] = []
    for style_id, works in sorted(by_style.items()):
        works = list(works)
        rng.shuffle(works)
        n_val = int(round(len(works) * val_ratio))
        if len(works) >= 4:
            n_val = max(1, n_val)
        # Keep at least one training work per style.
        n_val = min(n_val, max(0, len(works) - 1))
        val.extend(works[:n_val])
        train.extend(works[n_val:])
    return train, val


def _build_chunks(
    works: list[Work],
    tokenizer: CharTokenizer,
    block_size: int,
) -> ChunkData:
    by_style: dict[int, list[Work]] = {}
    for work in works:
        by_style.setdefault(work.style_id, []).append(work)

    text_len = block_size - 1
    seqs: list[np.ndarray] = []
    style_ids: list[int] = []
    style_counts: dict[int, int] = {}
    for style_id, style_works in sorted(by_style.items()):
        stream: list[int] = []
        for work in style_works:
            stream.extend(tokenizer.encode(work.text, drop_unknown=True))
            stream.append(tokenizer.eos_id)
        count = 0
        for start in range(0, len(stream) - 32, text_len):
            window = stream[start : start + text_len]
            if len(window) < text_len:
                break
            seq = np.empty(block_size + 1, dtype=np.int32)
            seq[0] = tokenizer.bos_id
            seq[1] = tokenizer.style_id(style_id)
            seq[2:] = window
            seqs.append(seq)
            style_ids.append(style_id)
            count += 1
        style_counts[style_id] = count
    if not seqs:
        raise RuntimeError("没有生成任何训练块，请检查语料和分词器。")
    return ChunkData(
        seqs=np.stack(seqs),
        style_ids=np.asarray(style_ids, dtype=np.int16),
        style_counts=style_counts,
    )


def build_dataset(
    corpus: Corpus,
    tokenizer: CharTokenizer,
    block_size: int,
    *,
    val_ratio: float = 0.04,
    seed: int = 42,
) -> tuple[ChunkData, ChunkData, list[Work], list[Work]]:
    train_works, val_works = _split_works(corpus, val_ratio, seed)
    train = _build_chunks(train_works, tokenizer, block_size)
    val = _build_chunks(val_works, tokenizer, block_size)
    return train, val, train_works, val_works


def make_sampler(data: ChunkData) -> WeightedRandomSampler:
    """Partially balance styles so small schools are not drowned out."""
    weights = np.empty(len(data.seqs), dtype=np.float64)
    for style_id, count in data.style_counts.items():
        mask = data.style_ids == style_id
        weights[mask] = 1.0 / max(1.0, count) ** 0.7
    weights /= weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(data.seqs),
        replacement=True,
    )
