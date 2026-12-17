# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-004: Byte-Level BPE Tokenizer

Source teardown: ../../questions/COD/COD-004_BPE Tokenizer 核心训练与编码.md
"""

from collections import Counter
from typing import Dict, List, Tuple

class SimpleBPETokenizer:
    def __init__(self):
        # (token_a, token_b) -> new_token_id
        # Python 3.7+ 字典保序，且 new_token_id 严格递增，天然等价于 merge_rank
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _get_pair_stats(ids: List[int]) -> Counter:
        counts = Counter()
        for pair in zip(ids, ids[1:]):
            counts[pair] += 1
        return counts

    @staticmethod
    def _merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        merged = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str, vocab_size: int):
        assert vocab_size >= 256, "vocab_size must be at least 256 for byte-level BPE"
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        for i in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            # 找出当前出现频率最高的相邻 token 对
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            # 关键：必须选在 merges 表中 rank 最小（new_id 最小）的 pair！
            best_pair = min(
                stats,
                key=lambda p: self.merges.get(p, float("inf"))
            )
            if best_pair not in self.merges:
                break  # 当前序列中已无任何可合并的 pair
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")
