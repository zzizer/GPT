
import re
from collections import Counter

SPLIT = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges):
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.cache = {}

    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        words = Counter(tuple(c.encode("utf-8")) for c in SPLIT.findall(text))
        merges = []
        for new_id in range(256, vocab_size):
            pairs = Counter()
            for ids, n in words.items():
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merges.append(best)
            words = {tuple(merge(list(ids), best, new_id)): n for ids, n in words.items()}
            if verbose and len(merges) <= 10:
                tok = cls(merges)
                print(f"merge {len(merges):3}: {tok.vocab[new_id]!r:14} seen {pairs[best]} times")
        return cls(merges)

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def encode_chunk(self, chunk):
        if chunk in self.cache:
            return self.cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self.cache[chunk] = ids
        return ids

    def encode(self, text):
        return [i for chunk in SPLIT.findall(text) for i in self.encode_chunk(chunk)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "bpe", "merges": [list(p) for p in self.merges]}
