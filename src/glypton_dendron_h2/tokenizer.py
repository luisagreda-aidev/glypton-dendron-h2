"""Exact lossless byte-level BPE-2048 tokenizer (100% compatible with Rust Glypton-LM)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

_PUNCT_BYTES = set(b".,;:!?()[]{}\"'/-")
_NL_BYTES = {10, 13}
_SP_BYTES = {32, 9}


def _pretokenize_bytes(data: bytes) -> List[bytes]:
    n = len(data)
    if n == 0:
        return []
    out: List[bytes] = []
    i = 0
    while i < n:
        b = data[i]
        if b in _NL_BYTES or b in _PUNCT_BYTES:
            out.append(data[i : i + 1])
            i += 1
        elif b in _SP_BYTES:
            s = i
            i += 1
            if i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                    i += 1
            out.append(data[s:i])
        else:
            s = i
            i += 1
            while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                i += 1
            out.append(data[s:i])
    return out


class ByteBpeTokenizer:
    """Lossless byte-level BPE tokenizer with deterministic Rust-parity merge ranking."""

    def __init__(self, json_path: Path):
        cfg = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.vocab_size = int(cfg["vocab_size"])
        sp = cfg.get("special_tokens", {})
        self.bos_id = sp.get("<BOS>", 256)
        self.eos_id = sp.get("<EOS>", 257)
        self.pretok = cfg.get("pretokenizer", "") == "ascii_space_prefix_punct_v1"
        self.id_to_bytes = [b""] * self.vocab_size
        for b in range(256):
            self.id_to_bytes[b] = bytes([b])
        self.merge_rank: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, triple in enumerate(cfg.get("merges", [])):
            a, b, mid = int(triple[0]), int(triple[1]), int(triple[2])
            self.merge_rank[(a, b)] = (rank, mid)
            self.id_to_bytes[mid] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self.token_byte_lens = np.array([len(x) for x in self.id_to_bytes], dtype=np.int32)
        self._chunk_cache: Dict[bytes, List[int]] = {}

    def _encode_chunk(self, chunk: bytes) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        mr = self.merge_rank
        while len(ids) >= 2:
            best_rank, best_pair, best_new = 10**9, None, -1
            for i in range(len(ids) - 1):
                r = mr.get((ids[i], ids[i + 1]))
                if r is not None and r[0] < best_rank:
                    best_rank, best_pair, best_new = r[0], (ids[i], ids[i + 1]), r[1]
            if best_pair is None:
                break
            a, b = best_pair
            nxt, i, n = [], 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    nxt.append(best_new)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        if len(self._chunk_cache) < 500_000:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8", errors="replace")
        if not raw:
            return []
        out: List[int] = []
        if self.pretok:
            for ch in _pretokenize_bytes(raw):
                out.extend(self._encode_chunk(ch))
        else:
            out.extend(self._encode_chunk(raw))
        return out

    def encode_doc(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        out: List[int] = []
        if add_bos and self.bos_id is not None:
            out.append(self.bos_id)
        out.extend(self.encode(text))
        if add_eos and self.eos_id is not None:
            out.append(self.eos_id)
        return out

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for i in ids:
            if 0 <= i < self.vocab_size:
                buf.extend(self.id_to_bytes[i])
        return bytes(buf).decode("utf-8", errors="replace")


def split_raw_docs(text: str) -> List[str]:
    for sep in ("\n<EOS>\n", "\n<DOC>\n", "\n<|endoftext|>\n"):
        if sep in text:
            return [d.strip() for d in text.split(sep) if len(d.strip()) > 20]
    return [d.strip() for d in text.split("\n\n") if len(d.strip()) > 20]
