"""Zero-PyTorch Hugging Face `tokenizer.json` BPE / Unigram codec for Setun CLI & M1."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

SPIECE_UNDERLINE = "\u2581"


@dataclass
class HFTokenizerLite:
    """Minimal deterministic Hugging Face `tokenizer.json` BPE/Unigram encoder & decoder."""

    model_type: str
    tok_to_id: dict[str, int]
    id_to_tok: dict[int, str]
    bpe_ranks: dict[tuple[str, str], int]
    unigram_scores: dict[str, float]
    bos_id: int
    eos_id: int
    unk_id: int
    prepend_space: bool

    @classmethod
    def from_file(cls, path: Path | str) -> HFTokenizerLite:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model_obj = raw.get("model", {})
        mtype = str(model_obj.get("type", "BPE"))
        tok_to_id: dict[str, int] = {}
        unigram_scores: dict[str, float] = {}
        bpe_ranks: dict[tuple[str, str], int] = {}

        if mtype == "Unigram":
            for idx, entry in enumerate(model_obj.get("vocab", [])):
                piece, score = str(entry[0]), float(entry[1])
                tok_to_id[piece] = idx
                unigram_scores[piece] = score
        else:
            for piece, idx in model_obj.get("vocab", {}).items():
                tok_to_id[str(piece)] = int(idx)
            for rank, mg in enumerate(model_obj.get("merges", [])):
                if isinstance(mg, list) and len(mg) == 2:
                    bpe_ranks[(str(mg[0]), str(mg[1]))] = rank
                elif isinstance(mg, str) and " " in mg:
                    a, b = mg.split(" ", 1)
                    bpe_ranks[(a, b)] = rank

        for added in raw.get("added_tokens", []):
            tok_to_id[str(added["content"])] = int(added["id"])

        id_to_tok = {v: k for k, v in tok_to_id.items()}
        bos_id = tok_to_id.get("<s>", tok_to_id.get("<|begin_of_text|>", 1))
        eos_id = tok_to_id.get("</s>", tok_to_id.get("<|end_of_text|>", 2))
        unk_id = tok_to_id.get("<unk>", 0)
        prepend_space = any(SPIECE_UNDERLINE in k for k in tok_to_id)

        return cls(
            model_type=mtype,
            tok_to_id=tok_to_id,
            id_to_tok=id_to_tok,
            bpe_ranks=bpe_ranks,
            unigram_scores=unigram_scores,
            bos_id=bos_id,
            eos_id=eos_id,
            unk_id=unk_id,
            prepend_space=prepend_space,
        )

    def _encode_bpe(self, norm: str) -> list[int]:
        syms = list(norm)
        while len(syms) >= 2:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**12
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best_pair:
                    merged.append(syms[i] + syms[i + 1])
                    i += 2
                else:
                    merged.append(syms[i])
                    i += 1
            syms = merged

        ids: list[int] = []
        for s in syms:
            if s in self.tok_to_id:
                ids.append(self.tok_to_id[s])
            else:
                for b in s.encode("utf-8"):
                    ids.append(self.tok_to_id.get(f"<0x{b:02X}>", self.unk_id))
        return ids

    def _encode_unigram(self, norm: str) -> list[int]:
        n = len(norm)
        best_score = [-math.inf] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_id = [self.unk_id] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] == -math.inf:
                continue
            max_end = min(n, i + 32)
            matched = False
            for j in range(i + 1, max_end + 1):
                sub = norm[i:j]
                if sub in self.unigram_scores:
                    matched = True
                    cand = best_score[i] + self.unigram_scores[sub]
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_id[j] = self.tok_to_id[sub]
            if not matched:
                cand = best_score[i] - 50.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    ch_b = norm[i].encode("utf-8")[0]
                    best_id[i + 1] = self.tok_to_id.get(f"<0x{ch_b:02X}>", self.unk_id)

        rev_ids: list[int] = []
        cur = n
        while cur > 0:
            rev_ids.append(best_id[cur])
            cur = best_prev[cur]
        rev_ids.reverse()
        return rev_ids

    def encode(self, text: str, *, add_bos: bool = True) -> list[int]:
        if text == "":
            return [self.bos_id] if add_bos else []
        norm = (
            (SPIECE_UNDERLINE + text).replace(" ", SPIECE_UNDERLINE) if self.prepend_space else text
        )
        body = (
            self._encode_unigram(norm) if self.model_type == "Unigram" else self._encode_bpe(norm)
        )
        return ([self.bos_id] + body) if add_bos else body

    def decode(self, token_ids: list[int] | tuple[int, ...]) -> str:
        pieces: list[str] = []
        byte_buf = bytearray()
        for tid in token_ids:
            if tid in (self.bos_id, self.eos_id):
                continue
            tok = self.id_to_tok.get(int(tid), "")
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                byte_buf.append(int(tok[3:5], 16))
            else:
                if byte_buf:
                    pieces.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                pieces.append(tok)
        if byte_buf:
            pieces.append(byte_buf.decode("utf-8", errors="replace"))
        joined = "".join(pieces).replace(SPIECE_UNDERLINE, " ")
        return joined[1:] if (self.prepend_space and joined.startswith(" ")) else joined
