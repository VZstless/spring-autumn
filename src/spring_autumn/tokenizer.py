from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
BASE_SPECIALS = [PAD, BOS, EOS, UNK]
KEEP_PUNCT = "，。；：？！、"


class CharTokenizer:
    """Character-level tokenizer with one control token per style."""

    def __init__(self, chars: list[str], n_styles: int):
        self.chars = chars
        self.n_styles = n_styles
        self.specials = BASE_SPECIALS + [f"<style:{i}>" for i in range(n_styles)]
        self.token_to_id = {tok: i for i, tok in enumerate(self.specials)}
        offset = len(self.specials)
        for i, ch in enumerate(chars):
            self.token_to_id[ch] = offset + i
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.pad_id = self.token_to_id[PAD]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.unk_id = self.token_to_id[UNK]
        self.style_offset = len(BASE_SPECIALS)

    def __len__(self) -> int:
        return len(self.token_to_id)

    @property
    def vocab_size(self) -> int:
        return len(self)

    def style_id(self, style: int) -> int:
        return self.style_offset + style

    def encode(self, text: str, *, drop_unknown: bool = False) -> list[int]:
        ids: list[int] = []
        for ch in text:
            token_id = self.token_to_id.get(ch)
            if token_id is None:
                if drop_unknown:
                    continue
                token_id = self.unk_id
            ids.append(token_id)
        return ids

    def decode(self, ids: list[int] | tuple[int, ...], *, skip_special: bool = True) -> str:
        out: list[str] = []
        for token_id in ids:
            token = self.id_to_token.get(int(token_id), "")
            if skip_special and token.startswith("<"):
                continue
            out.append(token)
        return "".join(out)

    def is_known(self, ch: str) -> bool:
        return ch in self.token_to_id

    def to_dict(self) -> dict:
        return {"chars": self.chars, "n_styles": self.n_styles}

    @classmethod
    def from_dict(cls, data: dict) -> "CharTokenizer":
        return cls(chars=list(data["chars"]), n_styles=int(data["n_styles"]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def build_tokenizer(
    texts: list[str],
    n_styles: int,
    *,
    min_freq: int = 3,
    max_chars: int = 8000,
) -> CharTokenizer:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text)
    # Punctuation should survive even if a rare mark falls below min_freq.
    for ch in KEEP_PUNCT:
        counter[ch] = max(counter[ch], min_freq)
    ordered = [
        ch
        for ch, freq in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        if freq >= min_freq and (("\u4e00" <= ch <= "\u9fff") or ch in KEEP_PUNCT)
    ]
    return CharTokenizer(ordered[:max_chars], n_styles)
