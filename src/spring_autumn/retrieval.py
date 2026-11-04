from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .corpus import Corpus

SENTENCE_SPLIT = re.compile(r"[。！？\n]+")
PUNCT = "，。；：？！、"
TIME_WORDS = {"今", "今日", "明日", "昨日", "昔", "时", "后"}


def _clean_sentence(sentence: str) -> str:
    sentence = sentence.strip("，、；： ")
    sentence = re.sub(r"[，、]{2,}", "，", sentence)
    return sentence


def build_sentence_bank(
    corpus: Corpus,
    n_styles: int,
    *,
    max_per_style: int = 4000,
    min_len: int = 8,
    max_len: int = 48,
    seed: int = 42,
) -> list[dict]:
    """Collect short, well-formed sentences for retrieval-augmented replies."""
    rng = random.Random(seed)
    by_style: dict[int, list[str]] = defaultdict(list)
    for work in corpus.works:
        if work.style_id < 0:
            continue
        for raw in SENTENCE_SPLIT.split(work.text):
            sentence = _clean_sentence(raw)
            if not (min_len <= len(sentence) <= max_len):
                continue
            if any(junk in sentence for junk in ("钦定", "四库全书", "经部", "音注")):
                continue
            if not any(ch in sentence for ch in "，。；：？！、曰也矣焉哉"):
                continue
            by_style[work.style_id].append(sentence)

    bank: list[dict] = []
    for style_id in range(n_styles):
        sentences = list(dict.fromkeys(by_style.get(style_id, [])))
        rng.shuffle(sentences)
        for sentence in sentences[:max_per_style]:
            bank.append({"text": sentence, "style": style_id})
    return bank


def save_sentence_bank(bank: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(bank, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


class SentenceBank:
    def __init__(self, items: list[dict]):
        self.by_style: dict[int, list[str]] = defaultdict(list)
        self.all_sentences: list[str] = []
        for item in items:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            style_id = int(item.get("style", -1))
            self.by_style[style_id].append(text)
            self.all_sentences.append(text)

    @classmethod
    def load(cls, path: Path) -> "SentenceBank | None":
        if not path.exists():
            return None
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return cls(items)

    @staticmethod
    def _score(sentence: str, gloss: str, keywords: list[str]) -> float:
        content_keywords = [k for k in keywords if k not in TIME_WORDS]
        if not content_keywords:
            return 0.0
        score = 0.0
        hits = 0
        for keyword in content_keywords:
            if keyword and keyword in sentence:
                hits += 1
                score += 3.0 if len(keyword) > 1 else 1.5
        content = "".join(ch for ch in gloss if ch not in PUNCT)
        bigram_hits = 0
        if len(content) >= 2:
            bigrams = {content[i : i + 2] for i in range(len(content) - 1)}
            bigram_hits = sum(1 for bg in bigrams if bg in sentence)
            score += 2.0 * bigram_hits / max(1, len(bigrams))
        if len(content) >= 3 and content in sentence:
            score += 6.0
        if 10 <= len(sentence) <= 40:
            score += 0.4
        # One incidental word is not enough; this was exactly the
        # "断章取义" failure mode.  Require a contiguous phrase overlap
        # (or, for a two-character topic, the whole topic).
        if len(content) <= 2:
            if bigram_hits < 1:
                return 0.0
        elif content not in sentence and bigram_hits < 2:
            return 0.0
        if hits < 1:
            return 0.0
        return score

    @staticmethod
    def _pick(
        scored: list[tuple[float, str]],
        rng: random.Random | None,
        min_score: float,
    ) -> str | None:
        candidates = [(score, sentence) for score, sentence in scored if score >= min_score]
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        top = candidates[:3]
        return (rng or random).choice(top)[1]

    def retrieve(
        self,
        gloss: str,
        keywords: list[str],
        style_id: int,
        *,
        min_score: float = 3.0,
        rng: random.Random | None = None,
    ) -> str | None:
        if not keywords:
            return None
        same_style = self.by_style.get(style_id, [])
        scored = [
            (self._score(sentence, gloss, keywords), sentence) for sentence in same_style
        ]
        picked = self._pick(scored, rng, min_score)
        if picked is not None:
            return picked
        # A style may have no matching sentence; borrow from another style.
        scored = [
            (self._score(sentence, gloss, keywords), sentence) for sentence in self.all_sentences
        ]
        return self._pick(scored, rng, min_score)
