from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from .lexicon import MODERN_TO_CLASSICAL, STOPWORDS
from .model import ModelConfig, SpringAutumnGPT
from .styles import Style, load_styles
from .tokenizer import CharTokenizer

ARTIFACTS_DIR = Path("artifacts")
FORBIDDEN_TOKENS = {"<pad>", "<bos>", "<unk>"} | {f"<style:{i}>" for i in range(64)}
HEADER_JUNK = (
    "春秋传卷",
    "经部",
    "四库全书",
    "胡氏春秋传",
    "宋胡安国撰",
    "宋胡安国",
    "胡安国曰",
    "胡安国",
    "钦定",
)


@dataclass(slots=True)
class Generated:
    query: str
    style: Style
    gloss: str
    keywords: list[str]
    seed: str
    text: str
    score: float


@dataclass(slots=True)
class Bundle:
    model: SpringAutumnGPT
    tokenizer: CharTokenizer
    styles: list[Style]
    config: ModelConfig
    device: torch.device

    @classmethod
    def load(
        cls,
        artifacts_dir: Path | str = ARTIFACTS_DIR,
        device: str | None = None,
    ) -> "Bundle":
        artifacts_dir = Path(artifacts_dir)
        if not (artifacts_dir / "model.pt").exists():
            raise FileNotFoundError(
                f"未找到模型 {artifacts_dir / 'model.pt'}。请先运行 `uv run spring-autumn train`。"
            )
        config = ModelConfig.from_dict(
            json.loads((artifacts_dir / "config.json").read_text(encoding="utf-8"))
        )
        tokenizer = CharTokenizer.load(artifacts_dir / "tokenizer.json")
        styles = load_styles(artifacts_dir / "styles.json")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_device = torch.device(device)
        model = SpringAutumnGPT(config)
        state = torch.load(artifacts_dir / "model.pt", map_location=torch_device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
        model.to(torch_device)
        model.eval()
        return cls(model=model, tokenizer=tokenizer, styles=styles, config=config, device=torch_device)


def classicalize(query: str) -> tuple[str, list[str]]:
    """Greedily replace modern words and return (gloss, topical keywords)."""
    lowered = query.lower()
    gloss: list[str] = []
    keywords: list[str] = []
    i = 0
    while i < len(lowered):
        matched = None
        for width in (4, 3, 2, 1):
            candidate = lowered[i : i + width]
            if candidate and candidate in MODERN_TO_CLASSICAL:
                matched = (candidate, MODERN_TO_CLASSICAL[candidate])
                break
        if matched:
            word, classical = matched
            gloss.append(classical)
            if classical not in STOPWORDS and len(keywords) < 8:
                if classical not in keywords:
                    keywords.append(classical)
            i += len(word)
            continue
        ch = query[i]
        if "\u4e00" <= ch <= "\u9fff":
            gloss.append(ch)
            if ch not in STOPWORDS and len(keywords) < 8 and ch not in keywords:
                keywords.append(ch)
        i += 1
    return "".join(gloss), keywords


TIME_WORDS = {"今", "今日", "明日", "昨日", "昔", "时", "后"}
IMPORTANT_WORDS = {
    "疲", "喜", "悲", "怒", "惧", "忧", "乐", "善", "恶", "困", "饥", "渴",
    "痛", "疾", "爱", "怨", "梦", "死", "生", "战", "盟", "弑", "葬", "灾",
}


def _keyword_phrase(keywords: list[str]) -> str:
    # Chinese sentences usually put the focus at the end.  Taking the last two
    # content words (and avoiding bare time words) gives much better seeds
    # than picking the first nouns we happen to see.
    words = list(dict.fromkeys(keywords))
    content = [w for w in words if w not in TIME_WORDS] or words
    picked: list[str] = []
    for word in reversed(content):
        if len("".join(picked)) + len(word) > 8:
            continue
        picked.insert(0, word)
        if len(picked) == 2:
            break
    if not picked:
        return "今日之事"
    if len(picked) == 1:
        return picked[0]
    return f"{picked[0]}与{picked[1]}"


def make_seed(query: str, style: Style) -> tuple[str, str, list[str]]:
    gloss, keywords = classicalize(query)
    phrase = _keyword_phrase(keywords)
    seed = style.frame.format(phrase)
    return gloss, seed, keywords


@torch.inference_mode()
def sample_continuation(
    bundle: Bundle,
    seed: str,
    style_id: int,
    *,
    max_new_tokens: int = 180,
    temperature: float = 0.95,
    top_k: int = 60,
    repetition_penalty: float = 1.12,
    min_new_tokens: int = 40,
    rng: random.Random | None = None,
) -> str:
    tokenizer = bundle.tokenizer
    model = bundle.model
    device = bundle.device
    rng = rng or random.Random()

    prompt = [tokenizer.bos_id, tokenizer.style_id(style_id)]
    prompt.extend(tokenizer.encode(seed, drop_unknown=True))
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    generated: list[int] = []
    generator = torch.Generator(device=device)
    generator.manual_seed(rng.randrange(2**31))

    forbidden = {
        tokenizer.token_to_id[t]
        for t in FORBIDDEN_TOKENS
        if t in tokenizer.token_to_id
    }
    for _ in range(max_new_tokens):
        context = idx[:, -bundle.config.block_size :]
        logits, _ = model(context)
        logits = logits[0, -1].float()
        if forbidden:
            logits[list(forbidden)] = -float("inf")
        logits[tokenizer.unk_id] = -float("inf")

        if generated and repetition_penalty != 1.0:
            recent = generated[-64:]
            for token_id, count in Counter(recent).items():
                if logits[token_id] > 0:
                    logits[token_id] /= repetition_penalty ** count
                else:
                    logits[token_id] *= repetition_penalty ** count

        if top_k > 0:
            k = min(top_k, logits.size(-1))
            values, indices = torch.topk(logits, k)
            probs = torch.softmax(values / max(temperature, 1e-5), dim=-1)
            choice = torch.multinomial(probs, 1, generator=generator)
            next_id = int(indices[choice])
        else:
            probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=generator))

        generated.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

        if next_id == tokenizer.eos_id:
            break
        if len(generated) >= min_new_tokens:
            ch = tokenizer.id_to_token.get(next_id, "")
            if ch in "。！？":
                break
    return tokenizer.decode(generated)


def _ngram_repeat_ratio(text: str, n: int = 3) -> float:
    if len(text) <= n:
        return 0.0
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    counts = Counter(grams)
    return (max(counts.values()) - 1) / max(1, len(grams))


def _style_score(text: str, style: Style) -> float:
    if not text:
        return -10.0
    chars = Counter(text)
    bigrams = Counter(text[i : i + 2] for i in range(len(text) - 1))
    trigrams = Counter(text[i : i + 3] for i in range(len(text) - 2))
    score = 0.0
    for marker in style.markers:
        if len(marker) == 1:
            score += 1.8 * chars.get(marker, 0)
        elif len(marker) == 2:
            score += 2.4 * bigrams.get(marker, 0)
        elif len(marker) == 3:
            score += 3.0 * trigrams.get(marker, 0)
    return score / max(1, len(text))


def postprocess(text: str, seed: str) -> str:
    text = text.replace("\n", "").replace("　", "")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"([，。；：？！])\1+", r"\1", text)
    text = text.lstrip("，。；：？！、")
    for junk in HEADER_JUNK:
        text = text.replace(junk, "")
    # A continuation can begin with an orphaned particle from the middle of a
    # sentence; drop it rather than opening the reply with "也。".
    text = re.sub(r"^(?:也|矣|焉|哉|乎|者|之|而|则|故|其|此|是)(?=[，。；：？！])", "", text)
    # Models sometimes echo the tail of the prompt.
    tail = seed[-8:]
    for width in range(len(tail), 3, -1):
        if text.startswith(tail[-width:]):
            text = text[width:]
            break
    # Prefer stopping at a sentence boundary, but keep enough body text.
    end = max(text.rfind("。"), text.rfind("！"), text.rfind("？"))
    if end >= 30:
        text = text[: end + 1]
    if text and text[-1] not in "。！？":
        text = text.rstrip("，、；：") + "。"
    return text.lstrip("，。；：？！、")


def generate(
    bundle: Bundle,
    query: str,
    *,
    style_id: int | None = None,
    candidates: int = 3,
    temperature: float = 0.95,
    top_k: int = 60,
    repetition_penalty: float = 1.12,
    seed: int | None = None,
) -> Generated:
    rng = random.Random(seed)
    if style_id is None:
        style_id = rng.randrange(len(bundle.styles))
    style_id = max(0, min(style_id, len(bundle.styles) - 1))
    style = bundle.styles[style_id]
    gloss, seed_text, keywords = make_seed(query, style)

    best: tuple[float, str] | None = None
    for _ in range(max(1, candidates)):
        raw = sample_continuation(
            bundle,
            seed_text,
            style_id,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        text = postprocess(raw, seed_text)
        if len(text) < 20:
            continue
        # Penalise the raw continuation before postprocess strips the junk,
        # otherwise every candidate would look clean.
        junk_penalty = sum(raw.count(junk) for junk in HEADER_JUNK)
        score = (
            _style_score(text, style)
            + 0.4 * (text[-1] in "。！？")
            - 3.0 * _ngram_repeat_ratio(text)
            - 0.0015 * abs(len(text) - 110)
            - 8.0 * junk_penalty
        )
        if best is None or score > best[0]:
            best = (score, text)
    if best is None:
        best = (0.0, "子曰：不可说也。")
    continuation = best[1]
    if seed_text.endswith(("？", "?")):
        continuation = re.sub(r"^曰[：:]?", "", continuation)
        answer = f"{seed_text}曰：{continuation}"
    else:
        answer = f"{seed_text}{continuation}"
    return Generated(
        query=query,
        style=style,
        gloss=gloss,
        keywords=keywords,
        seed=seed_text,
        text=answer,
        score=best[0],
    )
