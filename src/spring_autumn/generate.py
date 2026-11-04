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
from .retrieval import SentenceBank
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
CANONICAL_PREFIXES = ("公羊", "谷梁", "左氏", "胡氏", "董子")

# Each style gets several syntactic entries, so the reply does not always
# begin with the same "X者何？" formula.  Frames contain the whole topic;
# cues are short lead-ins that the model continues from.
FRAME_POOLS: dict[str, dict[str, list[str]]] = {
    "公羊": {
        "frames": ["{}者何？", "{}何以书？", "曷为{}？", "{}，何也？", "{}孰谓？"],
        "cues": ["传曰：", "君子曰：", "何以书？", "子曰："],
    },
    "谷梁": {
        "frames": ["{}之义奈何？", "{}，何也？", "其言{}何也？", "{}，非正也。"],
        "cues": ["传曰：", "君子曰：", "其义何也？", "故曰："],
    },
    "左氏": {
        "frames": ["{}，何也？", "初，{}。", "{}，事之始也。", "书曰：{}。"],
        "cues": ["君子曰：", "书曰：", "传曰：", "初，"],
    },
    "胡氏": {
        "frames": ["{}之义如何？", "{}，圣人何以书之？", "论曰：{}。", "{}，不可不察也。"],
        "cues": ["论曰：", "按：", "传曰：", "圣人曰："],
    },
    "董子": {
        "frames": ["{}，何谓也？", "{}，天地之应也。", "{}者，何也？", "{}，其理奈何？"],
        "cues": ["对曰：", "故曰：", "天之道，", "传曰："],
    },
    "generic": {
        "frames": ["按：{}，", "{}之事，", "传曰：{}，", "论曰：{}，", "或曰：{}，"],
        "cues": ["按：", "传曰：", "论曰：", "或曰：", "君子曰：", "曰："],
    },
}
COMMENTARY_MARKER_WEIGHTS = {
    "注": 0.6,
    "疏": 0.6,
    "解云": 1.0,
    "音义": 1.2,
    "音注": 1.2,
    "臣谨": 0.8,
    "集说": 0.8,
    "按": 0.6,
    "反下": 1.8,
    "反同": 1.8,
    "反": 0.08,
}
TOPIC_OPENERS = {
    "公羊": ["夫{topic}。", "且{topic}。", "然{topic}。", "故{topic}。", "{topic}。"],
    "谷梁": ["夫{topic}。", "且{topic}。", "若{topic}。", "论{topic}。", "{topic}。"],
    "左氏": ["初，{topic}。", "夫{topic}。", "若{topic}。", "且{topic}。", "{topic}。"],
    "胡氏": ["夫{topic}。", "论曰：{topic}。", "若{topic}。", "故{topic}。", "{topic}。"],
    "董子": ["夫{topic}。", "故{topic}。", "且{topic}。", "然{topic}。", "{topic}。"],
    "generic": ["夫{topic}。", "按：{topic}。", "若{topic}。", "论{topic}。", "{topic}。"],
}
TOPIC_CONCLUSIONS = {
    "公羊": ["此{topic}之谓也。", "其{topic}之谓乎？"],
    "谷梁": ["此{topic}之谓也。", "其曰{topic}，何也？"],
    "左氏": ["此{topic}之谓也。", "君子曰：{topic}，其是之谓乎。"],
    "胡氏": ["此{topic}之谓也。", "圣人书之，其以{topic}故与。"],
    "董子": ["此{topic}之谓也。", "天人之应，其{topic}之谓与。"],
    "generic": ["此{topic}之谓也。", "盖{topic}之谓也。", "其{topic}之谓乎。"],
}


@dataclass(slots=True)
class Generated:
    query: str
    style: Style
    gloss: str
    keywords: list[str]
    seed: str
    text: str
    score: float
    retrieved: str | None = None


@dataclass(slots=True)
class Bundle:
    model: SpringAutumnGPT
    tokenizer: CharTokenizer
    styles: list[Style]
    config: ModelConfig
    device: torch.device
    bank: SentenceBank | None = None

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
        bank = SentenceBank.load(artifacts_dir / "sentences.json")
        return cls(
            model=model,
            tokenizer=tokenizer,
            styles=styles,
            config=config,
            device=torch_device,
            bank=bank,
        )


def classicalize(query: str) -> tuple[str, list[str]]:
    """Greedily replace modern words and return (full gloss, keywords)."""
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
            if classical:
                gloss.append(classical)
                if (
                    classical not in STOPWORDS
                    and len(keywords) < 10
                    and classical not in keywords
                ):
                    keywords.append(classical)
            i += len(word)
            continue
        ch = query[i]
        if "\u4e00" <= ch <= "\u9fff":
            gloss.append(ch)
            if ch not in STOPWORDS and len(keywords) < 10 and ch not in keywords:
                keywords.append(ch)
        i += 1
    return "".join(gloss), keywords


def _clean_gloss(gloss: str, tokenizer: CharTokenizer) -> str:
    keep = set("，。；：？！、")
    text = "".join(ch for ch in gloss if ch in keep or tokenizer.is_known(ch))
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"[。；]{2,}", "。", text)
    text = text.strip("，。；：？！、")
    if len(text) > 48:
        cut = max(text.rfind(p, 0, 48) for p in "，。；：？！")
        text = text[:cut] if cut > 8 else text[:48]
    return text


def _frame_pool(style: Style) -> dict[str, list[str]]:
    for prefix, pool in FRAME_POOLS.items():
        if prefix != "generic" and style.name.startswith(prefix):
            return pool
    return FRAME_POOLS["generic"]


def make_seed(
    query: str,
    style: Style,
    tokenizer: CharTokenizer,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    gloss, keywords = classicalize(query)
    cleaned = _clean_gloss(gloss, tokenizer)
    topic = cleaned or "今日之事"
    pool = _frame_pool(style)
    # Half the time ask a question about the whole input; half the time state
    # it and let the model launch into commentary / narrative on its own.
    if rng.random() < 0.55:
        frame = rng.choice(pool["frames"])
        seed = frame.format(topic)
    else:
        cue = rng.choice(pool["cues"])
        seed = f"{topic}。{cue}"
    return cleaned, seed, keywords


@torch.inference_mode()
def sample_continuation(
    bundle: Bundle,
    seed: str,
    style_id: int,
    *,
    max_new_tokens: int = 240,
    temperature: float = 0.8,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    min_new_tokens: int = 100,
    min_sentences: int = 2,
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
    logprobs: list[float] = []
    sentence_endings = 0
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

        log_prob = torch.log_softmax(logits, dim=-1)
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            values, indices = torch.topk(logits, k)
            probs = torch.softmax(values / max(temperature, 1e-5), dim=-1)
            choice = torch.multinomial(probs, 1, generator=generator)
            next_id = int(indices[choice])
        else:
            probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=generator))

        logprobs.append(float(log_prob[next_id]))
        generated.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

        if next_id == tokenizer.eos_id:
            break
        ch = tokenizer.id_to_token.get(next_id, "")
        if ch in "。！？":
            sentence_endings += 1
            if len(generated) >= min_new_tokens and sentence_endings >= min_sentences:
                break
    avg_logprob = sum(logprobs) / max(1, len(logprobs))
    return tokenizer.decode(generated), avg_logprob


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


def _topic_score(text: str, gloss: str, keywords: list[str]) -> float:
    content = [ch for ch in gloss if ch not in "，。；：？！、"]
    if not content:
        return 0.0
    unique = set(content)
    char_overlap = sum(1 for ch in unique if ch in text) / max(1, len(unique))
    keyword_overlap = sum(1 for kw in keywords if kw and kw in text) / max(1, len(keywords))
    return 0.7 * char_overlap + 0.3 * keyword_overlap


def _rhythm_score(text: str) -> float:
    sentences = [s for s in re.split(r"[。！？]", text) if s.strip()]
    clauses = [c for c in re.split(r"[，。；：？！]", text) if c.strip()]
    if not clauses:
        return -2.0
    avg_clause = sum(len(c) for c in clauses) / len(clauses)
    max_clause = max(len(c) for c in clauses)
    punct = len(re.findall(r"[，。；：？！]", text)) / max(1, len(text))
    score = 0.0
    if 2 <= len(sentences) <= 5:
        score += 0.7
    elif len(sentences) <= 1:
        score -= 0.7
    if 5 <= avg_clause <= 20:
        score += 0.3
    if max_clause <= 28:
        score += 0.6
    elif max_clause > 42:
        score -= 1.8
    if 0.07 <= punct <= 0.22:
        score += 0.4
    elif punct < 0.04:
        score -= 0.8
    return score


def _canonical_penalty(text: str, style: Style) -> float:
    """Keep 经传 styles from drifting into later 注疏 diction."""
    if not style.name.startswith(CANONICAL_PREFIXES):
        return 0.0
    return -sum(text.count(marker) * weight for marker, weight in COMMENTARY_MARKER_WEIGHTS.items())


def _topic_present(text: str, topic: str) -> bool:
    if not topic:
        return False
    if topic in text:
        return True
    if len(topic) >= 4:
        bigrams = {topic[i : i + 2] for i in range(len(topic) - 1)}
        if bigrams:
            return sum(1 for bg in bigrams if bg in text) / len(bigrams) >= 0.6
    return False


def _topic_opener(topic: str, style: Style, rng: random.Random) -> str:
    for prefix, pool in TOPIC_OPENERS.items():
        if prefix != "generic" and style.name.startswith(prefix):
            return rng.choice(pool).format(topic=topic)
    return rng.choice(TOPIC_OPENERS["generic"]).format(topic=topic)


def _topic_conclusion(topic: str, style: Style, rng: random.Random) -> str:
    for prefix, pool in TOPIC_CONCLUSIONS.items():
        if prefix != "generic" and style.name.startswith(prefix):
            return rng.choice(pool).format(topic=topic)
    return rng.choice(TOPIC_CONCLUSIONS["generic"]).format(topic=topic)


def _as_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if text[-1] not in "。！？":
        text += "。"
    return text


def _strip_echo(text: str, seed: str, topic: str) -> str:
    """Remove a repeated prompt/topic at the start of the continuation."""
    for length in range(min(len(seed), len(text)), 4, -1):
        if text.startswith(seed[:length]):
            text = text[length:]
            break
    else:
        for connective in ("今", "夫", "若", "且", "然", "故", "初，", "初"):
            if text.startswith(connective + topic):
                text = text[len(connective + topic) :]
                break
        else:
            if text.startswith(topic):
                text = text[len(topic) :]
    return text.lstrip("，。；：？！、")


def _trim_sentences(text: str, max_sentences: int = 4, max_chars: int = 220) -> str:
    ends = [m.end() for m in re.finditer(r"[。！？]", text)]
    if not ends:
        return text
    kept = ends[:max_sentences]
    if kept and kept[-1] > max_chars:
        within = [end for end in kept if end <= max_chars]
        kept = within or kept[:1]
    return text[: kept[-1]]


def postprocess(text: str, seed: str) -> str:
    text = text.replace("\n", "").replace("　", "")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"([，。；：？！])\1+", r"\1", text)
    text = text.lstrip("，。；：？！、")
    for junk in HEADER_JUNK:
        text = text.replace(junk, "")
    # The prompt may already end in 传曰：/论曰：, so strip a duplicated cue.
    text = re.sub(r"^(?:对曰|传曰|君子曰|论曰|曰)[：:]?", "", text)
    text = re.sub(r"^(?:也|矣|焉|哉|乎|者|之|而|则|故|其|此|是)(?=[，。；：？！])", "", text)
    # Models sometimes echo the tail of the prompt.
    tail = seed[-10:]
    for width in range(len(tail), 3, -1):
        if text.startswith(tail[-width:]):
            text = text[width:]
            break
    text = _trim_sentences(text)
    if text and text[-1] not in "。！？":
        text = text.rstrip("，、；：") + "。"
    return text.lstrip("，。；：？！、")


def generate(
    bundle: Bundle,
    query: str,
    *,
    style_id: int | None = None,
    candidates: int = 4,
    temperature: float = 0.8,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
) -> Generated:
    rng = random.Random(seed)
    if style_id is None:
        style_id = rng.randrange(len(bundle.styles))
    style_id = max(0, min(style_id, len(bundle.styles) - 1))
    style = bundle.styles[style_id]
    gloss, seed_text, keywords = make_seed(query, style, bundle.tokenizer, rng)
    topic = gloss or "今日之事"
    retrieved = None
    if bundle.bank is not None:
        retrieved = bundle.bank.retrieve(gloss, keywords, style_id, rng=rng)
    retrieved_text = _as_sentence(retrieved) if retrieved else ""
    prompt_seed = f"{retrieved_text}{seed_text}" if retrieved_text else seed_text

    best: tuple[float, str] | None = None
    for _ in range(max(1, candidates)):
        raw, lm_score = sample_continuation(
            bundle,
            prompt_seed,
            style_id,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        text = postprocess(raw, prompt_seed)
        text = _strip_echo(text, prompt_seed, topic)
        if len(text) < 30:
            continue
        display = f"{retrieved_text}{text}" if retrieved_text else text
        # Penalise the raw continuation before postprocess strips the junk,
        # otherwise every candidate would look clean.
        junk_penalty = sum(raw.count(junk) for junk in HEADER_JUNK)
        score = (
            _style_score(display, style)
            + 4.0 * _topic_score(display, gloss, keywords)
            + _rhythm_score(display)
            + 0.4 * (display[-1] in "。！？")
            - 3.0 * _ngram_repeat_ratio(display)
            - 8.0 * junk_penalty
            + _canonical_penalty(display, style)
            + 1.2 * lm_score
        )
        if best is None or score > best[0]:
            best = (score, display)
    if best is None:
        best = (0.0, "子曰：不可说也。")
    text = best[1]
    # Without a retrieved opening sentence, make sure the whole input is
    # actually present.  The connective varies, so it is not the same
    # "short question + long answer" template every time.
    if not retrieved_text and not _topic_present(text, topic):
        roll = rng.random()
        if roll < 0.35:
            text = _topic_opener(topic, style, rng) + text.lstrip("，。；：？！、")
        elif roll < 0.90:
            text = text.rstrip("。！？") + "。" + _topic_conclusion(topic, style, rng)
        # 10% of the time leave the model's own opening alone; the 题 line
        # still shows what was asked, and the variety is worth it.
    return Generated(
        query=query,
        style=style,
        gloss=gloss,
        keywords=keywords,
        seed=seed_text,
        text=text,
        score=best[0],
        retrieved=retrieved,
    )
