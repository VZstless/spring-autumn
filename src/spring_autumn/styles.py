from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Corpus, Work

MAX_SAMPLE_PER_AUTHOR = 160_000
DEFAULT_N_STYLES = 8

# The three commentaries, the Hu commentary, and the Luxuriant Dew are so
# stylistically distinctive that letting k-means merge them with later
# commentary would destroy exactly the contrast we want to sample from.
# They become "anchor" styles; everything else is clustered by diction.
ANCHORS: list[tuple[str, str, str]] = [
    ("gongyang", "公羊问答", "{}者何？"),
    ("guliang", "谷梁义例", "{}之义奈何？"),
    ("zuozhuan", "左氏叙事", "{}，何也？"),
    ("hu", "胡氏义理", "{}之义如何？"),
    ("fanlu", "董子天人", "{}，何谓也？"),
]


@dataclass(slots=True)
class Style:
    id: int
    name: str
    authors: list[str]
    works: list[str]
    top_terms: list[str]
    frame: str
    markers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Style":
        return cls(**data)

    @property
    def display(self) -> str:
        sample = "、".join(self.works[:2])
        return f"{self.name}（{sample}）" if sample else self.name


def _anchor_key(work: Work) -> str | None:
    # Only the canonical text itself becomes an anchor.  Its later 注疏 are
    # written by different hands and are clustered with the other commentary,
    # otherwise 何休/杜预/孔颖达 would drown out 公羊高/左丘明.
    return {
        "春秋公羊传": "gongyang",
        "春秋谷梁传": "guliang",
        "春秋左传": "zuozhuan",
        "胡氏春秋传": "hu",
        "春秋繁露": "fanlu",
    }.get(work.name)


def _sample_text(works: list[Work], limit: int = MAX_SAMPLE_PER_AUTHOR) -> str:
    text = "\n".join(w.text for w in works)
    if len(text) <= limit:
        return text
    # Take several evenly spaced windows instead of only the beginning, which
    # is usually the 四库提要.
    windows = 8
    width = limit // windows
    starts = np.linspace(0, len(text) - width, windows).astype(int)
    return "\n".join(text[int(s) : int(s) + width] for s in starts)


def _pick_frame(terms: list[str]) -> str:
    term_set = set(terms[:120])
    if {"按", "考", "案"} & term_set:
        return "按：{}，"
    if {"曷", "何", "者"} & term_set:
        return "{}者何？"
    if {"曰", "传", "谓"} & term_set:
        return "传曰：{}，"
    return "{}之事，"


def _name_cluster(works: list[Work], terms: list[str]) -> str:
    by_dynasty: Counter[str] = Counter()
    for work in works:
        by_dynasty[work.dynasty or "?"] += len(work.text)
    total = max(1, sum(by_dynasty.values()))
    top_dynasty, top_chars = by_dynasty.most_common(1)[0]
    ratio = top_chars / total
    term_set = set(terms)
    if {"表卷", "大事表", "臣谨按", "舆地"} & term_set:
        return "考据表谱"
    if {"水经", "县东", "州府", "经注"} & term_set:
        return "清儒舆地"
    if top_dynasty == "清" and ratio >= 0.40:
        return "清儒考据"
    if ratio >= 0.55 and top_dynasty in {"宋", "元", "明", "清", "汉", "周", "晋", "唐"}:
        return {
            "宋": "宋儒旧说",
            "元": "元儒义例",
            "明": "明儒辨义",
            "清": "清儒考据",
            "汉": "汉儒故训",
            "周": "周代故训",
            "晋": "魏晋注家",
            "唐": "唐人义疏",
        }[top_dynasty]
    if {"解云", "释曰", "正义", "注", "疏"} & term_set:
        return "汉唐注疏"
    if {"程子", "张氏", "胡氏", "集说", "义理", "传曰"} & term_set:
        return "义理集说"
    return "经解汇纂"


def _cluster_remaining(
    works: list[Work],
    k: int,
    seed: int,
) -> list[list[Work]]:
    by_author: dict[str, list[Work]] = {}
    for work in works:
        by_author.setdefault(work.label, []).append(work)
    items = sorted(by_author.items())
    if len(items) <= k:
        return [works]
    docs = [_sample_text(ws) for _, ws in items]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        max_df=0.6,
        min_df=3,
        max_features=12_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectors = vectorizer.fit_transform(docs)

    labels: np.ndarray | None = None
    while k >= 2:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = model.fit_predict(vectors)
        counts = np.bincount(labels)
        if counts.min() >= 2:
            break
        k -= 1
    if labels is None:
        return [works]

    clusters: list[list[Work]] = []
    for style_id in range(int(labels.max()) + 1):
        cluster_works: list[Work] = []
        for i in np.flatnonzero(labels == style_id):
            cluster_works.extend(items[i][1])
        clusters.append(cluster_works)
    return clusters


def _style_markers(
    style_works: list[list[Work]],
    top_n: int = 60,
) -> list[list[str]]:
    docs = ["\n".join(w.text for w in works) for works in style_works]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.95,
        max_features=10_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(docs)
    names = np.asarray(vectorizer.get_feature_names_out())
    markers: list[list[str]] = []
    for i in range(matrix.shape[0]):
        row = matrix[i].toarray().ravel()
        top = np.argsort(row)[::-1][:top_n * 3]
        chosen: list[str] = []
        chars = 0
        grams = 0
        for idx in top:
            term = str(names[idx])
            if not term or any(ch in "\n，。；：？！、" for ch in term):
                continue
            if not all("\u4e00" <= ch <= "\u9fff" for ch in term):
                continue
            if len(term) == 1 and chars < top_n // 2:
                chosen.append(term)
                chars += 1
            elif 1 < len(term) <= 3 and grams < top_n // 2:
                chosen.append(term)
                grams += 1
            if len(chosen) >= top_n:
                break
        markers.append(chosen)
    return markers


def build_styles(
    corpus: Corpus,
    n_styles: int = DEFAULT_N_STYLES,
    seed: int = 42,
) -> list[Style]:
    """Separate the corpus into diction-based styles, then cluster the rest.

    The three commentaries, 胡传 and 春秋繁露 are anchored as their own styles.
    The remaining authors are grouped by char n-gram TF-IDF + k-means, i.e. by
    vocabulary and rhetorical habit rather than by chronology.
    """
    anchor_works: dict[str, list[Work]] = {key: [] for key, _, _ in ANCHORS}
    remaining: list[Work] = []
    for work in corpus.works:
        key = _anchor_key(work)
        if key:
            anchor_works[key].append(work)
        else:
            remaining.append(work)

    style_works: list[list[Work]] = []
    fixed_frames: list[str] = []
    anchor_names: list[str] = []
    for key, name, frame in ANCHORS:
        works = anchor_works[key]
        if works:
            style_works.append(works)
            fixed_frames.append(frame)
            anchor_names.append(name)

    n_clusters = max(2, n_styles - len(style_works))
    for cluster in _cluster_remaining(remaining, n_clusters, seed):
        style_works.append(cluster)
        fixed_frames.append("")

    markers = _style_markers(style_works, top_n=60)
    styles: list[Style] = []
    for i, works in enumerate(style_works):
        terms = markers[i]
        if fixed_frames[i]:
            frame = fixed_frames[i]
        else:
            frame = _pick_frame(terms)
        if i < len(anchor_names):
            name = anchor_names[i]
        else:
            name = _name_cluster(works, terms)
        works_sorted = sorted(works, key=lambda w: w.name)
        used = {style.name for style in styles}
        if name in used:
            index = 2
            while f"{name}·{index}" in used:
                index += 1
            name = f"{name}·{index}"
        styles.append(
            Style(
                id=len(styles),
                name=name,
                authors=sorted({w.label for w in works_sorted}),
                works=[w.name for w in works_sorted],
                top_terms=terms[:80],
                markers=terms,
                frame=frame,
            )
        )

    for style in styles:
        for work in corpus.works:
            if work.name in style.works:
                work.style_id = style.id
                work.sample = style.name
    return styles


def style_stats(corpus: Corpus, styles: list[Style]) -> dict[int, Counter]:
    stats: dict[int, Counter] = {s.id: Counter() for s in styles}
    for work in corpus.works:
        if work.style_id >= 0:
            stats[work.style_id].update(work.text)
    return stats


def save_styles(styles: list[Style], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([s.to_dict() for s in styles], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_styles(path: Path) -> list[Style]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Style.from_dict(item) for item in data]
