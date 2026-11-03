from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_DIR = Path("static/春秋")

# The four库 editions often omit the author in the header, or the text is a
# canonical work whose author is well known.  Keep a small override table for
# the works that would otherwise become "佚名".
AUTHOR_OVERRIDES: dict[str, tuple[str, str]] = {
    "春秋左传": ("周", "左丘明"),
    "春秋左传正义": ("晋", "杜预"),
    "春秋左传注疏": ("晋", "杜预"),
    "左传杜林合注": ("晋", "杜预"),
    "春秋左传属事": ("明", "傅逊"),
    "春秋左传要义": ("宋", "魏了翁"),
    "春秋公羊传": ("周", "公羊高"),
    "春秋公羊传注疏": ("汉", "何休"),
    "春秋谷梁传": ("周", "谷梁赤"),
    "春秋穀梁传注疏": ("晋", "范甯"),
    "春秋谷梁传注疏": ("晋", "范甯"),
    "春秋繁露": ("汉", "董仲舒"),
    "春秋繁露义证": ("清", "苏舆"),
    "胡氏春秋传": ("宋", "胡安国"),
    "春秋胡传附录纂疏": ("元", "汪克宽"),
    "春秋胡传考误": ("明", "袁仁"),
    "春秋胡氏传辨疑": ("明", "陆粲"),
    "春秋集义": ("宋", "李明复"),
    "春秋集传详说": ("宋", "家铉翁"),
    "春秋集传释义大成": ("元", "俞皋"),
    "春秋大全": ("明", "胡广等"),
    "春秋会通": ("元", "李廉"),
    "春秋属辞": ("元", "赵汸"),
    "春秋本义": ("元", "程端学"),
    "春秋诸国统纪": ("元", "齐履谦"),
    "春秋通义": ("宋", "佚名"),
    "春秋通论": ("宋", "佚名"),
    "钦定春秋传说汇纂": ("清", "王掞等"),
    "日讲春秋解义": ("清", "康熙等"),
    "御纂春秋直解": ("清", "乾隆等"),
    "马王堆帛书之春秋事语": ("汉", "佚名"),
    "发墨守": ("汉", "郑玄"),
    "箴膏肓": ("汉", "郑玄"),
    "起废疾": ("汉", "郑玄"),
}

DYNASTIES = ("國朝", "国朝", "周", "秦", "漢", "汉", "魏", "晋", "晉", "唐", "宋", "元", "明", "清")
DYNASTY_NORMAL = {"國朝": "清", "国朝": "清", "漢": "汉", "晉": "晋"}

_HEADER_NOISE = (
    "钦定四库全书",
    "欽定四庫全書",
    "经部五",
    "經部五",
    "春秋类",
    "春秋類",
    "提要",
    "总纂官",
    "總纂官",
    "总校官",
    "總校官",
)


@dataclass(slots=True)
class Work:
    name: str
    path: Path
    author: str
    dynasty: str
    text: str
    style_id: int = -1
    sample: str = ""

    @property
    def label(self) -> str:
        if self.dynasty:
            return f"{self.dynasty}·{self.author}"
        return self.author


@dataclass(slots=True)
class Corpus:
    works: list[Work]
    authors: dict[str, list[Work]] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(w.text for w in self.works)


def _author_from_header(raw: str) -> tuple[str, str]:
    head = raw[:6000]
    # "宋刘敞撰" / "国朝顾炎武撰" are common in 四库提要 prose.
    m = re.search(
        rf"(?:^|[　\s])({'|'.join(DYNASTIES)})\s*([\u4e00-\u9fff]{{2,4}})\s*撰",
        head,
    )
    if m:
        dynasty, author = m.group(1), m.group(2)
        if not any(x in author for x in ("钦定", "御纂", "等谨", "臣等")):
            return DYNASTY_NORMAL.get(dynasty, dynasty), author
    m = re.search(r"(?:^|[　\s])([\u4e00-\u9fff]{2,4})\s*撰", head)
    if m:
        author = m.group(1)
        if not any(x in author for x in ("钦定", "御纂", "等谨", "臣等")):
            return "", author
    return "", ""


def clean_text(raw: str) -> str:
    """Reduce a 四库 text file to a stream of classical Chinese characters.

    We keep CJK characters and the punctuation that carries prosodic / dialogic
    information.  Rare private-use glyphs (OCR artefacts), Latin letters,
    digits, and most brackets are removed.  The result is deliberately
    tokenizer-friendly: one character is one token.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Spaces (including NBSP / ideographic space) inside running headers split
    # names like 宋胡安国撰; remove them before the header regexes run.
    text = re.sub(r"[^\S\n]+", "", text)
    # Private-use and replacement characters are almost always OCR damage.
    text = re.sub(r"[\ue000-\uf8ff\ufffd]", "", text)
    # 胡氏春秋传 (and a few other 四库本) interleave 音注 reading glosses with
    # the text.  They occupy a whole line and would teach the model to emit
    # dictionary fragments instead of 义理.
    text = re.sub(r"音注[^\n]*", "", text)
    # Running headers repeat at the start of every 卷 and are high-salience
    # memorisation bait ("春秋传卷十一宋胡安国撰...").  They are cataloguing,
    # not prose, so drop them.
    text = re.sub(r"(?:钦定四库全书|欽定四庫全書)?(?:经部五|經部五)?(?:经部|經部)?春秋类", "", text)
    text = re.sub(r"[\u4e00-\u9fff]{2,10}卷[一二三四五六七八九十百零〇]+", "", text)
    text = re.sub(r"(?:周|秦|汉|漢|魏|晋|晉|唐|宋|元|明|清|国朝|國朝)[\u4e00-\u9fff]{2,4}撰", "", text)
    text = re.sub(r"(?:^|\n)[\u4e00-\u9fff]{2,4}撰", "\n", text)
    text = re.sub(r"胡氏春秋传|春秋提要|经部|經部", "", text)
    # Drop obvious cataloguing boilerplate line by line.
    kept: list[str] = []
    for line in text.split("\n"):
        stripped = line.replace("　", "").strip()
        if not stripped:
            kept.append("\n")
            continue
        if any(stripped == noise for noise in _HEADER_NOISE):
            continue
        if stripped.startswith(("钦定四库全书", "欽定四庫全書")):
            continue
        kept.append(stripped)
    text = "\n".join(kept)

    out: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            out.append(ch)
        elif ch in "，。；：？！、":
            out.append(ch)
        elif ch == "\n":
            out.append("\n")
        elif ch.isspace():
            continue
        # Everything else (quotes, brackets, Latin, digits) is dropped.
    text = "".join(out)

    # Normalise runs of punctuation and blank lines.
    text = re.sub(r"[，、]{2,}", "，", text)
    text = re.sub(r"[。；]{2,}", "。", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"([，。；：？！])\n", r"\1", text)
    text = re.sub(r"\n([，。；：？！])", r"\1", text)
    text = text.strip()
    if text and text[-1] not in "。！？":
        text += "。"
    return text


def load_work(path: Path) -> Work:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    dynasty, author = _author_from_header(raw)
    override = AUTHOR_OVERRIDES.get(path.stem)
    if override:
        dynasty, author = override
    if not author:
        author = "佚名"
        dynasty = ""
    return Work(
        name=path.stem,
        path=path,
        author=author,
        dynasty=dynasty,
        text=clean_text(raw),
    )


def load_corpus(corpus_dir: Path | str = CORPUS_DIR) -> Corpus:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"找不到语料目录 {corpus_dir}。请在项目根目录运行，或用 --corpus 指定目录。"
        )
    works = [load_work(p) for p in sorted(corpus_dir.glob("*.txt"))]
    works = [w for w in works if len(w.text) >= 1000]
    if not works:
        raise RuntimeError(f"{corpus_dir} 中没有可用的文本。")

    authors: dict[str, list[Work]] = {}
    for work in works:
        authors.setdefault(work.label, []).append(work)
    return Corpus(works=works, authors=authors)
