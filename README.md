# 春秋胡言乱语生成器

> “春秋胡言乱语！”——曹操（新三国）

输入一句现代汉语，本机训练的小模型会用某一种《春秋》的语言风格回答你。
每次回答随机从八种风格里抽一种——有时是公羊高的连环追问，有时是左丘明的叙事，
有时是胡安国的义理，有时是清代学者的考据。它并不真的理解你，所以经常一本正经地
胡说八道；这大概正是“春秋胡言乱语”的本意。

## 它是怎么做的

1. **先把不同人写就的《春秋》分开。**
   - 三传本文、胡传、春秋繁露风格极强，单独成体：
     `公羊问答`、`谷梁义例`、`左氏叙事`、`胡氏义理`、`董子天人`。
   - 其余 117 部注疏、义解、考据之书，按**作者**归并，再用字符 1–3 gram 的
     TF-IDF + k-means 按辞藻和句式聚成三类。本机训练得到的三个类是
     `旧注考据`、`义理集说`、`汉唐注疏`；具体名称会随语料和随机种子略有变化。
   - 注疏不并入三传本文，否则何休、杜预、孔颖达的文风会把公羊高、左丘明淹没。
2. **分别训练。** 每个训练块都以一个风格控制符 `<style:k>` 开头，模型因此学会
   在不同风格下续写。采样时给样本加权，让小体量但风格鲜明的经传不被大部头注疏淹没。
3. **回答你。** 你输入的话先经过一个小型“现代词 → 春秋词”词典，**整句**转成古语
   （不只截取一两个字）。如果能在语料里检索到共享同一短语的句子，就用它作开头；否则
   用全句话题句或句末按语点题。模型接着写 2–4 句，最后从 4 个候选里按文风、切题度、
   句读节奏和语言模型概率重排。句式入口有十几种，不会每次都长成同一个问句。

模型是**从零训练**的字符级小 GPT，不调用任何外部 API，也不下载别人的预训练权重。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/)；有 NVIDIA GPU 会快很多，没有也能在 CPU 上跑
（训练会慢，生成尚可）。

```bash
uv sync

# 训练。RTX 4060 Laptop 上 10 轮约 40–60 分钟；CPU 请减小 --epochs
uv run spring-autumn train

# 交互式聊天，每次随机换风格
uv run spring-autumn chat

# 单句生成
uv run spring-autumn say "今天上班好累"
uv run spring-autumn say "我喜欢的游戏更新了" --style 2 --debug

# 看看八种风格各是什么
uv run spring-autumn styles
```

`chat` 里可以用这些命令：

```
/styles          列出风格
/style 3         固定第 3 种风格
/style random    恢复随机
/temp 1.05       调高温度，更胡言乱语
/debug           显示关键词和种子
/quit
```

## 训练参数

```bash
uv run spring-autumn train \
  --epochs 10 \
  --batch-size 64 \
  --styles 8 \
  --block-size 256 \
  --layers 8 --heads 6 --embd 384 \
  --lr 4e-4 \
  --minutes 90          # 时间上限，0 为不限
```

默认模型约 17M 参数，字符表约 6.7k。`--styles` 是总风格数（5 个固定经传风格 +
其余聚类数）。`--resume` 从 `artifacts/latest.pt` 继续。

生成侧默认 `--temperature 0.8 --top-k 40 --candidates 4`；调高温度会更胡言乱语，
调低会更守文法。`say` 和 `chat` 都支持这些参数。若只想听经传本文的风格，用
`--style 0` 到 `--style 4`；`5`–`7` 是后世注疏、义理、考据的风格。

## 目录

```
static/春秋/          原始语料（四库全书本）
src/spring_autumn/
  corpus.py           读取、清洗、作者/朝代识别
  styles.py           风格锚点 + 辞藻聚类
  tokenizer.py        字符级分词器与 <style:k> 控制符
  dataset.py          训练块、按风格加权的采样器
  model.py            小型 GPT（学习式位置编码）
  train.py            训练循环、验证、采样预览
  generate.py         整句古语化、采样、候选重排
  retrieval.py        同风格句子检索（避免只抓一两个字）
  lexicon.py          现代词 → 春秋词小词典
  cli.py              命令行
artifacts/            训练产物（已在 .gitignore 中忽略，不会进 git）
  config.json         模型结构
  tokenizer.json      字符表
  styles.json         八种风格及其代表书目
  sentences.json      检索用句子库（训练时生成）
  model.pt            最佳权重
  latest.pt           续训检查点
```

`artifacts/`、`*.pt`、`*.log` 都写在 `.gitignore` 里；训练产生的权重和日志不会被
`git add` 进去。仓库里只保留代码、配置和 `uv.lock`。

## 局限

- 这是一个 17M 参数的字符级模型，不是大语言模型。它能学到的主要是**字面风格**，
  不保证语义连贯、不保证回答切题——请把它当成一个会背《春秋》腔调的鹦鹉。
- 关键词映射词典很小，遇到它不认识的现代词，往往会略过或用一个近义古词糊弄过去。
- 语料里的四库提要、OCR 残字和异体字没有完全剔除，偶尔会冒出怪字。
- 生成内容纯属胡言乱语，不代表任何历史观点。

## 语料

`static/春秋/` 中的文本来自[daizhige](https://github.com/garychowcmu/daizhigev20)，共 122 部、约 2065 万字。
