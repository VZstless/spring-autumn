from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from torch.utils.data import DataLoader

from .corpus import load_corpus
from .dataset import ChunkDataset, build_dataset, make_sampler
from .generate import Bundle, sample_continuation
from .model import ModelConfig, SpringAutumnGPT
from .retrieval import build_sentence_bank, save_sentence_bank
from .styles import build_styles, load_styles, save_styles, style_stats
from .tokenizer import CharTokenizer, build_tokenizer

console = Console()

DEFAULT_ARTIFACTS = Path("artifacts")


def _assign_styles(corpus, styles) -> None:
    by_name = {name: style.id for style in styles for name in style.works}
    for work in corpus.works:
        work.style_id = by_name.get(work.name, -1)
        if work.style_id >= 0:
            work.sample = styles[work.style_id].name


def _make_config(tokenizer, args) -> ModelConfig:
    return ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embd,
        dropout=args.dropout,
    )


def _lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = 120) -> float:
    model.eval()
    total = 0.0
    count = 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            _, loss = model(x, y)
        total += float(loss)
        count += 1
    model.train()
    return total / max(1, count)


def _sample_preview(
    model,
    tokenizer,
    styles,
    config,
    device,
    step: int,
) -> None:
    bundle = Bundle(
        model=model,
        tokenizer=tokenizer,
        styles=styles,
        config=config,
        device=device,
    )
    model.eval()
    for style in (styles[0], styles[-1]):
        seed = style.frame.format("今日之事")
        text, _ = sample_continuation(
            bundle,
            seed,
            style.id,
            max_new_tokens=120,
            temperature=0.9,
            top_k=50,
            min_new_tokens=35,
            min_sentences=2,
        )
        text = text.replace("\n", "").strip()
        console.print(f"[dim]样本[/dim] [bold]{style.name}[/bold] [dim]{seed}[/dim]")
        console.print(f"  {text[:160]}")
    model.train()


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.device != "cpu":
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(args.seed)
    else:
        device = torch.device("cpu")
    console.print(f"[bold]设备[/bold] {device}")

    artifacts = Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)

    console.print("[bold]读取语料[/bold] static/春秋 ...")
    corpus = load_corpus(args.corpus)
    total_chars = sum(len(w.text) for w in corpus.works)
    console.print(
        f"  {len(corpus.works)} 部书 / {len(corpus.authors)} 位作者 / {total_chars/1e6:.1f}M 字"
    )

    tokenizer_path = artifacts / "tokenizer.json"
    styles_path = artifacts / "styles.json"
    resume = args.resume
    if resume and tokenizer_path.exists() and styles_path.exists():
        console.print("[bold]续训[/bold] 读取已有分词器与风格")
        tokenizer = CharTokenizer.load(tokenizer_path)
        styles = load_styles(styles_path)
        _assign_styles(corpus, styles)
    else:
        console.print(f"[bold]风格聚类[/bold] 按作者辞藻分成 {args.styles} 体 ...")
        styles = build_styles(corpus, n_styles=args.styles, seed=args.seed)
        stats = style_stats(corpus, styles)
        for style in styles:
            n = sum(stats.get(style.id, {}).values())
            console.print(
                f"  [bold]{style.id}[/bold] {style.name} "
                f"[dim]{n/1e4:.1f}万字 · {'、'.join(style.works[:3])}[/dim]"
            )
        tokenizer = build_tokenizer(
            [w.text for w in corpus.works],
            n_styles=len(styles),
            min_freq=args.min_freq,
            max_chars=args.max_chars,
        )
        save_styles(styles, styles_path)
        tokenizer.save(tokenizer_path)

    console.print("[bold]句子库[/bold] 为检索式开头准备语料句 ...")
    bank = build_sentence_bank(corpus, len(styles), seed=args.seed)
    save_sentence_bank(bank, artifacts / "sentences.json")
    console.print(f"  {len(bank)} 句")

    config = _make_config(tokenizer, args)
    (artifacts / "config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(
        f"[bold]模型[/bold] {config.n_layer} 层 / d={config.n_embd} / "
        f"ctx={config.block_size} / 词表={config.vocab_size}"
    )

    train_data, val_data, train_works, val_works = build_dataset(
        corpus,
        tokenizer,
        config.block_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    console.print(
        f"[bold]训练块[/bold] {len(train_data.seqs)} / 验证块 {len(val_data.seqs)} "
        f"[dim]({len(val_works)} 部书留出)[/dim]"
    )

    train_loader = DataLoader(
        ChunkDataset(train_data),
        batch_size=args.batch_size,
        sampler=make_sampler(train_data),
        pin_memory=device.type == "cuda",
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ChunkDataset(val_data),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    model = SpringAutumnGPT(config).to(device)
    console.print(f"[bold]参数量[/bold] {model.num_parameters()/1e6:.1f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    latest_path = artifacts / "latest.pt"
    if resume and latest_path.exists():
        state = torch.load(latest_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))
        global_step = int(state.get("step", 0))
        best_val = float(state.get("best_val", float("inf")))
        console.print(f"[bold]从第 {start_epoch + 1} 轮继续[/bold]")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(args.warmup, max(1, total_steps // 10))
    use_amp = device.type == "cuda"
    deadline = time.time() + args.minutes * 60 if args.minutes > 0 else None
    console.print(
        f"[bold]开始训练[/bold] {args.epochs} 轮 × {steps_per_epoch} 步，"
        f"batch={args.batch_size}，lr={args.lr}"
    )

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TextColumn("loss={task.fields[loss]}"),
        TextColumn("val={task.fields[val]}"),
        TextColumn("lr={task.fields[lr]}"),
        TextColumn("{task.fields[tokps]} tok/s"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task = progress.add_task(
        "训练", total=total_steps, loss="-", val="-", lr="-", tokps="-"
    )
    model.train()
    stop = False
    with progress:
        for epoch in range(start_epoch, args.epochs):
            epoch_loss = 0.0
            epoch_batches = 0
            for x, y in train_loader:
                if deadline and time.time() > deadline:
                    stop = True
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                lr = _lr_at(global_step, total_steps, args.lr, warmup)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                started = time.time()
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    _, loss = model(x, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                global_step += 1
                epoch_loss += float(loss.detach())
                epoch_batches += 1
                elapsed = max(1e-6, time.time() - started)
                tokps = int(x.numel() / elapsed)
                progress.update(
                    task,
                    advance=1,
                    loss=f"{epoch_loss/epoch_batches:.3f}",
                    lr=f"{lr:.1e}",
                    tokps=f"{tokps/1000:.1f}k",
                )
            if stop:
                console.print("[yellow]达到时间上限，提前结束。[/yellow]")
                break

            val_loss = evaluate(model, val_loader, device)
            progress.update(task, val=f"{val_loss:.3f}")
            console.print(
                f"[bold]第 {epoch+1} 轮[/bold] train={epoch_loss/max(1,epoch_batches):.4f} "
                f"val={val_loss:.4f}"
            )
            _sample_preview(model, tokenizer, styles, config, device, global_step)

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "step": global_step,
                    "best_val": min(best_val, val_loss),
                    "config": config.to_dict(),
                },
                latest_path,
            )
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), artifacts / "model.pt")
                console.print(f"  [green]保存最佳模型 val={val_loss:.4f}[/green]")
            (artifacts / "train_meta.json").write_text(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "train_loss": epoch_loss / max(1, epoch_batches),
                        "val_loss": val_loss,
                        "best_val": best_val,
                        "styles": [s.to_dict() for s in styles],
                        "train_works": [w.name for w in train_works],
                        "val_works": [w.name for w in val_works],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            if stop:
                break

    if not (artifacts / "model.pt").exists():
        torch.save(model.state_dict(), artifacts / "model.pt")
    console.print(f"[bold green]完成[/bold green] 模型已写入 {artifacts}")
    return artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练春秋胡言乱语小模型")
    parser.add_argument("--corpus", default="static/春秋", help="语料目录")
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS), help="输出目录")
    parser.add_argument("--styles", type=int, default=8, help="风格聚类数量")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--val-ratio", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", action="store_true", help="从 latest.pt 继续")
    parser.add_argument("--minutes", type=float, default=0, help="时间上限（分钟，0 为不限）")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(args)
