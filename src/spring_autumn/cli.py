from __future__ import annotations

import argparse
import random
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from .generate import ARTIFACTS_DIR, Bundle, generate
from .styles import load_styles
from .train import main as train_main

console = Console()


def _load(args) -> Bundle:
    try:
        return Bundle.load(args.artifacts, device=args.device)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1) from exc


def _render(result, *, debug: bool = False) -> None:
    if debug:
        console.print(
            f"[dim]风格={result.style.name} 关键词={'、'.join(result.keywords)} "
            f"种子={result.seed}"
            + (f" 引={result.retrieved}" if result.retrieved else "")
            + "[/dim]"
        )
    console.print(f"[bold cyan]问[/bold cyan]：{result.query}")
    console.print(f"[dim]题[/dim]：{result.gloss}")
    console.print(
        Panel(
            result.text,
            title=f"[bold]{result.style.name}[/bold]",
            subtitle="[dim]对曰[/dim]",
            border_style="yellow",
        )
    )


def cmd_say(args) -> None:
    bundle = _load(args)
    result = generate(
        bundle,
        args.text,
        style_id=args.style,
        candidates=args.candidates,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    if args.plain:
        print(result.text)
    else:
        _render(result, debug=args.debug)


def cmd_styles(args) -> None:
    path = Path(args.artifacts) / "styles.json"
    if not path.exists():
        console.print(f"[red]未找到 {path}，请先运行 `uv run spring-autumn train`。[/red]")
        raise SystemExit(1)
    styles = load_styles(path)
    console.print(f"[bold]共 {len(styles)} 种风格[/bold]")
    for style in styles:
        console.print(
            f"[bold cyan]{style.id}[/bold cyan] {style.name}\n"
            f"  [dim]作者：{'、'.join(style.authors[:4])}[/dim]\n"
            f"  [dim]书：{'、'.join(style.works[:4])}[/dim]\n"
            f"  [dim]辞藻：{' '.join(style.markers[:16])} · 句式：{style.frame}[/dim]"
        )


HELP = """\
直接输入一句话，模型会随机选一种春秋风格作答。
/quit 或 /q        退出
/styles            列出风格
/style N           固定使用第 N 种风格
/style random      恢复随机
/temp 0.9          调整温度（越高越胡言乱语）
/debug             开关调试信息
/help              显示帮助
"""


def cmd_chat(args) -> None:
    bundle = _load(args)
    console.print(
        Panel(
            "春秋胡言乱语生成器\n输入一句话，回车。输入 /help 查看命令。",
            border_style="yellow",
        )
    )
    fixed_style: int | None = args.style
    temperature = args.temperature
    debug = args.debug
    while True:
        try:
            line = console.input("[bold green]你[/bold green] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line in ("/quit", "/q", "/exit"):
            break
        if line == "/help":
            console.print(HELP)
            continue
        if line == "/styles":
            for style in bundle.styles:
                console.print(f"  [cyan]{style.id}[/cyan] {style.name} — {'、'.join(style.works[:3])}")
            continue
        if line.startswith("/style"):
            parts = line.split()
            if len(parts) == 2 and parts[1] == "random":
                fixed_style = None
                console.print("[dim]风格：随机[/dim]")
            elif len(parts) == 2 and parts[1].isdigit() and int(parts[1]) < len(bundle.styles):
                fixed_style = int(parts[1])
                console.print(f"[dim]风格：{bundle.styles[fixed_style].name}[/dim]")
            else:
                console.print("[red]用法：/style N 或 /style random[/red]")
            continue
        if line.startswith("/temp"):
            parts = line.split()
            if len(parts) == 2:
                try:
                    temperature = max(0.1, min(2.0, float(parts[1])))
                    console.print(f"[dim]温度：{temperature}[/dim]")
                except ValueError:
                    console.print("[red]用法：/temp 0.9[/red]")
            continue
        if line == "/debug":
            debug = not debug
            console.print(f"[dim]debug={debug}[/dim]")
            continue
        if line.startswith("/"):
            console.print("[red]未知命令，输入 /help[/red]")
            continue

        style_id = fixed_style
        if style_id is None:
            style_id = random.randrange(len(bundle.styles))
        result = generate(
            bundle,
            line,
            style_id=style_id,
            candidates=args.candidates,
            temperature=temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )
        _render(result, debug=debug)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spring-autumn",
        description="春秋胡言乱语生成器 —— 在本机训练的小模型",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--artifacts", default=str(ARTIFACTS_DIR))
        p.add_argument("--device", default=None, help="cuda / cpu（默认自动）")

    say = sub.add_parser("say", help="生成一句")
    say.add_argument("text", help="你想说的话")
    say.add_argument("--style", type=int, default=None, help="固定风格编号")
    say.add_argument("--temperature", type=float, default=0.8)
    say.add_argument("--top-k", type=int, default=40)
    say.add_argument("--repetition-penalty", type=float, default=1.1)
    say.add_argument("--candidates", type=int, default=4)
    say.add_argument("--seed", type=int, default=None)
    say.add_argument("--plain", action="store_true", help="只输出正文")
    say.add_argument("--debug", action="store_true")
    common(say)
    say.set_defaults(func=cmd_say)

    chat = sub.add_parser("chat", help="交互式对话")
    chat.add_argument("--style", type=int, default=None)
    chat.add_argument("--temperature", type=float, default=0.8)
    chat.add_argument("--top-k", type=int, default=40)
    chat.add_argument("--repetition-penalty", type=float, default=1.1)
    chat.add_argument("--candidates", type=int, default=4)
    chat.add_argument("--debug", action="store_true")
    common(chat)
    chat.set_defaults(func=cmd_chat)

    styles = sub.add_parser("styles", help="列出风格")
    common(styles)
    styles.set_defaults(func=cmd_styles)

    train = sub.add_parser("train", help="训练模型")
    # Delegate to train.py's own parser.
    train.set_defaults(func=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = list(argv) if argv is not None else None
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "train":
        train_main(argv[1:])
        return
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
