#!/usr/bin/env python3
"""Interactive CLI chat with a local GGUF model."""

import sys
import argparse
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from config import MODELS_DIR, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from engine import InferenceEngine

console = Console()


def pick_model() -> Path:
    """Let user pick from downloaded models."""
    gguf_files = sorted(MODELS_DIR.glob("*.gguf"))
    if not gguf_files:
        console.print("[red]No models found.[/red] Download one first:")
        console.print("  [cyan]python downloader.py list[/cyan]")
        console.print("  [cyan]python downloader.py get <model-name>[/cyan]")
        sys.exit(1)

    if len(gguf_files) == 1:
        console.print(f"[dim]Using: {gguf_files[0].name}[/dim]")
        return gguf_files[0]

    console.print("[bold]Available models:[/bold]")
    for i, f in enumerate(gguf_files, 1):
        size_gb = f.stat().st_size / (1024**3)
        console.print(f"  [cyan]{i}[/cyan]) {f.name} ({size_gb:.1f} GB)")

    while True:
        choice = input("\nPick a model (number): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(gguf_files):
            return gguf_files[int(choice) - 1]
        console.print("[red]Invalid choice, try again.[/red]")


def main():
    parser = argparse.ArgumentParser(description="Chat with a local AI model")
    parser.add_argument("--model", "-m", help="Path to GGUF file or filename in models/")
    parser.add_argument("--context", "-c", type=int, default=4096, help="Context length")
    parser.add_argument("--max-tokens", "-t", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--system", "-s", default="You are a helpful assistant.", help="System prompt")
    args = parser.parse_args()

    # Resolve model path
    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            model_path = MODELS_DIR / args.model
    else:
        model_path = pick_model()

    console.print(f"\n[bold green]Loading model...[/bold green] [dim]{model_path.name}[/dim]")
    engine = InferenceEngine(model_path, n_ctx=args.context)
    meta = engine.metadata
    console.print(f"[green]Ready![/green] ({meta['size_gb']} GB)")
    console.print("[dim]Type your message. Commands: /clear, /system <prompt>, /quit[/dim]\n")

    messages = [{"role": "system", "content": args.system}]

    while True:
        try:
            user_input = input("[bold cyan]You:[/bold cyan] " if not console.is_terminal else "You: ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye![/dim]")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            console.print("[dim]Bye![/dim]")
            break
        elif user_input == "/clear":
            messages = [{"role": "system", "content": args.system}]
            console.print("[dim]Conversation cleared.[/dim]")
            continue
        elif user_input.startswith("/system "):
            new_system = user_input[8:].strip()
            messages = [{"role": "system", "content": new_system}]
            console.print(f"[dim]System prompt updated.[/dim]")
            continue

        messages.append({"role": "user", "content": user_input})

        # Stream the response
        console.print("[bold green]AI:[/bold green] ", end="")
        full_response = []
        try:
            for chunk in engine.chat_stream(
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            ):
                print(chunk, end="", flush=True)
                full_response.append(chunk)
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]")
            messages.pop()  # Remove failed user message
            continue

        print()  # newline after streamed response
        messages.append({"role": "assistant", "content": "".join(full_response)})
        print()


if __name__ == "__main__":
    main()
