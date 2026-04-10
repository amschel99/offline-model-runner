"""Download GGUF models from HuggingFace Hub."""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, scan_cache_dir
from rich.console import Console
from rich.table import Table
from rich.progress import Progress

from config import MODELS_DIR, MODEL_REGISTRY

console = Console()


def list_registry():
    """Show all models available for quick download."""
    table = Table(title="Model Registry (quick download)")
    table.add_column("Name", style="cyan")
    table.add_column("HuggingFace Repo", style="green")
    table.add_column("File", style="yellow")
    table.add_column("Downloaded", style="bold")

    for name, entry in MODEL_REGISTRY.items():
        repo, filename = entry[0], entry[1]
        downloaded = "yes" if (MODELS_DIR / filename).exists() else ""
        table.add_row(name, repo, filename, downloaded)

    console.print(table)


def list_downloaded():
    """Show all downloaded models in the models directory."""
    gguf_files = sorted(MODELS_DIR.glob("*.gguf"))
    if not gguf_files:
        console.print("[yellow]No models downloaded yet.[/yellow]")
        console.print("Run: [cyan]python downloader.py get <model-name>[/cyan]")
        return

    table = Table(title="Downloaded Models")
    table.add_column("Filename", style="cyan")
    table.add_column("Size", style="green", justify="right")

    for f in gguf_files:
        size_gb = f.stat().st_size / (1024 ** 3)
        table.add_row(f.name, f"{size_gb:.2f} GB")

    console.print(table)


def download_model(name_or_repo: str, filename: str | None = None):
    """Download a model by registry name or HuggingFace repo/filename."""

    # Check if it's a registry shortcut
    if name_or_repo in MODEL_REGISTRY:
        entry = MODEL_REGISTRY[name_or_repo]
        repo, fname = entry[0], entry[1]
        console.print(f"[cyan]Downloading {name_or_repo}...[/cyan]")
        console.print(f"  Repo: {repo}")
        console.print(f"  File: {fname}")
    elif filename:
        repo = name_or_repo
        fname = filename
        console.print(f"[cyan]Downloading custom model...[/cyan]")
        console.print(f"  Repo: {repo}")
        console.print(f"  File: {fname}")
    else:
        console.print(
            "[red]For custom repos, provide both repo and filename:[/red]\n"
            "  python downloader.py get <repo> <filename.gguf>"
        )
        return None

    dest = MODELS_DIR / fname
    if dest.exists():
        console.print(f"[green]Already downloaded:[/green] {dest}")
        return dest

    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=fname,
            local_dir=MODELS_DIR,
            local_dir_use_symlinks=False,
        )
        console.print(f"[green]Downloaded to:[/green] {path}")
        return Path(path)
    except Exception as e:
        console.print(f"[red]Download failed:[/red] {e}")
        return None


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download GGUF models")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("list", help="Show available models in registry")
    sub.add_parser("downloaded", help="Show downloaded models")

    get_p = sub.add_parser("get", help="Download a model")
    get_p.add_argument("name", help="Registry name or HuggingFace repo")
    get_p.add_argument("filename", nargs="?", help="GGUF filename (for custom repos)")

    args = parser.parse_args()

    if args.cmd == "list":
        list_registry()
    elif args.cmd == "downloaded":
        list_downloaded()
    elif args.cmd == "get":
        download_model(args.name, args.filename)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
