"""
scripts/interactive_chat.py — Terminal chat interface for your model.

Lets you have a real conversation with your model in the terminal.
Supports multi-turn context, adjustable parameters, and slash commands.

Usage:
    python scripts/interactive_chat.py \
        --ckpt ./checkpoints/rlhf/best.pt \
        --tokenizer ./tokenizer/tokenizer.json
"""

from __future__ import annotations
import argparse
import sys
import torch
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

sys.path.insert(0, ".")
from model.gpt import LanguageModel
from tokenizer.tokenizer import MyTokenizer

console = Console()

HELP_TEXT = """
[bold]Commands:[/bold]
  /reset          — Clear conversation history
  /system <msg>   — Set system prompt
  /temp <float>   — Set temperature (default 0.7)
  /tokens <int>   — Set max new tokens (default 512)
  /quit           — Exit
  /help           — Show this help
"""


def chat_loop(model: LanguageModel, tokenizer: MyTokenizer, device: torch.device):
    console.print(Panel.fit(
        "[bold blue]myLLM Interactive Chat[/bold blue]\n"
        "Type your message and press Enter. Type [bold]/help[/bold] for commands.",
        border_style="blue"
    ))

    history:       list[dict] = []
    system_prompt: str        = "You are a helpful, harmless, and honest AI assistant."
    temperature:   float      = 0.7
    max_new_tokens:int        = 512

    while True:
        # ── Get user input ────────────────────────────────────────────────────
        try:
            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        # ── Handle commands ───────────────────────────────────────────────────
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd   = parts[0].lower()
            arg   = parts[1] if len(parts) > 1 else ""

            if cmd == "/quit":
                console.print("[dim]Goodbye![/dim]")
                break
            elif cmd == "/reset":
                history = []
                console.print("[yellow]Conversation reset.[/yellow]")
            elif cmd == "/system":
                system_prompt = arg
                console.print(f"[yellow]System prompt set:[/yellow] {arg}")
            elif cmd == "/temp":
                try:
                    temperature = float(arg)
                    console.print(f"[yellow]Temperature:[/yellow] {temperature}")
                except ValueError:
                    console.print("[red]Invalid temperature.[/red]")
            elif cmd == "/tokens":
                try:
                    max_new_tokens = int(arg)
                    console.print(f"[yellow]Max tokens:[/yellow] {max_new_tokens}")
                except ValueError:
                    console.print("[red]Invalid token count.[/red]")
            elif cmd == "/help":
                console.print(HELP_TEXT)
            else:
                console.print(f"[red]Unknown command: {cmd}[/red]")
            continue

        # ── Build messages ────────────────────────────────────────────────────
        history.append({"role": "user", "content": user_input})
        messages = [{"role": "system", "content": system_prompt}] + history

        # ── Encode ────────────────────────────────────────────────────────────
        ids = tokenizer.encode_chat(
            messages,
            add_generation_prompt=True,
            max_length=model.config.max_seq_len - max_new_tokens,
        )
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)

        # ── Generate ──────────────────────────────────────────────────────────
        console.print("[bold blue]Assistant:[/bold blue] ", end="")

        with torch.no_grad():
            out_ids = model.generate(
                ids_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                top_k=50,
                eos_token_id=tokenizer.eos_id,
            )

        new_ids  = out_ids[0, len(ids):].tolist()
        response = tokenizer.decode(new_ids).strip()

        # Render markdown for better readability
        try:
            console.print(Markdown(response))
        except Exception:
            console.print(response)

        history.append({"role": "assistant", "content": response})


def main():
    parser = argparse.ArgumentParser(description="Interactive chat with your LLM")
    parser.add_argument("--ckpt",       required=True)
    parser.add_argument("--tokenizer",  default="./tokenizer/tokenizer.json")
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    console.print(f"Loading model from [cyan]{args.ckpt}[/cyan] on [cyan]{device}[/cyan]...")
    tokenizer = MyTokenizer(args.tokenizer)
    model     = LanguageModel.load(args.ckpt, device=str(device))
    model.eval()
    console.print(f"Model loaded: [green]{model}[/green]")

    chat_loop(model, tokenizer, device)


if __name__ == "__main__":
    main()
