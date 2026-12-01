"""Printing results to the terminal."""

from rich.console import Console
from rich.table import Table

from layerbisect.compare import THRESHOLD, Result


def print_result(result: Result, title: str) -> None:
    """Print a per-layer table with the first broken layer marked."""
    table = Table(title=title)
    for col in ["layer", "suspect error", "noise floor", "ratio", ""]:
        table.add_column(col, justify="right")

    rows = zip(result.errors, result.floors, result.ratios)
    for i, (err, floor, ratio) in enumerate(rows):
        flag = "[bold red]<- first divergence[/]" if i == result.culprit else ""
        style = "red" if ratio > THRESHOLD else None
        table.add_row(str(i), f"{err:.2e}", f"{floor:.2e}", f"{ratio:.1f}", flag, style=style)

    console = Console()
    console.print(table)
    if result.culprit is None:
        console.print("[green]No divergence beyond normal rounding.[/]")
    else:
        console.print(f"[red]First real divergence at layer {result.culprit}.[/]")
