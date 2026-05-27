"""
Standalone test-scenario runner (can be invoked with `python -m tests.test_scenarios`).
Runs the 10 built-in scenarios and prints a rich summary table.
"""

import asyncio
import json
import sys
import os

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from evaluators.evaluator import Evaluator, SCENARIOS


async def main() -> None:
    console = Console()
    console.print(Panel("[bold cyan]Customer Support Squad – Evaluation Runner[/]", expand=False))

    evaluator = Evaluator(SCENARIOS)
    console.print(f"\nRunning [bold]{len(SCENARIOS)}[/] test scenarios …\n")

    report = await evaluator.run_all()

    # ---- Scenario table ----
    table = Table(title="Scenario Results", show_lines=True)
    table.add_column("ID", style="dim")
    table.add_column("Name")
    table.add_column("Pass", justify="center")
    table.add_column("Time (s)", justify="right")
    table.add_column("Confidence", justify="right")
    table.add_column("Intents")
    table.add_column("Agents")
    table.add_column("Escalated", justify="center")

    for sr in report.scenario_results:
        status_icon = "[green]✓[/]" if sr.passed else "[red]✗[/]"
        table.add_row(
            sr.scenario_id,
            next((s.name for s in SCENARIOS if s.scenario_id == sr.scenario_id), ""),
            status_icon,
            f"{sr.execution_time:.2f}",
            f"{sr.confidence_score:.2f}",
            ", ".join(sr.detected_intents) or "–",
            ", ".join(sr.selected_agents) or "–",
            "Yes" if sr.escalated else "No",
        )

    console.print(table)

    # ---- Summary panel ----
    console.print(Panel(report.summary_report, title="Summary", border_style="green"))

    # ---- Save JSON report ----
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "evaluation_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report.dict(), f, indent=2, default=str)
    console.print(f"\nFull report saved to [bold]{report_path}[/]")


if __name__ == "__main__":
    asyncio.run(main())
