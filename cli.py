"""Command line interface.

  python cli.py ingest
  python cli.py ask "Is CHF supported for P-102?" [--dos 2026-03-14] [--prompt v1|v2] [--json]
  python cli.py eval [--prompt v2] [--model <id>] [--no-judge]
  python cli.py serve [--port 8000]
"""
import json
from datetime import date
from typing import Optional

import typer
from rich.console import Console

from app.config import get_settings
from app.factory import build_pipeline, run_ingest
from app.render import print_response
from app.schemas import QueryRequest

cli = typer.Typer(add_completion=False, help="MEAT Evidence Assistant (synthetic data only)")
console = Console()


@cli.command()
def ingest():
    """Load corpus, scrub PHI, chunk, embed and build the FAISS + BM25 index."""
    summary = run_ingest(get_settings())
    console.print_json(json.dumps(summary))


@cli.command()
def ask(query: str, patient: Optional[str] = typer.Option(None, "--patient"),
        dos: Optional[str] = typer.Option(None, "--dos", help="YYYY-MM-DD"),
        prompt: str = typer.Option("v2", "--prompt"),
        as_json: bool = typer.Option(False, "--json", help="print raw JSON"),
        fault_tool_timeout: bool = typer.Option(False, "--fault-tool-timeout", help="demo: make the ICD tool hang"),
        fault_malformed: bool = typer.Option(False, "--fault-malformed", help="demo: truncate the model reply")):
    """Ask one question."""
    s = get_settings().model_copy(update={"fault_tool_timeout": fault_tool_timeout, "fault_malformed_json": fault_malformed})
    try:
        pipe = build_pipeline(s)
    except FileNotFoundError:
        console.print("[red]No index found. Run `python cli.py ingest` first.[/red]")
        raise typer.Exit(1)
    req = QueryRequest(query=query, patient_id=patient, dos=date.fromisoformat(dos) if dos else None, prompt_version=prompt)
    resp = pipe.query(req)
    if as_json:
        print(resp.model_dump_json(indent=2))
    else:
        print_response(resp, console)


@cli.command(name="eval")
def eval_cmd(prompt: str = typer.Option("v2", "--prompt"), model: Optional[str] = typer.Option(None, "--model"),
             judge: bool = typer.Option(True, "--judge/--no-judge"),
             reasoning: bool = typer.Option(True, "--reasoning/--no-reasoning", help="model thinking on/off")):
    """Run the evaluation set and write eval/results_*.md/.json."""
    from eval.run_eval import run_eval

    run_eval(prompt, model_override=model, judge=judge, console=console, reasoning=reasoning)


@cli.command()
def serve(port: int = 8000):
    """Start the FastAPI service."""
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    cli()
