"""Rich terminal rendering of a QueryResponse (for the CLI and the demo video)."""
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from app.schemas import QueryResponse

STATUS_STYLE = {"supported": "bold green", "guideline_answer": "bold cyan", "insufficient_evidence": "bold yellow",
                "not_codeable_uncertain": "bold yellow", "refused": "bold red", "error_fallback": "bold red"}
CONF_STYLE = {"high": "green", "medium": "yellow", "low": "red"}


def print_response(resp: QueryResponse, console: Console | None = None) -> None:
    console = console or Console()
    st = resp.status.value
    head = Text.assemble((f" {st.upper()} ", f"reverse {STATUS_STYLE.get(st, 'bold')}"), "  confidence: ",
                         (f"{resp.confidence.level} ({resp.confidence.score:.2f})", CONF_STYLE[resp.confidence.level]))
    parts: list = [head, Text(""), Text(resp.answer)]

    if resp.conditions:
        t = Table(title="Conditions", expand=True, show_lines=False)
        for col in ("condition", "status", "ICD-10", "HCC", "M", "E", "A", "T"):
            t.add_column(col)
        for c in resp.conditions:
            m = c.meat
            t.add_row(c.condition, c.status.value, c.icd10_code or "-", c.hcc_v28 or "-",
                      ",".join(m.monitor) or "-", ",".join(m.evaluate) or "-", ",".join(m.assess) or "-",
                      ",".join(m.treat) or "-")
        parts.append(t)

    if resp.citations:
        ct = Table(title="Citations", expand=True)
        ct.add_column("id")
        ct.add_column("chunk")
        ct.add_column("quote")
        for c in resp.citations:
            ct.add_row(c.id, c.chunk_id, c.quote[:110])
        parts.append(ct)

    if resp.tool_calls:
        parts.append(Text("Tools: " + "; ".join(f"{t.name}({', '.join(f'{k}={v}' for k, v in t.args.items())}) "
                                                f"-> {t.status} [{t.invoked_by}, {t.latency_ms} ms]"
                                                for t in resp.tool_calls), style="dim"))
    if resp.risk_flags:
        parts.append(Text("Risk flags: " + ", ".join(resp.risk_flags), style="bold magenta"))
    v = resp.verifier
    parts.append(Text(f"Verifier: {'passed' if v.passed else 'corrected ' + ', '.join(v.violations)}",
                      style="green" if v.passed else "yellow"))
    if resp.missing_information:
        parts.append(Text("Missing info: " + "; ".join(resp.missing_information), style="yellow"))
    parts.append(Text("Confidence reasons: " + "; ".join(resp.confidence.reasons), style="dim"))
    hr = resp.human_review
    parts.append(Text(f"Human review: {'REQUIRED - ' + '; '.join(hr.reasons) if hr.required else 'not required'}",
                      style="bold" if hr.required else "dim"))
    m = resp.meta
    parts.append(Text(f"trace {m.trace_id} | prompt {m.prompt_version} | model {m.model or '-'}"
                      f"{' (FALLBACK)' if m.fallback_used else ''} | tokens in/out/reasoning {m.tokens_in}/{m.tokens_out}/"
                      f"{m.reasoning_tokens} | repairs {m.repair_attempts} | est ${m.est_cost_usd:.5f} | "
                      f"latency {m.latency_ms}", style="dim"))
    console.print(Panel(Group(*parts), title="MEAT Evidence Assistant", border_style=STATUS_STYLE.get(st, "white")))
