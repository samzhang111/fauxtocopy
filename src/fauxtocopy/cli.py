"""fauxtocopy command line."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table as RichTable

from . import __version__
from .annotate import build_plan
from .audit import audit as run_audit
from .audit import to_markdown as audit_markdown
from .audit import worst
from .disclose import build_schema
from .ingest import load_dataset, write_tables
from .interview import resolve_unattended, run_interview, show_plan
from .llm import DEFAULT_BASE_URL, DEFAULT_MODEL, LLMUnavailable, LocalLLM, RemoteEndpointError
from .profile import profile_table
from .render import to_markdown
from .spec import Policy, dump_yaml, load_plan, load_schema
from .synth import synthesize

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Privacy-preserving schemas and synthetic stand-ins for private datasets.")
console = Console()

PLAN_HEADER = ("# fauxtocopy PLAN - private working file. It records how each column is treated.\n"
               "# Edit `sensitivity` freely (direct_identifier | quasi_identifier | sensitive | "
               "benign | drop),\n# then run `fauxtocopy schema` on this file. Do not share this "
               "file; share the schema.\n")
SCHEMA_HEADER = ("# fauxtocopy SCHEMA - built to be shared. Synthetic data is generated from this "
                 "file alone.\n# Read it before you share it: you are the final check.\n")

ModelOpt = Annotated[Optional[str], typer.Option(help=f"Local model name [default: {DEFAULT_MODEL}, or $FAUXTOCOPY_MODEL]")]
UrlOpt = Annotated[Optional[str], typer.Option(help=f"OpenAI-compatible endpoint [default: {DEFAULT_BASE_URL}, or $FAUXTOCOPY_BASE_URL]")]
ThinkOpt = Annotated[bool, typer.Option("--think", help="Let the model reason before answering: slower, sometimes more careful")]
RemoteOpt = Annotated[bool, typer.Option("--allow-remote", help="Permit a non-loopback LLM endpoint. Raw sample values will leave this machine.")]


def _fail(message: str) -> None:
    console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(1)


def _connect(model: str | None, base_url: str | None, allow_remote: bool, no_llm: bool,
             workdir: Path, think: bool = False) -> LocalLLM | None:
    if no_llm:
        return None
    try:
        llm = LocalLLM(base_url, model, allow_remote, log_path=workdir / ".fauxtocopy" / "llm_log.jsonl",
                       think=think)
        llm.check()
    except RemoteEndpointError as exc:
        _fail(str(exc))
    except LLMUnavailable as exc:
        _fail(f"{exc}\nStart one with `scripts/local-llm.sh start`, or pass --no-llm to use "
              "name and pattern heuristics only.")
    console.print(f"[dim]local model: {llm.model} at {llm.base_url}[/]")
    return llm


def _do_init(data: Path, plan_path: Path, llm: LocalLLM | None, yes: bool, policy: Policy):
    tables = load_dataset(data)
    console.print(f"loaded {len(tables)} table(s): " +
                  ", ".join(f"{t.name} ({len(t.df):,} rows x {len(t.df.columns)})" for t in tables))
    with console.status("first pass over the columns...") as status:
        plan = build_plan(tables, str(data.resolve()), llm, policy, progress=status.update)
    profiles = {t.name: profile_table(t) for t in tables}
    if yes or not sys.stdin.isatty():
        show_plan(plan, console)
        bumped = resolve_unattended(plan)
        open_items = sum(c.needs_review for t in plan.tables for c in t.columns)
        if open_items:
            console.print(f"[yellow]{open_items} column(s) left flagged for review "
                          f"({bumped} raised from benign to sensitive to be safe). "
                          f"Run `fauxtocopy review {plan_path}` to answer them.[/]")
        if llm:
            console.print("[yellow]The model's descriptions have not been checked by you. "
                          f"`fauxtocopy review {plan_path}` shows them for approval.[/]")
    else:
        run_interview(plan, profiles, llm, console)
    dump_yaml(plan, plan_path, PLAN_HEADER)
    console.print(f"plan written to [bold]{plan_path}[/] (private)")
    return plan, tables


def _do_schema(plan, tables, schema_path: Path, md_path: Path | None):
    schema = build_schema(plan, tables)
    dump_yaml(schema, schema_path, SCHEMA_HEADER)
    console.print(f"schema written to [bold]{schema_path}[/] (shareable)")
    if md_path:
        md_path.write_text(to_markdown(schema))
        console.print(f"prompt-ready brief written to [bold]{md_path}[/]")
    return schema


def _do_audit(schema, real, synthetic, report: Path | None) -> str:
    checks = run_audit(schema, real, synthetic)
    grid = RichTable(title="leak audit", title_justify="left")
    for heading in ("", "table", "check", "detail"):
        grid.add_column(heading)
    colour = {"pass": "green", "warn": "yellow", "fail": "bold red"}
    for c in checks:
        grid.add_row(f"[{colour[c.status]}]{c.status}[/]", c.table, c.check, c.detail)
    console.print(grid)
    if report:
        report.write_text(audit_markdown(checks))
    return worst(checks)


@app.command()
def init(data: Annotated[Path, typer.Argument(help="Data file, SQLite database, or directory of files")],
         output: Annotated[Optional[Path], typer.Option("-o", "--output", help="Plan file to write")] = None,
         no_llm: Annotated[bool, typer.Option("--no-llm", help="Heuristics only; no model calls")] = False,
         yes: Annotated[bool, typer.Option("-y", "--yes", help="Do not ask questions; flag them in the plan")] = False,
         k_min: Annotated[int, typer.Option(help="Minimum occurrences before a value may be named")] = 10,
         think: ThinkOpt = False,
         model: ModelOpt = None, base_url: UrlOpt = None, allow_remote: RemoteOpt = False):
    """Profile the data, let the local model classify every column, then interview you."""
    plan_path = output or Path(f"{data.stem if data.is_file() else data.resolve().name}.plan.yaml")
    llm = _connect(model, base_url, allow_remote, no_llm, plan_path.resolve().parent, think)
    _do_init(data, plan_path, llm, yes, Policy(k_min=k_min))
    console.print(f"next: [bold]fauxtocopy schema {plan_path}[/]")


@app.command()
def review(plan_file: Annotated[Path, typer.Argument(help="Plan written by `init`")],
           no_llm: Annotated[bool, typer.Option("--no-llm")] = False,
           model: ModelOpt = None, base_url: UrlOpt = None, allow_remote: RemoteOpt = False):
    """Reopen the interview for columns still flagged in a plan."""
    plan = load_plan(plan_file)
    llm = _connect(model, base_url, allow_remote, no_llm, plan_file.resolve().parent)
    profiles = {t.name: profile_table(t) for t in load_dataset(Path(plan.source))}
    run_interview(plan, profiles, llm, console)
    dump_yaml(plan, plan_file, PLAN_HEADER)
    console.print(f"plan updated: [bold]{plan_file}[/]")


@app.command()
def schema(plan_file: Annotated[Path, typer.Argument(help="Plan written by `init`")],
           output: Annotated[Optional[Path], typer.Option("-o", "--output")] = None,
           markdown: Annotated[Optional[Path], typer.Option("--md", help="Also write a Markdown brief for pasting into an LLM")] = None,
           strict: Annotated[bool, typer.Option("--strict", help="Structure only: no ranges or frequencies")] = False,
           correlations: Annotated[bool, typer.Option("--correlations", help="Include rounded rank correlations between benign numeric columns")] = False):
    """Build the shareable schema from a plan and the real data."""
    plan = load_plan(plan_file)
    plan.policy.strict = plan.policy.strict or strict
    plan.policy.correlations = plan.policy.correlations or correlations
    flagged = [f"{t.name}.{c.name}" for t in plan.tables for c in t.columns if c.needs_review]
    if flagged:
        console.print(f"[yellow]warning: {len(flagged)} column(s) were never reviewed: "
                      f"{', '.join(flagged[:8])}{'...' if len(flagged) > 8 else ''}[/]")
    if not plan.descriptions_reviewed and any(
            c.description and c.description_by == "model" for t in plan.tables for c in t.columns):
        console.print("[yellow]warning: the descriptions in this schema were written by the local "
                      f"model and never approved. Run `fauxtocopy review {plan_file}` first, or "
                      "read them in the schema before sharing.[/]")
    tables = load_dataset(Path(plan.source))
    stem = plan_file.name.removesuffix(".yaml").removesuffix(".plan")
    out = output or plan_file.with_name(f"{stem}.schema.yaml")
    built = _do_schema(plan, tables, out, markdown or out.with_suffix(".md"))
    if _do_audit(built, tables, None, None) == "fail":
        _fail("the schema failed its own leak audit; do not share it")
    console.print(f"next: [bold]fauxtocopy synth {out} -o synthetic/[/]")


@app.command()
def synth(schema_file: Annotated[Path, typer.Argument(help="Schema written by `schema`")],
          outdir: Annotated[Path, typer.Option("-o", "--outdir")] = Path("synthetic"),
          rows: Annotated[Optional[int], typer.Option("-n", "--rows", help="Rows in the largest table (others scale)")] = None,
          scale: Annotated[float, typer.Option(help="Multiply every table's row count")] = 1.0,
          seed: Annotated[int, typer.Option()] = 0):
    """Generate synthetic data from a schema. Never touches the real data."""
    tables = synthesize(load_schema(schema_file), rows=rows, scale=scale, seed=seed)
    for path in write_tables(tables, outdir):
        console.print(f"wrote [bold]{path}[/]")
    console.print(", ".join(f"{t.name}: {len(t.df):,} rows" for t in tables))


@app.command()
def audit(schema_file: Annotated[Path, typer.Argument()],
          source: Annotated[Path, typer.Option("--source", help="The real data")],
          synthetic: Annotated[Optional[Path], typer.Option("--synthetic", help="Directory or file of synthetic data")] = None,
          report: Annotated[Optional[Path], typer.Option("--report", help="Write a Markdown report")] = None):
    """Check a schema (and synthetic data) against the real data for leaks."""
    status = _do_audit(load_schema(schema_file), load_dataset(source),
                       load_dataset(synthetic) if synthetic else None, report)
    if status == "fail":
        raise typer.Exit(1)


@app.command()
def run(data: Annotated[Path, typer.Argument(help="Data file, SQLite database, or directory")],
        outdir: Annotated[Path, typer.Option("-o", "--outdir")] = Path("fauxtocopy-out"),
        rows: Annotated[Optional[int], typer.Option("-n", "--rows")] = None,
        no_llm: Annotated[bool, typer.Option("--no-llm")] = False,
        yes: Annotated[bool, typer.Option("-y", "--yes")] = False,
        strict: Annotated[bool, typer.Option("--strict")] = False,
        correlations: Annotated[bool, typer.Option("--correlations")] = False,
        k_min: Annotated[int, typer.Option()] = 10, seed: Annotated[int, typer.Option()] = 0,
        think: ThinkOpt = False, model: ModelOpt = None, base_url: UrlOpt = None, allow_remote: RemoteOpt = False):
    """Everything in one go: init, schema, synth, audit."""
    outdir.mkdir(parents=True, exist_ok=True)
    llm = _connect(model, base_url, allow_remote, no_llm, outdir.resolve(), think)
    plan, tables = _do_init(data, outdir / "plan.private.yaml", llm, yes,
                            Policy(k_min=k_min, strict=strict, correlations=correlations))
    built = _do_schema(plan, tables, outdir / "schema.yaml", outdir / "schema.md")
    synthetic = synthesize(built, rows=rows, seed=seed)
    for path in write_tables(synthetic, outdir / "synthetic"):
        console.print(f"wrote [bold]{path}[/]")
    status = _do_audit(built, tables, synthetic, outdir / "audit.md")
    if status == "fail":
        _fail(f"leak audit failed; do not share anything in {outdir}")
    console.print(f"\n[bold green]done.[/] Shareable: {outdir}/schema.yaml, {outdir}/schema.md, "
                  f"{outdir}/synthetic/. Private: {outdir}/plan.private.yaml, {outdir}/.fauxtocopy/")


@app.command()
def doctor(model: ModelOpt = None, base_url: UrlOpt = None):
    """Check the local LLM setup."""
    console.print(f"fauxtocopy {__version__}")
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        console.print(f"GPU: {gpu or 'none reported'}")
    else:
        console.print("GPU: nvidia-smi not found (the model will run on CPU, slowly)")
    try:
        llm = LocalLLM(base_url, model)
        models = llm.available_models()
    except (RemoteEndpointError, LLMUnavailable) as exc:
        _fail(str(exc))
    console.print(f"endpoint: {llm.base_url} (loopback) - models: {', '.join(models) or 'none'}")
    if llm.model not in models:
        _fail(f"model {llm.model!r} not pulled; run `scripts/local-llm.sh pull {llm.model}`")
    reply = llm.ask_json("Reply in JSON.", "Is 'jane@example.org' an email address?",
                         {"type": "object", "properties": {"answer": {"type": "boolean"}},
                          "required": ["answer"]})
    console.print(f"[green]ok[/]: {llm.model} answered with schema-constrained JSON: {reply}")


if __name__ == "__main__":
    app()
