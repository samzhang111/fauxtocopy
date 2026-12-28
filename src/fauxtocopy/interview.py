"""The init interview: show the first pass, then let the local model ask its questions."""
from __future__ import annotations

from typing import Callable

from rich.console import Console
from rich.table import Table as RichTable

from .annotate import reclassify
from .llm import LLMUnavailable, LocalLLM
from .profile import ColumnProfile
from .spec import RANK, SEMANTIC, SENSITIVITIES, ColumnPlan, Plan

STYLE = {"direct_identifier": "bold red", "quasi_identifier": "yellow", "sensitive": "magenta",
         "benign": "green", "drop": "dim"}
EFFECT = {
    "direct_identifier": "replaced by fake values; nothing about the real ones is exported",
    "quasi_identifier": "coarse distribution only; rare values suppressed",
    "sensitive": "coarse distribution only; rare values suppressed",
    "benign": "finer distribution; rare values still suppressed",
    "drop": "left out of the schema and the synthetic data entirely",
}


def show_plan(plan: Plan, console: Console) -> None:
    for t in plan.tables:
        title = f"{t.name}  ({t.file})"
        grid = RichTable(title=title, title_justify="left", caption=t.description or None,
                         caption_justify="left")
        for heading in ("column", "type", "looks like", "sensitivity", "conf", "by", ""):
            grid.add_column(heading)
        fks = {fk.column: f"-> {fk.ref_table}.{fk.ref_column}" for fk in t.foreign_keys}
        for c in t.columns:
            role = "PK" if c.name == t.primary_key else fks.get(c.name, "")
            grid.add_row(c.name, c.dtype, c.semantic_type,
                         f"[{STYLE[c.sensitivity]}]{c.sensitivity}[/]", f"{c.confidence:.2f}",
                         c.decided_by, ("? " if c.needs_review else "") + role)
        console.print(grid)


def _apply_level(col: ColumnPlan, level: str) -> None:
    col.sensitivity = level  # type: ignore[assignment]
    col.decided_by, col.needs_review, col.confidence = "user", False, 1.0


def resolve_unattended(plan: Plan) -> int:
    """No human available: leave open questions flagged, and err on the strict side."""
    bumped = 0
    for t in plan.tables:
        for c in t.columns:
            if c.needs_review and c.sensitivity == "benign":
                c.sensitivity = "sensitive"
                c.rationale += " [unreviewed: raised from benign to sensitive]"
                bumped += 1
    return bumped


def run_interview(plan: Plan, profiles: dict[str, dict[str, ColumnProfile]], llm: LocalLLM | None,
                  console: Console, ask: Callable[[str], str] | None = None) -> None:
    ask = ask or (lambda prompt: console.input(prompt))
    show_plan(plan, console)
    pending = [(t, c) for t in plan.tables for c in t.columns if c.needs_review]
    pending.sort(key=lambda tc: (not tc[1].question, tc[1].confidence))
    if pending:
        console.print(f"\n[bold]{len(pending)} column(s) need your judgement.[/] For each: press "
                      "[bold]Enter[/] to keep the proposal, pick a number, type [bold]a[/] to accept "
                      "all remaining proposals, or answer in your own words"
                      + (" and the local model will reclassify." if llm else "."))
    accept_all = False
    for i, (t, c) in enumerate(pending, 1):
        if accept_all:
            break
        prof = profiles[t.name][c.name]
        while True:
            console.print(f"\n[bold cyan][{i}/{len(pending)}] {t.name}.{c.name}[/]  "
                          f"{c.dtype}, {prof.n_unique} distinct, looks like [bold]{c.semantic_type}[/]")
            if c.description:
                console.print(f"  {c.description}")
            console.print(f"  [dim]samples (never leave this machine):[/] {', '.join(prof.samples[:5])}")
            console.print(f"  proposal: [{STYLE[c.sensitivity]}]{c.sensitivity}[/] "
                          f"(confidence {c.confidence:.2f}) [dim]{c.rationale}[/]")
            if c.question:
                console.print(f"  [bold]Q:[/] {c.question}")
            for n, level in enumerate(SENSITIVITIES, 1):
                console.print(f"    [{n}] [{STYLE[level]}]{level:<18}[/] [dim]{EFFECT[level]}[/]")
            reply = ask("  > ").strip()
            if reply == "":
                _apply_level(c, c.sensitivity)
                break
            if reply.lower() == "a":
                accept_all = True
                break
            if reply.isdigit() and 1 <= int(reply) <= len(SENSITIVITIES):
                _apply_level(c, SENSITIVITIES[int(reply) - 1])
                break
            if reply in SENSITIVITIES:
                _apply_level(c, reply)
                break
            if not llm:
                console.print("  [red]No local model is running, so pick a number.[/]")
                continue
            try:
                new = reclassify(llm, t.name, c, prof, reply)
            except (LLMUnavailable, ValueError, KeyError) as exc:
                console.print(f"  [red]model call failed ({exc}); pick a number instead.[/]")
                continue
            c.semantic_type, c.sensitivity = new["semantic_type"], new["sensitivity"]
            c.description = new["description"].strip() or c.description
            c.rationale = f"{new['rationale'].strip()} [owner said: {reply}]"
            c.question, c.confidence = "", 0.9
            console.print("  [dim]reclassified; Enter to confirm, or override.[/]")
    if accept_all:
        for _, c in pending:
            if c.needs_review:
                _apply_level(c, c.sensitivity)

    final_review(plan, console, ask)


def show_descriptions(plan: Plan, console: Console) -> None:
    for t in plan.tables:
        grid = RichTable(title=f"{t.name}: {t.description or '(no description)'}",
                         title_justify="left")
        for heading in ("column", "sensitivity", "description (will be shared)", "by"):
            grid.add_column(heading)
        for c in t.columns:
            if c.sensitivity == "drop":
                grid.add_row(c.name, "[dim]drop[/]", "[dim](withheld)[/]", "")
            else:
                grid.add_row(c.name, f"[{STYLE[c.sensitivity]}]{c.sensitivity}[/]",
                             c.description or "[dim](none)[/]", c.description_by)
        console.print(grid)


def final_review(plan: Plan, console: Console, ask: Callable[[str], str]) -> None:
    """Last look: the owner checks every description and can still change any level."""
    console.print("\n[bold]Anything else to change?[/] The descriptions below were written by the "
                  "local model from the column names and a few values. They go into the shared "
                  "schema word for word, so check that each is true and says nothing you would "
                  "not tell an outsider.")
    show_descriptions(plan, console)
    console.print("  [bold]table.column: new description[/]   rewrite a column's description\n"
                  "  [bold]table: new description[/]          rewrite a table's description\n"
                  "  [bold]table.column: -[/]                 remove a description\n"
                  f"  [bold]table.column=level[/]              change sensitivity "
                  f"({', '.join(SENSITIVITIES)})\n"
                  "  [bold]show[/] to list them again, [bold]Enter[/] to approve everything as shown.")
    tables = {t.name for t in plan.tables}
    while True:
        reply = ask("  > ").strip()
        if not reply:
            break
        if reply.lower() == "show":
            show_descriptions(plan, console)
            continue
        cuts = [i for i in (reply.find(":"), reply.find("=")) if i > 0]
        try:
            if not cuts:
                raise ValueError("expected 'table.column: text' or 'table.column=level'")
            cut = min(cuts)
            target, value = reply[:cut].strip(), reply[cut + 1:].strip()
            if reply[cut] == ":":
                text = "" if value == "-" else value
                if target in tables:
                    table = plan.table(target)
                    table.description, table.description_by = text, "user"
                else:
                    tname, cname = target.split(".", 1) if "." in target else (plan.tables[0].name, target)
                    col = plan.table(tname).column(cname)
                    col.description, col.description_by = text, "user"
                console.print(f"  {target}: {text or '(removed)'}")
            else:
                tname, cname = target.split(".", 1) if "." in target else (plan.tables[0].name, target)
                level = SENSITIVITIES[int(value) - 1] if value.isdigit() else value
                if level not in SENSITIVITIES:
                    raise ValueError(f"unknown level {level!r}")
                _apply_level(plan.table(tname).column(cname), level)
                console.print(f"  {tname}.{cname} -> [{STYLE[level]}]{level}[/]")
        except (ValueError, StopIteration, IndexError) as exc:
            console.print(f"  [red]could not apply that ({exc or 'no such table or column'}).[/]")
    plan.descriptions_reviewed = True


def strictest(a: str, b: str) -> str:
    return a if RANK[a] >= RANK[b] else b


__all__ = ["run_interview", "resolve_unattended", "show_plan", "strictest", "SEMANTIC"]
