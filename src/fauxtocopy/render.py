"""Render the shareable schema as a compact Markdown brief to paste into a remote LLM."""
from __future__ import annotations

from .spec import ColumnSchema, Schema


def _summary(col: ColumnSchema) -> str:
    gen = col.generator
    kind = gen["kind"]
    if kind == "sequence":
        return "unique sequential key"
    if kind == "foreign_key":
        text = f"references `{gen['table']}.{gen['column']}`"
        if gen.get("fanout_knots"):
            text += f"; rows per parent (5/25/50/75/95%): {'/'.join(f'{k:g}' for k in gen['fanout_knots'])}"
        return text
    if kind == "numeric":
        knots = gen["knots"]
        if "note" in gen:
            return f"{gen['note']}: {knots[0]:g} to {knots[-1]:g}"
        return (f"approx. range {knots[0]:g} to {knots[-1]:g}, median about "
                f"{knots[len(knots) // 2]:g} (tails clipped)")
    if kind == "datetime":
        return f"approx. {gen['knots'][0]} to {gen['knots'][-1]} ({gen['granularity']} precision)"
    if kind == "categorical":
        pairs = [f"`{v}` ({w:.0%})" for v, w in zip(gen["values"][:12], gen["weights"])]
        more = f", +{len(gen['values']) - 12} more" if len(gen["values"]) > 12 else ""
        other = f"; other, suppressed values: {gen['other_weight']:.0%}" if gen.get("other_weight") else ""
        return ", ".join(pairs) + more + other
    if kind == "pattern":
        shapes = ", ".join(f"`{t}`" for t in gen["templates"][:3])
        return f"shape {shapes} (9=digit, A/a=letter, \\x=literal); values are fake"
    if kind == "faker":
        return f"fake {gen['provider'].replace('_', ' ')}"
    if kind == "text":
        knots = gen["length_knots"]
        return f"free text, about {knots[0]:g} to {knots[-1]:g} characters; content is placeholder"
    return kind


def to_markdown(schema: Schema) -> str:
    lines = ["# Dataset schema (privacy-preserving)", "",
             "This describes a private dataset that cannot be shared. Values, ranges and frequencies "
             "below are deliberately coarsened, and any sample files are synthetic. Write analysis "
             "code against the file names, column names, types and formats given here; it will be "
             "run on the real data locally. Do not rely on specific values of identifier columns, "
             "and expect categories and extremes beyond those listed.", ""]
    lines += [f"- {note}" for note in schema.notes] + [""]
    for t in schema.tables:
        lines += [f"## `{t.name}`  (file `{t.file}`, about {t.rows:,} rows)", ""]
        if t.description:
            lines += [t.description, ""]
        if t.primary_key:
            lines.append(f"- Primary key: `{t.primary_key}`")
        for fk in t.foreign_keys:
            lines.append(f"- Foreign key: `{fk.column}` -> `{fk.ref_table}.{fk.ref_column}`")
        if t.withheld_columns:
            lines.append(f"- {t.withheld_columns} column(s) of the real table are withheld entirely.")
        lines += ["", "| column | type | meaning | sensitivity | nulls | values |", "|---|---|---|---|---|---|"]
        for c in t.columns:
            dtype = c.dtype + (f" as text `{c.format}`" if c.format else "") + (", unique" if c.unique else "")
            cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{c.name}` | {dtype} | {cell(c.description)} | {c.sensitivity} | "
                         f"{c.null_rate:.0%} | {cell(_summary(c))} |")
        if t.correlations:
            lines += ["", "Rank correlations (Spearman, rounded): " + "; ".join(
                f"{a}~{b}: {t.correlations['matrix'][i][j]:+.1f}"
                for i, a in enumerate(t.correlations["columns"])
                for j, b in enumerate(t.correlations["columns"])
                if i < j and t.correlations["matrix"][i][j])]
        lines.append("")
    return "\n".join(lines)
