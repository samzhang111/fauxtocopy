"""Build the shareable schema from the real data and the plan, applying disclosure control.

Everything the outside world learns about the data is decided in this file:
  * direct identifiers and keys: only their shape (a character template) or a Faker provider
  * categorical values: named only when they occur at least k times
  * numbers and dates: a few rounded quantile knots, with the tails clipped
  * free text: length only
  * descriptions written by the local model: scrubbed of any real value
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .ingest import Table
from .profile import mask_of
from .spec import SEMANTIC, ColumnPlan, ColumnSchema, Plan, Policy, Schema, TablePlan, TableSchema

PATTERN_FIRST = {"phone", "ssn", "national_id", "identifier", "postal_code"}
MAX_TEMPLATE = 64


def _round_sig(x: float, sig: int) -> float:
    if x == 0 or not math.isfinite(x):
        return 0.0
    return round(x, sig - 1 - math.floor(math.log10(abs(x))))


def _unit(lo: float, hi: float, parts: int) -> float | None:
    span = hi - lo
    if span <= 0:
        return None
    return 10.0 ** math.floor(math.log10(span / parts))


def _decimals(x: pd.Series) -> int:
    probe = x.sample(min(200, len(x)), random_state=0)
    return int(min(6, max((len(f"{v:.6f}".rstrip("0").split(".")[1]) for v in probe), default=0)))


def numeric_generator(x: pd.Series, integer: bool, coarse: bool, policy: Policy) -> dict:
    x = x.dropna().astype(float)
    gen: dict = {"kind": "numeric", "integer": integer}
    if not integer:
        gen["decimals"] = _decimals(x) if len(x) else 2
    if policy.strict or len(x) < policy.k_min:
        top = float(np.quantile(x, 0.9)) if len(x) >= policy.k_min else 1.0
        magnitude = 10.0 ** math.ceil(math.log10(abs(top))) if top else 1.0
        gen["knots"] = [0.0, magnitude]
        gen["note"] = "placeholder range (order of magnitude only)"
        return gen
    lo, hi, n_knots = (0.05, 0.95, 5) if coarse else (0.01, 0.99, 11)
    knots = np.quantile(x, np.linspace(lo, hi, n_knots))
    unit = _unit(knots[0], knots[-1], 5 if coarse else 20)
    if unit is not None:
        if integer:
            unit = max(unit, 1.0)
        knots = np.round(knots / unit) * unit
    knots = np.maximum.accumulate(knots)
    gen["knots"] = [float(round(k, 10)) for k in knots]
    gen["tails_clipped_at"] = [lo, hi]
    return gen


def datetime_generator(x: pd.Series, logical: str, semantic: str, coarse: bool, policy: Policy) -> dict:
    x = x.dropna()
    gen: dict = {"kind": "datetime", "date_only": logical == "date"}
    if policy.strict or len(x) < policy.k_min:
        year = int(x.dt.year.median()) if len(x) >= policy.k_min else 2000
        decade = year // 10 * 10
        gen.update(knots=[f"{decade}-01-01", f"{decade + 10}-01-01"], granularity="decade",
                   note="placeholder range (decade only)")
        return gen
    lo, hi, n_knots = (0.05, 0.95, 5) if coarse else (0.01, 0.99, 11)
    granularity = "year" if semantic == "date_of_birth" else "month" if coarse else "day"
    freq = {"year": "Y", "month": "M", "day": "D"}[granularity]
    knots = x.quantile(np.linspace(lo, hi, n_knots)).dt.to_period(freq).dt.start_time
    knots = knots.cummax()
    gen.update(knots=[k.strftime("%Y-%m-%d") for k in knots], granularity=granularity,
               tails_clipped_at=[lo, hi])
    return gen


def categorical_generator(x: pd.Series, coarse: bool, quasi: bool, policy: Policy) -> dict | None:
    """Name the values that occur often enough; lump the rest into `other`."""
    x = x.dropna()
    if x.empty:
        return None
    counts = x.value_counts()
    k = policy.k_min * (2 if quasi else 1)
    kept = counts[counts >= k].head(policy.max_categories)
    if kept.empty:
        return None
    digits = 2 if coarse else 3
    weights = [max(round(float(c) / len(x), digits), 10 ** -digits) for c in kept]
    other = max(0.0, round(1 - float(kept.sum()) / len(x), digits))
    if kept.sum() < len(x):
        other = max(other, 10 ** -digits)  # do not reveal whether "other" is 1 row or 100
    values = [v.item() if hasattr(v, "item") else v for v in kept.index]
    if policy.strict:
        weights, other = [round(1 / len(values), 3)] * len(values), 0.0
    gen = {"kind": "categorical", "values": values, "weights": weights}
    if other:
        gen.update(other_weight=other, other_label=policy.other_label)
    return gen


def _escape(ch: str) -> str:
    return "\\" + ch if ch.isalnum() or ch == "\\" else ch


def template_generator(x: pd.Series, policy: Policy, unique: bool) -> dict:
    """Describe strings by shape. `9` = digit, `A` = upper, `a` = lower, `\\x` = literal x.
    A position stays literal only when at least k values share the shape and all agree on it."""
    text = x.dropna().astype(str)
    gen: dict = {"kind": "pattern", "unique": unique}
    if text.empty:
        gen["templates"], gen["weights"] = ["aaaaaaaa"], [1.0]
        return gen
    masks = text.map(mask_of)
    counts = masks.value_counts()
    kept = counts[(counts >= policy.k_min) & (counts.index.str.len() <= MAX_TEMPLATE)].head(5)
    templates, weights = [], []
    for mask, count in kept.items():
        group = text[masks == mask]
        out = []
        for i, token in enumerate(mask):
            if token in "9Aa":
                chars = group.str[i]
                first = chars.iloc[0]
                out.append(_escape(first) if not policy.strict and (chars == first).all() else token)
            else:
                out.append(_escape(token))
        templates.append("".join(out))
        weights.append(round(float(count) / len(text), 2) or 0.01)
    if not templates:  # shapes too varied to publish any: fall back to a generic word
        length = int(min(MAX_TEMPLATE, max(1, round(float(text.str.len().median()), -1) or 8)))
        templates, weights = ["a" * length], [1.0]
        gen["note"] = "shapes too varied to describe; generic placeholder"
    gen["templates"], gen["weights"] = templates, weights
    return gen


def text_generator(x: pd.Series, policy: Policy) -> dict:
    lengths = x.dropna().astype(str).str.len()
    gen: dict = {"kind": "text"}
    if policy.strict or len(lengths) < policy.k_min:
        gen["length_knots"] = [20.0, 200.0]
    else:
        knots = np.quantile(lengths, [0.1, 0.5, 0.9])
        gen["length_knots"] = [float(max(1.0, _round_sig(k, 1))) for k in np.maximum.accumulate(knots)]
    return gen


def build_generator(s: pd.Series, col: ColumnPlan, logical: str, policy: Policy,
                    role: str | None) -> dict:
    nonnull = s.dropna()
    n_unique = int(nonnull.nunique())
    all_unique = len(nonnull) >= policy.k_min and n_unique == len(nonnull)
    semantic, sens = col.semantic_type, col.sensitivity
    coarse = sens in ("quasi_identifier", "sensitive")
    quasi = sens == "quasi_identifier"
    direct = sens == "direct_identifier"
    provider = SEMANTIC.get(semantic, (None, None))[1]

    if role == "pk":
        return {"kind": "sequence", "start": 1} if logical == "integer" \
            else template_generator(s, policy, unique=True)

    if logical in ("date", "datetime"):
        if direct:  # an exact timestamp that identifies someone: publish the decade only
            return datetime_generator(s, logical, semantic, True, policy.model_copy(update={"strict": True}))
        return datetime_generator(s, logical, semantic, coarse, policy)

    if logical == "boolean":
        return categorical_generator(s, coarse, quasi, policy) or \
            {"kind": "categorical", "values": [True, False], "weights": [0.5, 0.5]}

    if logical in ("integer", "float"):
        if direct:  # numeric identifier (account number, numeric MRN): shape only
            return template_generator(s.astype("Int64").astype("string") if logical == "integer"
                                      else s.astype("string"), policy, unique=all_unique) | {"cast": logical}
        if logical == "integer" and n_unique <= 12 and not policy.strict:
            gen = categorical_generator(s, coarse, quasi, policy)
            if gen and gen.get("other_weight", 0) <= 0.2:
                return gen
        return numeric_generator(s, logical == "integer", coarse, policy)

    # strings
    text = nonnull.astype(str)
    mean_len = float(text.str.len().mean()) if len(text) else 0.0
    if direct:
        if semantic in PATTERN_FIRST or not provider:
            return template_generator(s, policy, unique=all_unique)
        return {"kind": "faker", "provider": provider, "unique": all_unique}
    if semantic == "free_text" or mean_len > 60:
        return text_generator(s, policy)
    gen = categorical_generator(s, coarse, quasi, policy)
    if gen and (n_unique <= policy.max_categories or gen.get("other_weight", 0) <= 0.2):
        return gen
    if provider and semantic not in PATTERN_FIRST:
        return {"kind": "faker", "provider": provider, "unique": all_unique}
    return template_generator(s, policy, unique=all_unique)


def fk_generator(child: pd.Series, parent_keys: pd.Series, ref_table: str, ref_column: str,
                 policy: Policy) -> dict:
    gen = {"kind": "foreign_key", "table": ref_table, "column": ref_column}
    fanout = child.dropna().value_counts().reindex(parent_keys.dropna().unique(), fill_value=0)
    if not policy.strict and len(fanout) >= policy.k_min:
        knots = np.round(np.quantile(fanout, [0.05, 0.25, 0.5, 0.75, 0.95]))
        gen["fanout_knots"] = [float(k) for k in knots]
    return gen


def scrub_description(text: str, values: set[str], fallback: str) -> str:
    """Drop a model-written description if it quotes a value that is not being disclosed."""
    if not text:
        return fallback
    low = text.lower()
    for v in values:
        if len(v) >= 4 and re.search(rf"(?<![\w]){re.escape(v.lower())}(?![\w])", low):
            return fallback
    return text


def _private_values(s: pd.Series, generator: dict, limit: int = 20000) -> set[str]:
    disclosed = {str(v) for v in generator.get("values", [])}
    distinct = pd.Series(s.dropna().unique()).astype(str)
    return set(distinct.head(limit)) - disclosed


def _correlations(table: Table, columns: list[ColumnSchema], policy: Policy) -> dict | None:
    names = [c.name for c in columns
             if c.generator["kind"] in ("numeric", "datetime") and c.sensitivity == "benign"
             and "note" not in c.generator]
    if len(names) < 2 or len(table.df) < 10 * policy.k_min:
        return None
    frame = pd.DataFrame({n: pd.to_numeric(table.df[n], errors="coerce")
                          if not pd.api.types.is_datetime64_any_dtype(table.df[n])
                          else table.df[n].astype("int64").where(table.df[n].notna()) for n in names})
    rho = frame.astype(float).corr(method="spearman", min_periods=10 * policy.k_min).fillna(0.0)
    matrix = (rho.round(1) + 0.0).to_numpy(copy=True)
    np.fill_diagonal(matrix, 1.0)
    if not (np.abs(matrix - np.eye(len(names))) > 0).any():
        return None
    return {"method": "spearman, rounded to 0.1", "columns": names, "matrix": matrix.tolist()}


def build_schema(plan: Plan, tables: list[Table]) -> Schema:
    policy = plan.policy
    by_name = {t.name: t for t in tables}
    out: list[TableSchema] = []
    for tp in plan.tables:
        if tp.name not in by_name:
            raise ValueError(f"table {tp.name!r} is in the plan but not in the data")
        table = by_name[tp.name]
        missing = [c.name for c in tp.columns if c.name not in table.df.columns]
        unplanned = [c for c in table.df.columns if c not in {p.name for p in tp.columns}]
        if missing or unplanned:
            raise ValueError(f"{tp.name}: plan and data disagree (missing {missing}, "
                             f"unplanned {unplanned}); re-run `fauxtocopy init`")
        out.append(_build_table(tp, table, plan, by_name, policy))
    k = policy.k_min
    notes = [
        "Synthetic stand-in metadata produced by fauxtocopy. No row of the real data is reproduced.",
        "Direct identifiers and keys are described by shape or by a fake-data provider only.",
        f"A categorical value is listed only if it occurs at least {k} times "
        f"({2 * k} for quasi-identifiers); the rest are merged into '{policy.other_label}'.",
        "Numbers and dates are summarised by a few rounded quantile knots with the tails clipped, "
        "so true minima and maxima are not shown. Row counts are rounded.",
        "Columns are generated independently unless a `correlations` block is present.",
        "These are heuristic disclosure controls, not a formal (differential) privacy guarantee.",
    ]
    if policy.strict:
        notes.insert(1, "STRICT mode: structure only; all ranges and weights are placeholders.")
    return Schema(notes=notes, policy=policy, tables=out)


def _build_table(tp: TablePlan, table: Table, plan: Plan, by_name: dict[str, Table],
                 policy: Policy) -> TableSchema:
    kept_names = {c.name for c in tp.columns if c.sensitivity != "drop"}
    pk = tp.primary_key if tp.primary_key in kept_names else None
    fks = []
    for fk in tp.foreign_keys:
        parent = plan.table(fk.ref_table)
        parent_kept = parent.primary_key == fk.ref_column and \
            parent.column(fk.ref_column).sensitivity != "drop"
        if fk.column in kept_names and fk.column != pk and parent_kept:
            fks.append(fk)
    fk_by_col = {fk.column: fk for fk in fks}
    columns: list[ColumnSchema] = []
    for cp in tp.columns:
        if cp.sensitivity == "drop":
            continue
        s, logical = table.df[cp.name], table.logical[cp.name]
        if cp.name in fk_by_col:
            fk = fk_by_col[cp.name]
            gen = fk_generator(s, by_name[fk.ref_table].df[fk.ref_column], fk.ref_table,
                               fk.ref_column, policy)
        else:
            gen = build_generator(s, cp, logical, policy, "pk" if cp.name == pk else None)
        null_rate = 0.0 if cp.name == pk else float(s.isna().mean())
        if 0 < null_rate < 0.01:
            null_rate = 0.01
        fallback = f"{cp.semantic_type.replace('_', ' ')} ({logical})"
        description = scrub_description(cp.description, _private_values(s, gen), fallback) \
            if logical == "string" or gen["kind"] == "pattern" else (cp.description or fallback)
        columns.append(ColumnSchema(
            name=cp.name, dtype=logical, semantic_type=cp.semantic_type, sensitivity=cp.sensitivity,
            description=description, null_rate=round(null_rate, 2),
            unique=cp.name == pk or bool(gen.get("unique")), format=table.formats.get(cp.name),
            generator=gen))
    all_private: set[str] = set()
    for c in columns:
        if c.dtype == "string":
            all_private |= _private_values(table.df[c.name], c.generator, limit=5000)
    return TableSchema(
        name=tp.name, file=tp.file, format=tp.format,
        description=scrub_description(tp.description, all_private, ""),
        rows=int(_round_sig(len(table.df), 2)), primary_key=pk, foreign_keys=fks, columns=columns,
        withheld_columns=len(tp.columns) - len(columns),
        correlations=_correlations(table, columns, policy) if policy.correlations and not policy.strict else None)
