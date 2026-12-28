"""Independent leak checks: compare the schema and the synthetic data against the real data."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import yaml

from .ingest import Table
from .spec import Schema
from .synth import _space, parse_template

STRICT_OVERLAP = {"email", "ssn", "phone", "street_address", "national_id", "username", "ip_address"}


@dataclass
class Check:
    status: str  # pass | warn | fail
    table: str
    check: str
    detail: str


def _as_text(s: pd.Series, fmt: str | None = None) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime(fmt or "%Y-%m-%d %H:%M:%S").where(s.notna())
    if pd.api.types.is_float_dtype(s):
        return s.map(lambda v: None if pd.isna(v) else repr(float(v)))
    return s.astype("string").astype(object).where(s.notna())


def audit(schema: Schema, real: list[Table], synthetic: list[Table] | None = None) -> list[Check]:
    checks: list[Check] = []
    k = schema.policy.k_min
    real_by, synth_by = {t.name: t for t in real}, {t.name: t for t in (synthetic or [])}
    schema_text = yaml.safe_dump(schema.model_dump(), allow_unicode=True).lower()

    for ts in schema.tables:
        if ts.name not in real_by:
            checks.append(Check("fail", ts.name, "source", "table not found in the real data"))
            continue
        rt = real_by[ts.name]
        dropped = [c for c in rt.df.columns if c not in {col.name for col in ts.columns}]
        leaked_names = [c for c in dropped if re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", schema_text)]
        checks.append(Check("fail" if leaked_names else "pass", ts.name, "dropped columns absent",
                            f"named in schema: {leaked_names}" if leaked_names
                            else f"{len(dropped)} dropped column(s), none mentioned"))

        rare, quoted, extremes = [], [], []
        for col in ts.columns:
            s, gen = rt.df[col.name], col.generator
            counts = s.dropna().value_counts()
            if gen["kind"] == "categorical":
                floor = k * (2 if col.sensitivity == "quasi_identifier" else 1)
                bad = [v for v in gen["values"] if counts.get(v, 0) < floor]
                if bad:
                    rare.append(f"{col.name} ({len(bad)} value(s) under {floor} occurrences)")
            if col.dtype == "string":
                disclosed = {str(v).lower() for v in gen.get("values", [])}
                distinct = pd.Series(counts.index.astype(str)).head(20000)
                hits = [v for v in distinct
                        if len(v) >= 5 and v.lower() not in disclosed and v.lower() in schema_text
                        and re.search(rf"(?<!\w){re.escape(v.lower())}(?!\w)", schema_text)]
                if hits:
                    quoted.append(f"{col.name} ({len(hits)} real value(s), e.g. {hits[0]!r})")
            if gen["kind"] == "numeric" and len(counts) and "note" not in gen:
                for edge in (float(s.min()), float(s.max())):
                    if edge in gen["knots"] and counts.get(edge, 0) < k and gen["knots"][0] != gen["knots"][-1]:
                        extremes.append(f"{col.name} (true extreme {edge} is a knot)")
        checks.append(Check("fail" if rare else "pass", ts.name, "no rare category named",
                            "; ".join(rare) or f"every listed value occurs at least {k} times"))
        checks.append(Check("fail" if quoted else "pass", ts.name, "no private value quoted in schema",
                            "; ".join(quoted) or "no undisclosed string value appears in the schema text"))
        checks.append(Check("warn" if extremes else "pass", ts.name, "extremes not exposed",
                            "; ".join(extremes) or "no true minimum or maximum appears as a knot"))

        if ts.name not in synth_by:
            continue
        sdf, rdf = synth_by[ts.name].df, rt.df
        escaped = []
        for col in ts.columns:
            if col.generator["kind"] == "categorical" and col.name in sdf:
                allowed = {str(v) for v in col.generator["values"]} | {col.generator.get("other_label", "")}
                extra = set(sdf[col.name].dropna().astype(str)) - allowed
                if extra:
                    escaped.append(f"{col.name} ({len(extra)})")
        checks.append(Check("fail" if escaped else "pass", ts.name, "synthetic stays inside schema",
                            "; ".join(escaped) or "categorical columns only use listed values"))

        hidden = [c for c in ts.columns if c.generator["kind"] in ("faker", "pattern", "text")]
        for col in hidden:
            if col.name not in sdf:
                continue
            real_vals = set(_as_text(rdf[col.name]).dropna())
            synth_vals = set(_as_text(sdf[col.name]).dropna())
            if not synth_vals:
                continue
            rate = len(real_vals & synth_vals) / len(synth_vals)
            expected = 0.0
            if col.generator["kind"] == "pattern":  # collisions that the shape alone makes likely
                space = sum(_space(parse_template(t)) for t in col.generator["templates"])
                expected = min(1.0, len(real_vals) / max(space, 1))
            strict = col.semantic_type in STRICT_OVERLAP
            status = "pass"
            if rate > 2 * expected + 0.01:
                status = "fail" if strict and rate > 2 * expected + 0.05 else "warn"
            note = f" (about {expected:.0%} expected by chance from the shape alone)" if expected >= 0.005 \
                else " (a few chance collisions are normal for common names)" if rate else ""
            checks.append(Check(status, ts.name, f"value overlap: {col.name}",
                                f"{rate:.2%} of synthetic values also occur in the real column{note}"))

        shared = [c.name for c in ts.columns if c.name in sdf and c.name in rdf
                  and c.generator["kind"] not in ("sequence", "foreign_key")]
        continuous = [c for c in ts.columns if c.generator["kind"] in ("numeric", "datetime")]
        if shared and (hidden or continuous):
            fmts = {c.name: c.format for c in ts.columns}
            left = pd.DataFrame({c: _as_text(rdf[c], fmts[c]) for c in shared}).fillna("\0").drop_duplicates()
            right = pd.DataFrame({c: _as_text(sdf[c], fmts[c]) for c in shared}).fillna("\0").drop_duplicates()
            matches = len(left.merge(right, on=shared))
            # with no hidden column a match can only be a coincidence of published ranges
            status = "pass" if not matches else "fail" if hidden else "warn"
            checks.append(Check(status, ts.name, "no real row reproduced",
                                f"{matches} synthetic row(s) equal a real row on all {len(shared)} "
                                "non-key columns"))
        else:
            checks.append(Check("pass", ts.name, "no real row reproduced",
                                "skipped: table has only keys and published categories"))
    return checks


def worst(checks: list[Check]) -> str:
    statuses = {c.status for c in checks}
    return "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"


def to_markdown(checks: list[Check]) -> str:
    lines = [f"# fauxtocopy audit: {worst(checks).upper()}", "",
             "| status | table | check | detail |", "|---|---|---|---|"]
    lines += [f"| {c.status} | {c.table} | {c.check} | {c.detail} |" for c in checks]
    return "\n".join(lines) + "\n"
