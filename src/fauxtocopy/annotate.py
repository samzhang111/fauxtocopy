"""First pass over the columns: heuristics always, the local LLM when available."""
from __future__ import annotations

import json
from typing import Callable

from .ingest import Table
from .llm import LocalLLM
from .profile import (ColumnProfile, default_sensitivity, find_foreign_keys, find_primary_key,
                      profile_table)
from .spec import RANK, SEMANTIC_TYPES, SENSITIVITIES, ColumnPlan, Plan, Policy, TablePlan

CHUNK = 12  # columns per LLM call

SYSTEM = """You are a data-privacy analyst running on the data owner's own machine. You are \
shown column profiles (with a few raw sample values) from a private dataset. Your job is to \
classify each column so that a schema of the dataset can be shared with outsiders without \
leaking private information.

Sensitivity levels:
- direct_identifier: identifies a person or entity by itself (names, emails, phone numbers, \
government or record IDs, street addresses, account numbers, device IDs).
- quasi_identifier: does not identify alone but can in combination (birth dates, postal codes, \
small-area geography, gender, age, employer, job title, rare demographics, exact event dates).
- sensitive: private facts about a person that would harm them if linked to them (health, \
finances, grades, legal, beliefs, free-text notes).
- benign: operational or aggregate facts with no realistic privacy risk.
- drop: should not appear in any output at all.

Rules:
- NEVER quote or paraphrase a sample value in description, rationale or question. Describe \
kinds of values only (say "an email address", never the address).
- description: one neutral sentence on what the column holds, useful to an analyst.
- confidence: 0 to 1, how sure you are of BOTH semantic_type and sensitivity.
- question: ask the data owner ONE specific question only when their answer would change your \
classification and you cannot infer it (unknown abbreviations, ambiguous codes, whether an ID \
maps to real people, whether locations or dates are fine-grained enough to re-identify). \
Mention what hinges on the answer. At most 35 words. Use an empty string when you have no \
real question; do not ask for confirmation of obvious cases."""


def _annotation_schema(names: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "table_description": {"type": "string"},
            "columns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": names},
                        "semantic_type": {"type": "string", "enum": SEMANTIC_TYPES},
                        "sensitivity": {"type": "string", "enum": SENSITIVITIES},
                        "description": {"type": "string"},
                        "confidence": {"type": "number"},
                        "rationale": {"type": "string"},
                        "question": {"type": "string"},
                    },
                    "required": ["name", "semantic_type", "sensitivity", "description",
                                 "confidence", "rationale", "question"],
                },
            },
        },
        "required": ["table_description", "columns"],
    }


RECLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "semantic_type": {"type": "string", "enum": SEMANTIC_TYPES},
        "sensitivity": {"type": "string", "enum": SENSITIVITIES},
        "description": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["semantic_type", "sensitivity", "description", "rationale"],
}


def _column_card(p: ColumnProfile, role: str | None) -> dict:
    card = {"name": p.name, "dtype": p.logical, "null_rate": round(p.n_null / p.n, 3) if p.n else 0,
            "distinct_values": p.n_unique, "samples": p.samples}
    if role:
        card["role"] = role
    if p.value_hits:
        card["pattern_detectors"] = {k: round(v, 2) for k, v in p.value_hits.items()}
    return card


def heuristic_column(p: ColumnProfile, max_categories: int) -> ColumnPlan:
    semantic, confidence, reason = p.guess(max_categories)
    return ColumnPlan(name=p.name, dtype=p.logical, semantic_type=semantic,
                      sensitivity=default_sensitivity(semantic), confidence=confidence,
                      decided_by="heuristic", rationale=f"heuristic: {reason}",
                      needs_review=confidence < 0.7)


def _merge(base: ColumnPlan, p: ColumnProfile, ans: dict) -> ColumnPlan:
    """Combine the LLM's answer with the heuristic guess; on conflict the stricter level wins."""
    col = base.model_copy(update={
        "semantic_type": ans["semantic_type"], "sensitivity": ans["sensitivity"],
        "description": ans["description"].strip(),
        "confidence": max(0.0, min(1.0, float(ans["confidence"]))),
        "decided_by": "llm", "rationale": ans["rationale"].strip(),
        "question": ans["question"].strip()})
    if col.semantic_type in ("date", "datetime") and base.semantic_type == "date_of_birth":
        col.semantic_type = "date_of_birth"  # keep the more specific reading of the name
    strong = base.confidence >= 0.9  # the guess came from the values themselves
    if strong and RANK[base.sensitivity] > RANK[col.sensitivity]:
        differs = base.semantic_type != col.semantic_type
        col.rationale += (f" [values look like {base.semantic_type}; kept the stricter level "
                          f"{base.sensitivity} instead of {col.sensitivity}]")
        if differs and not col.question:
            col.question = (f"Values look like {base.semantic_type.replace('_', ' ')}s, but the "
                            f"model read this column as {col.semantic_type.replace('_', ' ')}. "
                            "Which is right?")
        col.semantic_type, col.sensitivity = base.semantic_type, base.sensitivity
        if differs:
            col.confidence = min(col.confidence, 0.5)
    col.needs_review = bool(col.question) or col.confidence < 0.7
    return col


def build_plan(tables: list[Table], source: str, llm: LocalLLM | None, policy: Policy | None = None,
               progress: Callable[[str], None] = lambda msg: None) -> Plan:
    policy = policy or Policy()
    profiles = {t.name: profile_table(t) for t in tables}
    pks = {t.name: find_primary_key(t, profiles[t.name]) for t in tables}
    fks = find_foreign_keys(tables, pks)
    plans: list[TablePlan] = []
    for t in tables:
        profs = profiles[t.name]
        cols = {name: heuristic_column(p, policy.max_categories) for name, p in profs.items()}
        roles = {fk.column: f"foreign key to {fk.ref_table}.{fk.ref_column}" for fk in fks[t.name]}
        if pks[t.name]:
            roles[pks[t.name]] = "primary key"
        description = ""
        if llm:
            names = list(profs)
            for i in range(0, len(names), CHUNK):
                chunk = names[i:i + CHUNK]
                progress(f"{t.name}: asking the local model about {', '.join(chunk)}")
                user = json.dumps({
                    "table": t.name, "rows": len(t.df), "all_columns": names,
                    "classify_these": [_column_card(profs[c], roles.get(c)) for c in chunk]}, indent=1)
                try:
                    ans = llm.ask_json(SYSTEM, user, _annotation_schema(chunk), "column_annotations")
                except (ValueError, KeyError) as exc:  # unparseable reply: keep heuristics
                    progress(f"{t.name}: model reply unusable ({exc}); using heuristics")
                    continue
                description = description or ans.get("table_description", "").strip()
                for item in ans.get("columns", []):
                    if item.get("name") in chunk:
                        cols[item["name"]] = _merge(cols[item["name"]], profs[item["name"]], item)
        for name in roles:  # keys are always replaced by synthetic keys: nothing to decide
            cols[name].needs_review, cols[name].question = False, ""
        plans.append(TablePlan(name=t.name, file=t.file, format=t.fmt, description=description,
                               primary_key=pks[t.name], foreign_keys=fks[t.name],
                               columns=[cols[c] for c in t.df.columns]))
    return Plan(source=source, policy=policy, tables=plans)


def reclassify(llm: LocalLLM, table: str, col: ColumnPlan, profile: ColumnProfile, answer: str) -> dict:
    """Re-run one column with the data owner's answer to the model's question."""
    user = json.dumps({
        "table": table, "column": _column_card(profile, None),
        "your_previous_classification": {"semantic_type": col.semantic_type,
                                         "sensitivity": col.sensitivity},
        "your_question": col.question or "(none; the owner volunteered this)",
        "data_owner_answer": answer,
        "task": "Reclassify this column. Trust the data owner's answer over your own guess."}, indent=1)
    return llm.ask_json(SYSTEM, user, RECLASSIFY_SCHEMA, "reclassification")
