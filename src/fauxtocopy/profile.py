"""Private profiling: statistics, detectors and key discovery. Nothing here leaves the machine."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .ingest import Table
from .spec import SEMANTIC, ForeignKey

VALUE_PATTERNS = {
    "email": re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"),
    "ssn": re.compile(r"\d{3}-\d{2}-\d{4}"),
    "phone": re.compile(r"(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(\s*(x|ext\.?)\s*\d+)?"),
    "ip_address": re.compile(r"(\d{1,3}\.){3}\d{1,3}"),
    "url": re.compile(r"https?://\S+"),
    "identifier": re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"),
}

_PERSON = r"(patient|customer|client|employee|user|student|member|contact|person|owner|author|subject|participant|respondent|full)"
NAME_HINTS: list[tuple[re.Pattern, str]] = [(re.compile(p), s) for p, s in [
    (r"e_?mail", "email"),
    (r"ssn|social_sec", "ssn"),
    (r"phone|mobile|(^|_)tel(_|$)|(^|_)fax", "phone"),
    (r"first_?name|fname|given_?name|forename", "first_name"),
    (r"last_?name|lname|surname|family_?name", "last_name"),
    (rf"^name$|{_PERSON}_?name$", "person_name"),
    (r"clinician|physician|doctor|nurse|therapist|teacher|instructor|supervisor|manager|caseworker|attending|prescriber|(^|_)(pi|rep|agent|officer)(_|$)", "person_name"),
    (r"user_?name|login|handle$", "username"),
    (r"address|street", "street_address"),
    (r"(^|_)city|(^|_)town", "city"),
    (r"(^|_)state(_|$)|province", "state"),
    (r"zip|postal|postcode", "postal_code"),
    (r"country", "country"),
    (r"(^|_)dob(_|$)|birth", "date_of_birth"),
    (r"(^|_)lat(itude)?(_|$)", "latitude"),
    (r"(^|_)(lon|lng|long|longitude)(_|$)", "longitude"),
    (r"(^|_)ip(_|$)|ip_addr", "ip_address"),
    (r"gender|(^|_)sex(_|$)", "gender"),
    (r"race|ethnic", "race_ethnicity"),
    (r"(^|_)age(_|$)", "age"),
    (r"diagnos|icd|(^|_)cpt|procedure_code|(^|_)ndc", "medical_code"),
    (r"salary|income|wage|price|cost|amount|charge|balance|payment|revenue", "money"),
    (r"note|comment|remark|narrative|free_?text|message|description", "free_text"),
    (r"mrn|passport|licen[sc]e|national_id|insurance|policy_n|account_n", "national_id"),
    (r"(^|_)(id|uuid|guid|key)$|^id_", "identifier"),
    (r"company|employer|organi[sz]ation|hospital|clinic(_|$)|school", "organization"),
    (r"(^|_)job|occupation|(^|_)title$", "job_title"),
    (r"(^|_)url|website", "url"),
]]


_FIRST_NAMES: set[str] | None = None


def looks_like_names(text: pd.Series) -> float:
    """Share of values shaped like 'Firstname ... Lastname' with a known given name."""
    global _FIRST_NAMES
    if _FIRST_NAMES is None:
        from faker.providers.person.en_US import Provider
        _FIRST_NAMES = {n.lower() for n in list(Provider.first_names_female) + list(Provider.first_names_male)}
    parts = text.str.replace(r"^(Dr|Mr|Mrs|Ms|Prof)\.?\s+", "", regex=True).str.split()
    shaped = parts.map(lambda p: 2 <= len(p) <= 4 and all(w[:1].isupper() for w in p[:2]))
    known = parts.map(lambda p: bool(p) and (p[0].lower().strip(",") in _FIRST_NAMES
                                             or p[-1].lower() in _FIRST_NAMES))
    return float((shaped & known).mean())


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()).strip("_")


def mask_of(value: str) -> str:
    """Shape of a string: digits -> 9, upper -> A, lower -> a, anything else kept."""
    return "".join("9" if c.isdigit() else "A" if c.isupper() else "a" if c.islower() else c
                   for c in value)


@dataclass
class ColumnProfile:
    name: str
    logical: str
    n: int
    n_null: int
    n_unique: int
    samples: list[str] = field(default_factory=list)  # PRIVATE: shown to the local LLM only
    mean_len: float = 0.0
    value_hits: dict[str, float] = field(default_factory=dict)
    name_hint: str | None = None

    @property
    def unique_ratio(self) -> float:
        nonnull = self.n - self.n_null
        return self.n_unique / nonnull if nonnull else 0.0

    def guess(self, max_categories: int = 50) -> tuple[str, float, str]:
        """Heuristic (semantic type, confidence, reason)."""
        for sem, frac in sorted(self.value_hits.items(), key=lambda kv: -kv[1]):
            if frac >= (0.6 if sem == "person_name" else 0.8):
                return sem, 0.9, f"{frac:.0%} of values look like {sem}"
        if self.name_hint:
            sem = self.name_hint
            if sem == "date_of_birth" and self.logical not in ("date", "datetime"):
                sem = "age" if self.logical in ("integer", "float") else sem
            return sem, 0.7, "column name"
        if self.logical in ("date", "datetime"):
            return self.logical, 0.6, "parsed as a date"
        if self.logical == "boolean":
            return "boolean", 0.8, "boolean values"
        if self.logical in ("integer", "float"):
            if self.logical == "integer" and self.unique_ratio == 1.0 and self.n > 20:
                return "identifier", 0.5, "unique integer in every row"
            return "quantity", 0.5, "numeric"
        if self.mean_len > 60:
            return "free_text", 0.6, "long text"
        if self.n_unique <= max_categories:
            return "category", 0.5, "few distinct values"
        return "other", 0.3, "high-cardinality text of unknown meaning"


def profile_column(name: str, s: pd.Series, logical: str, n_samples: int = 6) -> ColumnProfile:
    nonnull = s.dropna()
    prof = ColumnProfile(name=name, logical=logical, n=len(s), n_null=int(s.isna().sum()),
                         n_unique=int(nonnull.nunique()))
    if nonnull.empty:
        return prof
    distinct = pd.Series(nonnull.unique())
    picked = distinct.sample(min(n_samples, len(distinct)), random_state=0)
    if logical in ("date", "datetime"):
        prof.samples = [str(v.date() if logical == "date" else v) for v in picked]
    else:
        prof.samples = [str(v)[:60] for v in picked]
    if logical == "string":
        text = nonnull.astype(str)
        prof.mean_len = float(text.str.len().mean())
        probe = text.sample(min(500, len(text)), random_state=0)
        for sem, pattern in VALUE_PATTERNS.items():
            frac = float(probe.str.fullmatch(pattern.pattern).mean())
            if frac >= 0.5:
                prof.value_hits[sem] = frac
        if 4 <= prof.mean_len <= 40:
            frac = looks_like_names(probe)
            if frac >= 0.5:
                prof.value_hits["person_name"] = frac
    norm = normalize(name)
    for pattern, sem in NAME_HINTS:
        if pattern.search(norm):
            prof.name_hint = sem
            break
    return prof


def profile_table(table: Table) -> dict[str, ColumnProfile]:
    return {c: profile_column(c, table.df[c], table.logical[c]) for c in table.df.columns}


def default_sensitivity(semantic: str) -> str:
    return SEMANTIC.get(semantic, SEMANTIC["other"])[0]


def _singular(name: str) -> str:
    n = normalize(name)
    return n[:-3] + "y" if n.endswith("ies") else n[:-1] if n.endswith("s") else n


def find_primary_key(table: Table, profiles: dict[str, ColumnProfile]) -> str | None:
    candidates = [p for p in profiles.values()
                  if p.n > 0 and p.n_null == 0 and p.n_unique == p.n
                  and p.logical in ("integer", "string") and p.mean_len <= 40]
    if not candidates:
        return None
    single = _singular(table.name)

    def score(p: ColumnProfile) -> int:
        norm = normalize(p.name)
        if norm in ("id", f"{single}_id", f"{single}id", f"{single}_key"):
            return 3
        if re.search(r"(^|_)(id|key|uuid|guid|code|number|no|num)$", norm):
            return 2
        return 1 if p.name == table.df.columns[0] and p.logical == "integer" else 0

    best = max(candidates, key=score)
    return best.name if score(best) > 0 else None


def find_foreign_keys(tables: list[Table], pks: dict[str, str | None]) -> dict[str, list[ForeignKey]]:
    """A column is a foreign key when its values sit inside another table's primary key
    and its name points at that table or key."""
    found: dict[str, list[ForeignKey]] = {t.name: [] for t in tables}
    for parent in tables:
        pk = pks.get(parent.name)
        if not pk:
            continue
        pk_values = set(parent.df[pk].dropna().tolist())
        pk_norm, parent_single = normalize(pk), _singular(parent.name)
        for child in tables:
            for col in child.df.columns:
                if child.name == parent.name and col == pk:
                    continue
                if child.logical[col] != parent.logical[pk]:
                    continue
                norm = normalize(col)
                named = (norm == pk_norm and pk_norm != "id") or parent_single in norm.split("_") \
                    or norm in (f"{parent_single}_id", f"{parent_single}id")
                if not named or (child.name == parent.name and norm == pk_norm):
                    continue
                values = child.df[col].dropna()
                if values.empty or not values.isin(pk_values).mean() >= 0.99:
                    continue
                if any(fk.column == col for fk in found[child.name]):
                    continue
                found[child.name].append(ForeignKey(column=col, ref_table=parent.name, ref_column=pk))
    return found
