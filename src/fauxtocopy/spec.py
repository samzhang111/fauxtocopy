"""Data models: the private plan (per-column decisions) and the shareable schema."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

Sensitivity = Literal["direct_identifier", "quasi_identifier", "sensitive", "benign", "drop"]
SENSITIVITIES: list[str] = ["direct_identifier", "quasi_identifier", "sensitive", "benign", "drop"]
# Higher rank = handled more conservatively.
RANK = {"benign": 0, "sensitive": 1, "quasi_identifier": 2, "direct_identifier": 3, "drop": 4}

# semantic type -> (default sensitivity, Faker provider or None)
SEMANTIC: dict[str, tuple[str, str | None]] = {
    "person_name": ("direct_identifier", "name"),
    "first_name": ("direct_identifier", "first_name"),
    "last_name": ("direct_identifier", "last_name"),
    "email": ("direct_identifier", "email"),
    "phone": ("direct_identifier", "phone_number"),
    "ssn": ("direct_identifier", "ssn"),
    "national_id": ("direct_identifier", None),
    "street_address": ("direct_identifier", "street_address"),
    "username": ("direct_identifier", "user_name"),
    "ip_address": ("direct_identifier", "ipv4"),
    "identifier": ("direct_identifier", None),
    "city": ("quasi_identifier", "city"),
    "state": ("quasi_identifier", "state_abbr"),
    "postal_code": ("quasi_identifier", "postcode"),
    "country": ("benign", "country"),
    "latitude": ("quasi_identifier", None),
    "longitude": ("quasi_identifier", None),
    "url": ("quasi_identifier", "url"),
    "organization": ("quasi_identifier", "company"),
    "job_title": ("quasi_identifier", "job"),
    "date_of_birth": ("quasi_identifier", None),
    "age": ("quasi_identifier", None),
    "gender": ("quasi_identifier", None),
    "race_ethnicity": ("sensitive", None),
    "medical_code": ("sensitive", None),
    "money": ("sensitive", None),
    "free_text": ("sensitive", None),
    "date": ("benign", None),
    "datetime": ("benign", None),
    "category": ("benign", None),
    "quantity": ("benign", None),
    "boolean": ("benign", None),
    "other": ("sensitive", None),
}
SEMANTIC_TYPES = list(SEMANTIC)


class Policy(BaseModel):
    """Disclosure-control settings applied when the shareable schema is built."""

    k_min: int = 10  # a value must occur at least this often to be named in the schema
    max_categories: int = 50
    correlations: bool = False  # export rank correlations between benign numeric columns
    strict: bool = False  # structure only: no distributions at all
    other_label: str = "__other__"


class ColumnPlan(BaseModel):
    name: str
    dtype: str
    semantic_type: str = "other"
    sensitivity: Sensitivity = "sensitive"
    description: str = ""
    description_by: Literal["model", "user"] = "model"
    confidence: float = 0.5
    decided_by: Literal["heuristic", "llm", "user"] = "heuristic"
    rationale: str = ""
    question: str = ""  # what the local LLM wants to ask the user about this column
    needs_review: bool = False


class ForeignKey(BaseModel):
    column: str
    ref_table: str
    ref_column: str


class TablePlan(BaseModel):
    name: str
    file: str
    format: str
    description: str = ""
    description_by: Literal["model", "user"] = "model"
    primary_key: str | None = None
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    columns: list[ColumnPlan]

    def column(self, name: str) -> ColumnPlan:
        return next(c for c in self.columns if c.name == name)


class Plan(BaseModel):
    """PRIVATE working file: the decisions made during `init`. Keep it next to the data."""

    fauxtocopy: str = "plan/1"
    source: str  # absolute path of the real data (never copied into the schema)
    policy: Policy = Field(default_factory=Policy)
    descriptions_reviewed: bool = False  # set once the owner has checked the model's wording
    tables: list[TablePlan]

    def table(self, name: str) -> TablePlan:
        return next(t for t in self.tables if t.name == name)


class ColumnSchema(BaseModel):
    name: str
    dtype: str
    semantic_type: str
    sensitivity: str
    description: str = ""
    null_rate: float = 0.0
    unique: bool = False
    format: str | None = None  # strftime format when dates are stored as text
    generator: dict[str, Any]


class TableSchema(BaseModel):
    name: str
    file: str
    format: str
    description: str = ""
    rows: int  # rounded
    primary_key: str | None = None
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    columns: list[ColumnSchema]
    withheld_columns: int = 0
    correlations: dict[str, Any] | None = None


class Schema(BaseModel):
    """SHAREABLE: everything the synthesizer (or a remote LLM) gets to see."""

    fauxtocopy: str = "schema/1"
    notes: list[str] = Field(default_factory=list)
    policy: Policy = Field(default_factory=Policy)
    tables: list[TableSchema]

    def table(self, name: str) -> TableSchema:
        return next(t for t in self.tables if t.name == name)


class _Dumper(yaml.SafeDumper):
    pass


def _str_representer(dumper: yaml.Dumper, data: str):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_Dumper.add_representer(str, _str_representer)


def dump_yaml(model: BaseModel, path: Path, header: str = "") -> None:
    text = yaml.dump(model.model_dump(exclude_none=True), Dumper=_Dumper, sort_keys=False,
                     allow_unicode=True, width=100)
    path.write_text((header + text) if header else text)


def load_plan(path: Path) -> Plan:
    return Plan.model_validate(yaml.safe_load(path.read_text()))


def load_schema(path: Path) -> Schema:
    return Schema.model_validate(yaml.safe_load(path.read_text()))
