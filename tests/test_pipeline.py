import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fauxtocopy.annotate import build_plan
from fauxtocopy.audit import audit, worst
from fauxtocopy.disclose import build_schema, scrub_description
from fauxtocopy.ingest import load_dataset, write_tables
from fauxtocopy.interview import run_interview
from fauxtocopy.llm import LocalLLM, RemoteEndpointError
from fauxtocopy.profile import profile_table
from fauxtocopy.render import to_markdown
from fauxtocopy.spec import Policy
from fauxtocopy.synth import synthesize
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    subprocess.run([sys.executable, str(ROOT / "examples" / "make_demo.py"), str(out)], check=True)
    return out


@pytest.fixture(scope="session")
def built(demo):
    tables = load_dataset(demo)
    plan = build_plan(tables, str(demo), llm=None, policy=Policy(correlations=True))
    for name in ("systolic_bp", "charge"):
        plan.table("visits").column(name).sensitivity = "benign"
    schema = build_schema(plan, tables)
    return tables, plan, schema, synthesize(schema, seed=1)


def test_types_and_keys(built):
    tables, plan, _, _ = built
    patients = next(t for t in tables if t.name == "patients")
    assert patients.logical["zip"] == "string"  # leading zeros survive
    assert patients.logical["dob"] == "date" and patients.formats["dob"] == "%m/%d/%Y"
    assert plan.table("patients").primary_key == "patient_id"
    assert [(f.column, f.ref_table) for f in plan.table("visits").foreign_keys] == [("patient_id", "patients")]


def test_heuristics_catch_identifiers(built):
    _, plan, _, _ = built
    p, v = plan.table("patients"), plan.table("visits")
    for col in ("full_name", "email", "ssn", "phone"):
        assert p.column(col).sensitivity == "direct_identifier"
    assert v.column("clinician").semantic_type == "person_name"  # found from the values


def test_schema_does_not_leak(built):
    tables, _, schema, _ = built
    text = yaml.safe_dump(schema.model_dump()) + to_markdown(schema)
    patients = next(t for t in tables if t.name == "patients").df
    visits = next(t for t in tables if t.name == "visits").df
    for col in ("full_name", "email", "ssn", "phone", "patient_id"):
        assert not any(v in text for v in patients[col].dropna().astype(str))
    assert not any(v in text for v in visits["clinician"].unique())
    assert "B20" not in text  # diagnosis held by 3 people
    assert "4750000" not in text.replace(",", "") and "4.75" not in text  # income outlier
    sex = schema.table("patients").columns[[c.name for c in schema.table("patients").columns].index("sex")]
    assert "X" not in sex.generator["values"] and sex.generator["other_weight"] > 0


def test_synthetic_layout_and_integrity(built, tmp_path):
    tables, _, schema, synthetic = built
    written = write_tables(synthetic, tmp_path)
    assert sorted(p.name for p in written) == ["patients.csv", "visits.csv"]
    back = {t.name: t for t in load_dataset(tmp_path)}
    real = {t.name: t for t in tables}
    for name in real:
        assert list(back[name].df.columns) == list(real[name].df.columns)
        assert back[name].logical == real[name].logical
        assert back[name].formats == real[name].formats
    p, v = back["patients"].df, back["visits"].df
    assert p["patient_id"].is_unique and v["visit_id"].is_unique
    assert v["patient_id"].isin(p["patient_id"]).all()
    assert p["email"].is_unique and p["ssn"].str.fullmatch(r"\d{3}-\d{2}-\d{4}").all()
    assert p["phone"].str.startswith("(802) ").all()
    assert v["charge"].corr(v["systolic_bp"], method="spearman") > 0.03  # copula kept the sign


def test_audit_passes_and_catches_a_planted_leak(built):
    tables, _, schema, synthetic = built
    assert worst(audit(schema, tables, synthetic)) != "fail"
    leaky = schema.model_copy(deep=True)
    col = next(c for c in leaky.table("visits").columns if c.name == "dx_code")
    col.generator["values"].append("B20")
    col.generator["weights"].append(0.001)
    assert worst(audit(leaky, tables, None)) == "fail"
    leaky = schema.model_copy(deep=True)
    real_name = next(t for t in tables if t.name == "patients").df["full_name"].iloc[0]
    leaky.table("patients").columns[1].description = f"Names such as {real_name}"
    assert worst(audit(leaky, tables, None)) == "fail"


def test_drop_and_strict(demo):
    tables = load_dataset(demo)
    plan = build_plan(tables, str(demo), llm=None, policy=Policy(strict=True))
    plan.table("patients").column("ssn").sensitivity = "drop"
    schema = build_schema(plan, tables)
    text = yaml.safe_dump(schema.model_dump())
    assert "ssn" not in text and schema.table("patients").withheld_columns == 1
    income = next(c for c in schema.table("patients").columns if c.name == "household_income")
    assert len(income.generator["knots"]) == 2
    assert worst(audit(schema, tables, synthesize(schema, rows=300))) != "fail"


def test_description_scrubbed():
    assert scrub_description("Holds emails like bob@x.org", {"bob@x.org"}, "email") == "email"
    assert scrub_description("An email address", {"bob@x.org"}, "email") == "An email address"


def test_remote_endpoint_refused():
    with pytest.raises(RemoteEndpointError):
        LocalLLM(base_url="http://8.8.8.8:11434/v1")
    LocalLLM(base_url="http://localhost:11434/v1")
    LocalLLM(base_url="http://127.0.0.1:1/v1")


def test_interview_applies_answers(demo):
    tables = load_dataset(demo)
    plan = build_plan(tables, str(demo), llm=None)
    profiles = {t.name: profile_table(t) for t in tables}
    pending = sum(c.needs_review for t in plan.tables for c in t.columns)
    assert pending > 0 and not plan.descriptions_reviewed
    replies = iter(["5"] + [""] * (pending - 1) + [
        "patients.zip=drop", "nonsense", "visits.charge: Billed amount in USD: gross = list price",
        "visits: One row per clinic visit", "patients.site: -", "nope.col: text", ""])
    run_interview(plan, profiles, None, Console(quiet=True), ask=lambda _: next(replies))
    assert not any(c.needs_review for t in plan.tables for c in t.columns)
    assert plan.table("patients").column("zip").sensitivity == "drop"
    assert sum(c.sensitivity == "drop" for t in plan.tables for c in t.columns) == 2
    charge = plan.table("visits").column("charge")
    assert charge.description == "Billed amount in USD: gross = list price"
    assert charge.description_by == "user" and charge.sensitivity == "sensitive"
    assert plan.table("visits").description == "One row per clinic visit"
    assert plan.table("patients").column("site").description == ""
    assert plan.descriptions_reviewed
    schema = build_schema(plan, tables)
    assert next(c for c in schema.table("visits").columns if c.name == "charge").description \
        == "Billed amount in USD: gross = list price"


def test_sqlite_roundtrip(demo, tmp_path):
    import sqlite3
    db = tmp_path / "src" / "clinic.db"
    db.parent.mkdir()
    with sqlite3.connect(db) as con:
        for t in load_dataset(demo):
            pd.read_csv(demo / t.file, dtype=str).to_sql(t.name, con, index=False)
    tables = load_dataset(db)
    schema = build_schema(build_plan(tables, str(db), llm=None), tables)
    out = write_tables(synthesize(schema, rows=500), tmp_path / "out")
    assert [p.name for p in out] == ["clinic.db"]
    assert {t.name for t in load_dataset(out[0])} == {"patients", "visits"}
