"""Load real data into typed tables, and write synthetic tables back in the same layout."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

FILE_FORMATS = {".csv": "csv", ".tsv": "tsv", ".parquet": "parquet", ".xlsx": "xlsx", ".jsonl": "jsonl"}
SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}

DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%m/%d/%y", "%d-%m-%Y",
                "%d %b %Y", "%b %d, %Y", "%B %d, %Y"]
DATETIME_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ",
                    "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S.%f",
                    "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M %p"]

_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    file: str  # basename of the file it came from
    fmt: str  # csv | tsv | parquet | xlsx | jsonl | sqlite
    logical: dict[str, str] = field(default_factory=dict)  # column -> logical dtype
    formats: dict[str, str] = field(default_factory=dict)  # column -> strftime format


def _parse_dates(s: pd.Series) -> tuple[pd.Series, str, str] | None:
    nonnull = s.dropna()
    probe = nonnull.head(200)
    for logical, formats in (("date", DATE_FORMATS), ("datetime", DATETIME_FORMATS)):
        for fmt in formats:
            if pd.to_datetime(probe, format=fmt, errors="coerce").notna().all():
                parsed = pd.to_datetime(s, format=fmt, errors="coerce")
                if parsed.notna().sum() == len(nonnull):
                    return parsed, logical, fmt
    return None


def infer_text_column(s: pd.Series, numbers: bool = True) -> tuple[pd.Series, str, str | None]:
    """Type a column of strings. Returns (typed series, logical dtype, date format)."""
    s = s.astype("string")
    nonnull = s.dropna()
    if nonnull.empty:
        return s, "string", None
    if numbers:
        if nonnull.str.fullmatch(_INT.pattern).all():
            # leading zeros mean a code (zip, account number), not a quantity
            if not nonnull.str.fullmatch(r"[+-]?0\d+").any() and nonnull.str.len().max() <= 18:
                return pd.to_numeric(s).astype("Int64"), "integer", None
            return s, "string", None
        if nonnull.str.fullmatch(_FLOAT.pattern).all():
            return pd.to_numeric(s).astype("float64"), "float", None
    if nonnull.str.len().max() <= 40:
        hit = _parse_dates(s)
        if hit:
            return hit
    return s, "string", None


def _type_native(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Type a frame whose columns already carry storage types (parquet, sqlite, xlsx)."""
    out, logical, formats = {}, {}, {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            out[col], logical[col] = s.astype("boolean"), "boolean"
        elif pd.api.types.is_integer_dtype(s):
            out[col], logical[col] = s.astype("Int64"), "integer"
        elif pd.api.types.is_float_dtype(s):
            out[col], logical[col] = s.astype("float64"), "float"
        elif pd.api.types.is_datetime64_any_dtype(s):
            s = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            nn = s.dropna()
            is_date = bool(len(nn)) and bool((nn == nn.dt.normalize()).all())
            out[col], logical[col] = s, "date" if is_date else "datetime"
        else:
            typed, kind, fmt = infer_text_column(s.where(s.notna()).map(
                lambda v: v if v is None or v is pd.NA or isinstance(v, float) else str(v)),
                numbers=False)
            out[col], logical[col] = typed, kind
            if fmt:
                formats[col] = fmt
    return pd.DataFrame(out, index=df.index), logical, formats


def _type_text(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    out, logical, formats = {}, {}, {}
    for col in df.columns:
        out[col], logical[col], fmt = infer_text_column(df[col])
        if fmt:
            formats[col] = fmt
    return pd.DataFrame(out, index=df.index), logical, formats


def _load_file(path: Path) -> list[Table]:
    suffix = path.suffix.lower()
    if suffix in SQLITE_SUFFIXES:
        tables = []
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
            names = [r[0] for r in con.execute(
                "select name from sqlite_master where type='table' and name not like 'sqlite_%'")]
            for name in names:
                raw = pd.read_sql_query(f'select * from "{name}"', con)
                df, logical, formats = _type_native(raw)
                tables.append(Table(name, df, path.name, "sqlite", logical, formats))
        return tables
    fmt = FILE_FORMATS[suffix]
    if fmt in ("csv", "tsv"):
        raw = pd.read_csv(path, sep="\t" if fmt == "tsv" else ",", dtype=str)
        df, logical, formats = _type_text(raw)
    elif fmt == "parquet":
        df, logical, formats = _type_native(pd.read_parquet(path))
    elif fmt == "xlsx":
        df, logical, formats = _type_native(pd.read_excel(path))
    else:
        df, logical, formats = _type_native(pd.read_json(path, lines=True))
    return [Table(path.stem, df, path.name, fmt, logical, formats)]


def load_dataset(path: Path) -> list[Table]:
    """Load a file, a SQLite database, or every supported file in a directory."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir()
                       if p.suffix.lower() in FILE_FORMATS or p.suffix.lower() in SQLITE_SUFFIXES)
        if not files:
            raise ValueError(f"no supported data files in {path}")
    else:
        if path.suffix.lower() not in FILE_FORMATS and path.suffix.lower() not in SQLITE_SUFFIXES:
            raise ValueError(f"unsupported file type: {path.suffix}")
        files = [path]
    tables = [t for f in files for t in _load_file(f)]
    names = [t.name for t in tables]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate table names: {sorted(names)}")
    return tables


def _stringify_dates(df: pd.DataFrame, formats: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    for col, fmt in formats.items():
        if col in df and pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime(fmt).astype("string").where(df[col].notna())
    return df


def write_tables(tables: list[Table], outdir: Path) -> list[Path]:
    """Write tables using the same file names and formats as the source."""
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for t in tables:
        path = outdir / t.file
        df = _stringify_dates(t.df, t.formats)
        if t.fmt == "sqlite":
            fresh = path not in written
            if fresh and path.exists():
                path.unlink()
            for col in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S").where(df[col].notna())
            with sqlite3.connect(path) as con:
                df.to_sql(t.name, con, index=False, if_exists="replace")
        elif t.fmt in ("csv", "tsv"):
            df.to_csv(path, sep="\t" if t.fmt == "tsv" else ",", index=False)
        elif t.fmt == "parquet":
            df.to_parquet(path, index=False)
        elif t.fmt == "xlsx":
            df.to_excel(path, index=False)
        else:
            df.to_json(path, orient="records", lines=True, date_format="iso")
        if path not in written:
            written.append(path)
    return written
