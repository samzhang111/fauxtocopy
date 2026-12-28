"""Generate synthetic tables from the shareable schema alone. Never reads the real data."""
from __future__ import annotations

from functools import reduce

import numpy as np
import pandas as pd
from faker import Faker
from scipy.special import ndtr

from .ingest import Table
from .spec import ColumnSchema, Schema, TableSchema

DIGITS = np.array(list("0123456789"))
UPPER = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
LOWER = np.array(list("abcdefghijklmnopqrstuvwxyz"))
LOREM = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt "
         "ut labore et dolore magna aliqua enim ad minim veniam quis nostrud exercitation ullamco "
         "laboris nisi aliquip ex ea commodo consequat duis aute irure in reprehenderit voluptate "
         "velit esse cillum fugiat nulla pariatur excepteur sint occaecat cupidatat non proident").split()


def _order(schema: Schema) -> list[TableSchema]:
    done: list[str] = []
    remaining = {t.name: t for t in schema.tables}
    while remaining:
        ready = [t for t in remaining.values()
                 if all(fk.ref_table in done or fk.ref_table == t.name for fk in t.foreign_keys)]
        if not ready:
            raise ValueError(f"foreign keys form a cycle among {sorted(remaining)}")
        for t in ready:
            done.append(t.name)
            del remaining[t.name]
    return [schema.table(n) for n in done]


def _interp(u: np.ndarray, knots: np.ndarray) -> np.ndarray:
    return np.interp(u, np.linspace(0, 1, len(knots)), knots)


def parse_template(template: str) -> list[tuple[str, str]]:
    tokens, i = [], 0
    while i < len(template):
        ch = template[i]
        if ch == "\\" and i + 1 < len(template):
            tokens.append(("lit", template[i + 1]))
            i += 2
            continue
        tokens.append(("cls", ch) if ch in "9Aa" else ("lit", ch))
        i += 1
    return tokens


POOLS = {"9": DIGITS, "A": UPPER, "a": LOWER}


def _space(tokens: list[tuple[str, str]]) -> int:
    size = 1
    for kind, ch in tokens:
        if kind == "cls":
            size *= len(POOLS[ch])
    return size


def _widen(tokens: list[tuple[str, str]], need: int) -> list[tuple[str, str]]:
    """Too few distinct strings fit the shape: free up fixed letters and digits, right to left."""
    tokens = list(tokens)
    for i in range(len(tokens) - 1, -1, -1):
        if _space(tokens) >= need:
            break
        kind, ch = tokens[i]
        if kind == "lit" and ch.isalnum() and ch.isascii():
            tokens[i] = ("cls", "9" if ch.isdigit() else "A" if ch.isupper() else "a")
    if _space(tokens) < need:
        raise ValueError(f"a {len(tokens)}-character identifier cannot take {need} unique values; "
                         "generate fewer rows")
    return tokens


def _render(tokens: list[tuple[str, str]], n: int, rng: np.random.Generator,
            unique: bool = False) -> np.ndarray:
    if not tokens or not n:
        return np.full(n, "", dtype=object)
    space = _space(tokens)
    codes = None
    if unique and space < 2 ** 62:  # draw distinct numbers, then spell them in the shape
        if space <= 4 * n:
            codes = rng.permutation(space)[:n]
        else:
            codes = np.unique(rng.integers(0, space, int(n * 1.3) + 16))
            while len(codes) < n:
                codes = np.unique(np.concatenate([codes, rng.integers(0, space, n)]))
            codes = rng.permutation(codes)[:n]
    parts = []
    for kind, ch in reversed(tokens):
        if kind == "lit":
            parts.append(np.full(n, ch, dtype=object))
            continue
        pool = POOLS[ch]
        if codes is None:
            parts.append(pool[rng.integers(0, len(pool), n)].astype(object))
        else:
            parts.append(pool[codes % len(pool)].astype(object))
            codes = codes // len(pool)
    return reduce(lambda a, b: a + b, reversed(parts))


def _pattern(gen: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    weights = np.array(gen["weights"], dtype=float)
    choice = rng.choice(len(weights), n, p=weights / weights.sum())
    unique = bool(gen.get("unique"))
    out = np.empty(n, dtype=object)
    for i, template in enumerate(gen["templates"]):
        idx = np.flatnonzero(choice == i)
        tokens = parse_template(template)
        if unique:
            tokens = _widen(tokens, len(idx))
        out[idx] = _render(tokens, len(idx), rng, unique)
    if unique and pd.Series(out).duplicated().any():
        raise ValueError("identifier shapes overlap or are too long to guarantee unique values")
    return out


def _faker(gen: dict, n: int, fake: Faker) -> np.ndarray:
    make = getattr(fake, gen["provider"])
    values = [make() for _ in range(n)]
    if gen.get("unique"):
        seen: dict[str, int] = {}
        for i, v in enumerate(values):
            if v in seen:
                seen[v] += 1
                tag = str(seen[v])
                values[i] = v.replace("@", f"{tag}@", 1) if "@" in v else f"{v} {tag}"
            else:
                seen[v] = 0
    return np.array(values, dtype=object)


def _text(gen: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    lengths = _interp(rng.random(n), np.array(gen["length_knots"], dtype=float))
    words = np.array(LOREM, dtype=object)
    out = np.empty(n, dtype=object)
    for i, length in enumerate(lengths):
        k = max(1, int(length // 6))
        out[i] = " ".join(words[rng.integers(0, len(words), k)]).capitalize()[:max(1, int(length))]
    return out


def _column(col: ColumnSchema, n: int, u: np.ndarray, rng: np.random.Generator, fake: Faker,
            done: dict[str, pd.DataFrame]) -> pd.Series:
    gen = col.generator
    kind = gen["kind"]
    if kind == "sequence":
        return pd.Series(np.arange(gen.get("start", 1), gen.get("start", 1) + n), dtype="Int64")
    if kind == "numeric":
        x = _interp(u, np.array(gen["knots"], dtype=float))
        if gen.get("integer"):
            return pd.Series(np.round(x).astype("int64"), dtype="Int64")
        return pd.Series(np.round(x, gen.get("decimals", 2)), dtype="float64")
    if kind == "datetime":
        knots = np.array([pd.Timestamp(k).timestamp() for k in gen["knots"]])
        stamps = pd.Series(pd.to_datetime(np.floor(_interp(u, knots)), unit="s"))
        return stamps.dt.floor("D") if gen.get("date_only") else stamps
    if kind == "categorical":
        values = list(gen["values"])
        weights = list(gen["weights"])
        if gen.get("other_weight"):
            values.append(gen.get("other_label", "__other__"))
            weights.append(gen["other_weight"])
        cum = np.cumsum(weights) / np.sum(weights)
        idx = np.minimum(np.searchsorted(cum, u, side="right"), len(values) - 1)
        picked = pd.Series(np.array(values, dtype=object)[idx])
        if col.dtype == "integer" and not gen.get("other_weight"):
            return picked.astype("Int64")
        if col.dtype == "boolean":
            return picked.astype("boolean")
        return picked.astype("string") if col.dtype == "string" else picked
    if kind == "pattern":
        out = pd.Series(_pattern(gen, n, rng), dtype="string")
        if gen.get("cast") == "integer":
            return pd.to_numeric(out, errors="coerce").astype("Int64")
        if gen.get("cast") == "float":
            return pd.to_numeric(out, errors="coerce").astype("float64")
        return out
    if kind == "faker":
        return pd.Series(_faker(gen, n, fake), dtype="string")
    if kind == "text":
        return pd.Series(_text(gen, n, rng), dtype="string")
    if kind == "foreign_key":
        keys = done[gen["table"]][gen["column"]].dropna().to_numpy()
        if not len(keys):
            raise ValueError(f"{col.name}: parent {gen['table']}.{gen['column']} has no keys")
        weights = None
        if gen.get("fanout_knots"):
            w = _interp(rng.random(len(keys)), np.array(gen["fanout_knots"], dtype=float)) + 1e-9
            weights = w / w.sum()
        picked = pd.Series(rng.choice(keys, n, p=weights))
        return picked.astype("Int64") if col.dtype == "integer" else picked.astype("string")
    raise ValueError(f"{col.name}: unknown generator kind {kind!r}")


def _uniforms(table: TableSchema, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Independent uniforms per column, or correlated ones through a Gaussian copula."""
    u = {c.name: rng.random(n) for c in table.columns}
    corr = table.correlations
    if corr:
        names = [c for c in corr["columns"] if c in u]
        if len(names) >= 2:
            index = [corr["columns"].index(c) for c in names]
            spearman = np.array(corr["matrix"], dtype=float)[np.ix_(index, index)]
            pearson = 2 * np.sin(np.pi * spearman / 6)
            np.fill_diagonal(pearson, 1.0)
            vals, vecs = np.linalg.eigh(pearson)  # rounding can break positive-definiteness
            fixed = (vecs * np.clip(vals, 1e-6, None)) @ vecs.T
            scale = np.sqrt(np.diag(fixed))
            z = rng.multivariate_normal(np.zeros(len(names)), fixed / np.outer(scale, scale), n,
                                        method="eigh")
            for i, name in enumerate(names):
                u[name] = ndtr(z[:, i])
    return u


def synthesize(schema: Schema, rows: int | None = None, scale: float = 1.0, seed: int = 0) -> list[Table]:
    """`rows` sets the size of the largest table; the others keep their proportions."""
    largest = max(t.rows for t in schema.tables) or 1
    if rows is not None:
        scale = rows / largest
    rng = np.random.default_rng(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    done: dict[str, pd.DataFrame] = {}
    out: dict[str, Table] = {}
    for table in _order(schema):
        n = max(1, int(round(table.rows * scale)))
        u = _uniforms(table, n, rng)
        data: dict[str, pd.Series] = {}
        deferred = []
        for col in table.columns:
            gen = col.generator
            if gen["kind"] == "foreign_key" and gen["table"] == table.name:
                deferred.append(col)  # self-reference: needs this table's own keys first
                continue
            data[col.name] = _column(col, n, u[col.name], rng, fake, done)
        for col in deferred:
            data[col.name] = _column(col, n, u[col.name], rng, fake,
                                     {**done, table.name: pd.DataFrame(data)})
        df = pd.DataFrame({c.name: data[c.name].reset_index(drop=True) for c in table.columns})
        for col in table.columns:
            if col.null_rate > 0 and col.name != table.primary_key:
                df.loc[rng.random(n) < col.null_rate, col.name] = pd.NA
        done[table.name] = df
        out[table.name] = Table(
            name=table.name, df=df, file=table.file, fmt=table.format,
            logical={c.name: c.dtype for c in table.columns},
            formats={c.name: c.format for c in table.columns if c.format})
    return [out[t.name] for t in schema.tables]
