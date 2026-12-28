# fauxtocopy

Make a **shareable schema** and a **synthetic stand-in** for a dataset that must not leave
your machine, so a hosted LLM can write analysis code for data it never sees. A local LLM
does the reading; nothing is sent off-box.

```
real data ──profile──▶ local LLM first pass ──interview you──▶ plan (private)
                                                                 │
                    disclosure controls (k-suppression, clipping, rounding)
                                                                 ▼
                                      schema.yaml / schema.md (shareable)
                                                                 │  no access to real data
                                                                 ▼
                              synthetic files, same names / columns / formats
                                                                 │
                                         leak audit against the real data
```

## Quick start

```bash
uv sync
scripts/local-llm.sh install      # once: user-space Ollama, no root
scripts/local-llm.sh start        # loopback only
scripts/local-llm.sh pull         # once: gemma4:31b-it-qat, ~19 GB
uv run fauxtocopy doctor

uv run python examples/make_demo.py examples/demo      # a fake "private" dataset
uv run fauxtocopy run examples/demo -o out             # init + schema + synth + audit
```

Step by step:

| command | reads | writes |
|---|---|---|
| `fauxtocopy init DATA` | real data, local LLM, your answers | `NAME.plan.yaml` (private) |
| `fauxtocopy review PLAN` | reopen the interview for flagged columns | plan |
| `fauxtocopy schema PLAN` | plan + real data | `NAME.schema.yaml`, `NAME.schema.md` (shareable) |
| `fauxtocopy synth SCHEMA -o DIR [-n ROWS]` | **schema only** | synthetic files |
| `fauxtocopy audit SCHEMA --source DATA [--synthetic DIR]` | everything | pass / warn / fail table |

`DATA` is a CSV/TSV/Parquet/XLSX/JSONL file, a SQLite database, or a directory of files
(each file is a table; primary and foreign keys are detected and kept consistent).

## The interview

`init` shows the model's first pass, then asks only about columns where the model had a
question, was unsure, or disagreed with the pattern detectors. For each one press Enter to
accept, pick a level, or just answer in words ("that's the referring clinic, about 40 of
them") and the model reclassifies. 

The interview ends with a last look at every description the model wrote, since those go
into the shared schema word for word. Rewrite one with `table.column: new text` (or
`table: new text`), remove it with `table.column: -`, change a level with
`table.column=level`, and press Enter to approve the rest.

With `-y` or no terminal, open questions stay flagged in the plan, anything proposed as
`benign` is raised to `sensitive`, and `schema` warns that the descriptions were never
approved until you run `fauxtocopy review`.

| level | what the schema says | what the synthetic data holds |
|---|---|---|
| `direct_identifier` | shape (`999-99-9999`) or kind ("fake name") only | fake values |
| `quasi_identifier` | 5 rounded quantiles, tails clipped at 5/95%; values named only at ≥ 2k occurrences; dates to month (birth dates to year) | draws from that |
| `sensitive` | same, values named at ≥ k occurrences | draws from that |
| `benign` | 11 quantiles clipped at 1/99%, dates to day; values at ≥ k | draws from that |
| `drop` | nothing, not even the column name | nothing |

`k` defaults to 10 (`--k-min`). `--strict` removes all ranges and frequencies.
`--correlations` adds rank correlations (rounded to 0.1) between benign numeric columns;
otherwise columns are generated independently. Keys are always replaced by synthetic keys.

## What is and is not promised

- The schema is the **only** thing synthesis reads, so the synthetic data cannot reveal more
  than the schema does. Read the schema before sharing it; it is short on purpose.
- The model's free-text descriptions are scrubbed if they quote a real value, and the audit
  re-checks the finished schema for rare categories, quoted values, exposed extremes and
  reproduced rows.
- These are heuristic disclosure controls, **not differential privacy**. Small tables
  (a few dozen rows), column *names* that are themselves revealing, and what you type into
  the interview (it can end up in a description) are yours to watch.
- Not handled yet: composite keys, nested JSON, free-text generation (text columns become
  lorem ipsum of similar length), cross-table correlations.

## Local LLM

Any OpenAI-compatible server on a loopback address works (`--base-url`, `--model`, or
`FAUXTOCOPY_BASE_URL` / `FAUXTOCOPY_MODEL`). Non-loopback endpoints are refused unless you
pass `--allow-remote`. Every prompt and reply is logged to `.fauxtocopy/llm_log.jsonl`
beside the plan (mode 600; it contains raw sample values).

Defaults were chosen for a single 24 GB GPU: `gemma4:31b-it-qat` at 16k context fits
entirely in VRAM (~21 GB). Hidden reasoning is off (`--think` turns it on; about 3x slower,
no visible gain on the demo). On smaller cards try `FAUXTOCOPY_MODEL=gemma4:12b-it-qat`.
`--no-llm` falls back to column-name and value-pattern heuristics.

## Tests

```bash
uv run pytest
```
