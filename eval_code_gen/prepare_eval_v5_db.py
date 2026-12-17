#!/usr/bin/env python3
"""Freeze the multi-hospital parquet snapshot into one duckdb file for v5.

    python3 eval_code_gen/prepare_eval_v5_db.py \
        --rates ~/Documents/claude/mrf_downloads/parquet/rates --out .cache/mrf_eval_v5.duckdb

The same file is both the v5 sampling universe and the eval runner's ``--db``: it has
the tables ``pt_healthcare/eval_runner.py`` already reads (``rows_ext``, ``combos``,
``code_hospital``, ``mrf_codes``) built the same way ``scripts/prepare_eval_mrf.py``
builds them from the UPMC CSV, so a v5 row id means the same row in the generator and
in the runner. v5 adds:

  snapshot_files   one row per parquet file read: name, bytes, sha256, rows
  hospitals        hospital, hospital_id(s), n_files, state, system, n_rows
  descriptions     every distinct description, lower-cased, any billing class (D2)

and three columns on ``rows_ext`` (``hospital_id``, ``state``, ``system``).

The rates directory is listed once, at the start, and only ``*.parquet`` files are read
(never ``*.tmp``), so a file the conversion session adds mid-build is not half-read; the
next build picks it up. Nothing is ever written to the rates directory.

``row_id`` is ``<hospital_id>:<row_id in its parquet file>``. The parquet ids are per
file (Fairview starts at 1, inside UPMC's 0..10.3M range), and the runner keys rows by
this string, so a bare number would point at two rows. Refuses to build when a file
repeats a row_id or two files share a hospital_id. Files that share a hospital *name*
(Fairview x2, UMMC x3, Duke x2) become one hospital, as they are to the runner.

The build streams from the parquet (no full copy), caps duckdb's memory, writes
``<out>.partial`` and renames it only on success, so a failed build never leaves a
usable-looking file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path
from typing import List

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATES = Path.home() / "Documents" / "claude" / "mrf_downloads" / "parquet" / "rates"

# scripts/prepare_eval_mrf.py's rows_ext, plus where each row came from
COLUMNS = """
    hospital_id || ':' || CAST(row_id AS VARCHAR)                        AS row_id,
    hospital_name                                                        AS hospital,
    payer_name                                                           AS payer,
    plan_name                                                            AS plan,
    setting,
    description,
    nullif(trim("CPT"), '')                                              AS cpt,
    nullif(trim("HCPCS"), '')                                            AS hcpcs,
    TRY_CAST("standard_charge|gross" AS DOUBLE)                          AS gross,
    TRY_CAST("standard_charge|discounted_cash" AS DOUBLE)                AS cash,
    TRY_CAST("standard_charge|negotiated_dollar" AS DOUBLE)              AS rate,
    nullif(trim("standard_charge|methodology"), '')                      AS methodology,
    hospital_id,
    state,
    system
"""


def list_snapshot(rates: Path) -> List[Path]:
    """The parquet files to read, in a fixed order. Partial files (*.tmp) are skipped."""
    return sorted(p for p in rates.glob("*.parquet") if p.is_file())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mrf_codes_sql() -> str:
    """pt_healthcare/mrf_codes.py's query, loaded by path (no package import)."""
    spec = importlib.util.spec_from_file_location("mrf_codes", ROOT / "pt_healthcare" / "mrf_codes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module.MRF_CODES_SQL


def build(rates: Path, out: Path, threads: int = 4, files: List[Path] = None,
          memory_limit: str = "3GB") -> dict:
    files = list(files) if files is not None else list_snapshot(rates)
    if not files:
        raise SystemExit(f"no *.parquet under {rates}")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")   # renamed only when the build succeeds
    if partial.exists():
        partial.unlink()

    con = duckdb.connect(str(partial))
    con.execute(f"PRAGMA threads={int(threads)}")
    con.execute(f"PRAGMA memory_limit='{memory_limit}'")
    con.execute(f"PRAGMA temp_directory='{out.parent / 'duckdb_tmp'}'")
    t0 = time.perf_counter()

    # per-file checks: the namespaced id is unique iff each file's ids are and no two
    # files carry the same hospital_id
    con.execute("CREATE TABLE snapshot_files (file VARCHAR, bytes BIGINT, sha256 VARCHAR, "
                "n_rows BIGINT, hospital_id VARCHAR)")
    for path in files:
        n, n_ids, n_hid, hid = con.execute(
            "SELECT count(*), count(DISTINCT row_id), count(DISTINCT hospital_id), any_value(hospital_id) "
            f"FROM read_parquet('{path}')").fetchone()
        if n != n_ids or n_hid != 1:
            raise SystemExit(f"{path.name}: {n:,} rows, {n_ids:,} distinct row_id, {n_hid} hospital_id")
        con.execute("INSERT INTO snapshot_files VALUES (?, ?, ?, ?, ?)",
                    [path.name, path.stat().st_size, sha256(path), n, hid])
    shared = con.execute("SELECT hospital_id, count(*) FROM snapshot_files "
                         "GROUP BY 1 HAVING count(*) > 1").fetchall()
    if shared:
        raise SystemExit(f"hospital_id shared by several files: {shared[:5]}")

    src = "read_parquet([" + ", ".join(f"'{p}'" for p in files) + "], union_by_name=true)"
    con.execute(f"CREATE VIEW rows_all AS SELECT {COLUMNS}, billing_class FROM {src}")

    # the runner prices facility rows only (scripts/prepare_eval_mrf.py)
    con.execute("CREATE TABLE rows_ext AS SELECT * EXCLUDE (billing_class) FROM rows_all "
                "WHERE billing_class = 'facility'")
    con.execute("""
        CREATE TABLE combos AS
        WITH scored AS (
            SELECT *,
                   row_number() OVER (
                       PARTITION BY cpt, hcpcs, hospital, payer, plan, setting, rate
                       ORDER BY (CASE WHEN gross       IS NOT NULL THEN 1 ELSE 0 END
                               + CASE WHEN cash        IS NOT NULL THEN 1 ELSE 0 END
                               + CASE WHEN methodology IS NOT NULL THEN 1 ELSE 0 END) DESC,
                                row_id
                   ) AS rn
            FROM rows_ext
            WHERE rate IS NOT NULL AND rate > 0
        ), kept AS (SELECT * FROM scored WHERE rn = 1)
        SELECT row_id, hospital, payer, plan, setting, rate, gross, cash, methodology,
               cpt AS code, 'CPT' AS family
        FROM kept WHERE cpt IS NOT NULL
        UNION ALL
        SELECT row_id, hospital, payer, plan, setting, rate, gross, cash, methodology,
               hcpcs AS code, 'HCPCS' AS family
        FROM kept WHERE hcpcs IS NOT NULL
    """)
    # every (code, hospital) pair anywhere in the file, any billing class, rate or not:
    # D1 absence is checked against this, never against the priced subset
    con.execute("""
        CREATE TABLE code_hospital AS
        SELECT DISTINCT cpt AS code, 'CPT' AS family, hospital FROM rows_all
        WHERE cpt IS NOT NULL AND hospital IS NOT NULL
        UNION
        SELECT DISTINCT hcpcs AS code, 'HCPCS' AS family, hospital FROM rows_all
        WHERE hcpcs IS NOT NULL AND hospital IS NOT NULL
    """)
    # The runner identifies a hospital by its name (ILIKE), so files that carry the same
    # hospital_name (Fairview Health Services x2, UMMC x3, Duke x2) are one hospital
    # here too; their ids are kept, and their rows stay apart by the namespaced row_id.
    con.execute("""CREATE TABLE hospitals AS
                   SELECT hospital, min(hospital_id) AS hospital_id,
                          string_agg(DISTINCT hospital_id, ';' ORDER BY hospital_id) AS hospital_ids,
                          count(DISTINCT hospital_id) AS n_files,
                          min(state) AS state, min(system) AS system, count(*) AS n_rows
                   FROM rows_all WHERE hospital IS NOT NULL GROUP BY hospital ORDER BY hospital""")
    # D2's corpus check reads every description in the file, any billing class
    con.execute("""CREATE TABLE descriptions AS SELECT DISTINCT lower(description) AS description
                   FROM rows_all WHERE description IS NOT NULL ORDER BY 1""")
    con.execute(f"CREATE TABLE mrf_codes AS {mrf_codes_sql()}")
    con.execute("DROP VIEW rows_all")
    con.execute("CREATE INDEX combos_code ON combos (code, family)")
    con.execute("CREATE INDEX coverage_code ON code_hospital (code, family)")

    summary = {
        "files": len(files),
        "rows_ext": con.execute("SELECT count(*) FROM rows_ext").fetchone()[0],
        "combos": con.execute("SELECT count(*) FROM combos").fetchone()[0],
        "hospitals": con.execute("SELECT count(*) FROM hospitals").fetchone()[0],
        "states": con.execute("SELECT count(DISTINCT state) FROM hospitals").fetchone()[0],
        "merged_names": con.execute("SELECT count(*) FROM hospitals WHERE n_files > 1").fetchone()[0],
        "secs": round(time.perf_counter() - t0, 1),
    }
    con.close()
    if out.exists():
        out.unlink()
    partial.rename(out)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rates", type=Path, default=DEFAULT_RATES)
    ap.add_argument("--out", type=Path, default=ROOT / ".cache" / "mrf_eval_v5.duckdb")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    summary = build(args.rates.expanduser(), args.out, args.threads)
    print(" ".join(f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in summary.items()))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
