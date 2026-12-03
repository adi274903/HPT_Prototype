#!/usr/bin/env python3
"""Build the v3 answer key: an expected value for every one of the seven steps.

Input  : eval_dataset/pt_eval_v3.jsonl, pt_eval_v3_meta.jsonl, .cache/mrf_eval.duckdb
Output : eval_dataset/pt_eval_v3_targets.jsonl, eval_dataset/eval_combined_v3.csv

The row-key rule is the point of the whole rewrite (spec Change 3):

  step06_row_ids_pipeline    CPT column only, code IN acceptable_cpt, hospital contains,
                             payer contains, NO plan and NO setting filter — this is what
                             the pipeline's own SQL returns, so a mismatch is a pipeline bug
  step06_row_ids_plan_scoped the same plus the stated plan; this is v2's answer key

`sql_answer()` below is the single implementation of that query. The generator and the
test both call it, so "the key is what the pipeline returns" is checked, not asserted.

    python3 eval_code_gen/build_targets_v3.py --db .cache/mrf_eval.duckdb
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import duckdb

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import codes_v3  # noqa: E402
from aliases import PAYER_ALIASES  # noqa: E402
from categories import CATEGORIES, load_catalog  # noqa: E402

ROW_CAP = 50
CODE_RX = re.compile(r"\b\d{5}\b")
BEHAVIOR = {"answer": "answer", "clarify": "clarify", "abstain": "abstain"}
FAILURE_MODE = {
    "A0": "code_only",
    "A1": "single_hospital_single_plan",
    "A2": "persona_register",
    "A3": "profile_framing",
    "B2": "payer_alias",
    "B3": "descriptor_register",
    "B4": "hospital_alias",
    "C1": "cheapest_of_two_hospitals",
    "C2": "cheapest_of_two_plans",
    "D1": "code_absent_at_hospital",
    "D2": "service_does_not_exist",
}


# ── the one answer query ────────────────────────────────────────────────────
def ensure_cpt_table(con: duckdb.DuckDBPyConnection, codes: Iterable[str]) -> None:
    """A CPT-only slice of the file, so key building and scoring stay fast."""
    con.execute(
        """CREATE OR REPLACE TABLE eval_cpt_rows AS
           SELECT row_id, hospital, payer, plan, setting, cpt, gross, cash, rate, methodology
           FROM rows_ext WHERE cpt IN (SELECT UNNEST(?))""",
        [sorted(set(codes))],
    )


def sql_answer(con: duckdb.DuckDBPyConnection, codes: Sequence[str],
               hospital: Optional[str], payer: Optional[str],
               plan: Optional[str] = None,
               cap: int = ROW_CAP) -> List[str]:
    """Rows the pipeline returns: CPT IN codes, hospital/payer contains, no setting.

    A plan, when given, is the stricter *plan-scoped* variant (`=`, not contains).
    """
    if not codes or not hospital:
        return []
    where = ["cpt IN (SELECT UNNEST(?))",
             "hospital ILIKE ?",
             "rate IS NOT NULL"]
    params: List[Any] = [list(codes), f"%{hospital}%"]
    if payer:
        where.append("payer ILIKE ?")
        params.append(f"%{payer}%")
    if plan:
        where.append("plan = ?")
        params.append(plan)
    sql = (f"SELECT DISTINCT row_id FROM eval_cpt_rows WHERE {' AND '.join(where)} "
           f"ORDER BY row_id LIMIT {int(cap)}")
    return sorted({r[0] for r in con.execute(sql, params).fetchall()})


def row_values(con: duckdb.DuckDBPyConnection, row_ids: Sequence[str]) -> List[Dict[str, Any]]:
    if not row_ids:
        return []
    return con.execute(
        "SELECT row_id, gross, cash, rate, methodology, plan, setting, hospital "
        "FROM eval_cpt_rows WHERE row_id IN (SELECT UNNEST(?))",
        [list(row_ids)],
    ).fetchdf().to_dict("records")


def build_keys(con: duckdb.DuckDBPyConnection, codes: Sequence[str],
               hospital: Optional[str], payer: Optional[str],
               plan: Optional[str]) -> Dict[str, Any]:
    """Both row keys for one (code set, hospital, payer, plan).

    When the pool is bigger than the cap, no key is written: a truncated set is not
    an answer key, and B1's withheld-field cases legitimately produce such a pool.
    """
    empty = {"pipeline": [], "scoped": [], "scorable": False, "note": "no_inputs"}
    if not codes or not hospital:
        return empty
    total = len(sql_answer(con, codes, hospital, payer, cap=100000))
    pipeline = sql_answer(con, codes, hospital, payer)
    if total > len(pipeline):
        return {"pipeline": [], "scoped": [], "scorable": False,
                "note": f"ambiguous_pool:{total}"}
    scoped = sql_answer(con, codes, hospital, payer, plan) if plan else list(pipeline)
    return {"pipeline": pipeline, "scoped": sorted(set(scoped) & set(pipeline)),
            "scorable": True, "note": ""}



# ── entity spans (step 01) ──────────────────────────────────────────────────
def find_spans(query: str, needle: str) -> List[List[int]]:
    out, start = [], 0
    low_q, low_n = query.lower(), needle.lower()
    while True:
        i = low_q.find(low_n, start)
        if i < 0:
            return out
        out.append([i, i + len(needle)])
        start = i + 1


def medical(entity_text: str, code: Optional[str], kind: str) -> Dict[str, Any]:
    return {"text": entity_text, "canonical": code, "kind": kind}


def step01(query: str, pivot: Optional[str], hospitals: Sequence[str],
           payer: Optional[str], alts: Sequence[str]) -> Dict[str, Any]:
    catalog = load_catalog()["CPT"]
    medical_hits: List[Dict[str, Any]] = []

    if pivot:
        for span in find_spans(query, pivot):
            medical_hits.append({**medical(pivot, pivot, "cpt_code"), "span": span})
        lay = codes_v3.CPT_LAY.get(pivot, "")
        if lay and lay.lower() in query.lower():
            medical_hits.append({**medical(lay, pivot, "code_specific_phrase"),
                                 "span": find_spans(query, lay)[0]})
        desc = catalog.get(pivot)
        if desc:
            head = desc.split(",")[0].strip().lower()
            if head and head in query.lower():
                medical_hits.append({**medical(head, pivot, "descriptor_head"),
                                     "span": find_spans(query, head)[0]})

    hospital_hits = []
    for name in hospitals:
        for span in find_spans(query, name):
            hospital_hits.append({"text": name, "canonical": name, "span": span})
    for alt in alts:
        if alt.lower() != (payer or "").lower():
            for span in find_spans(query, alt):
                hospital_hits  # aliases are payer-side; keep hospital list canonical

    insurer_hits = []
    for name in ([payer] if payer else []) + list(PAYER_ALIASES.get(payer, [])[:3]):
        for span in find_spans(query, name):
            insurer_hits.append({"text": name, "canonical": payer, "span": span})

    return {"medical": medical_hits, "hospital": hospital_hits,
            "insurer": insurer_hits, "medication": []}


# ── step 07 ─────────────────────────────────────────────────────────────────
def money(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else round(v, 2)


def step07(rows: List[Dict[str, Any]], subtype: str,
           hospitals: Sequence[str]) -> Dict[str, Any]:
    rates = [r["rate"] for r in rows if r["rate"] is not None]
    gross = [r["gross"] for r in rows if r["gross"] is not None]
    cash = [r["cash"] for r in rows if r["cash"] is not None]
    out: Dict[str, Any] = {
        "n_rows": len(rows),
        # the mail names these three outright; they are a single number only when the
        # rows agree, which is the normal case (one plan, one code)
        "gross": money(gross[0]) if len(set(gross)) == 1 and gross else None,
        "negotiated": money(rates[0]) if len(set(rates)) == 1 and rates else None,
        "cash": money(cash[0]) if len(set(cash)) == 1 and cash else None,
        "min": money(min(rates)) if rates else None,
        "max": money(max(rates)) if rates else None,
        "negotiated_min": money(min(rates)) if rates else None,
        "negotiated_max": money(max(rates)) if rates else None,
        "negotiated_median": money(statistics.median(rates)) if rates else None,
        "gross_min": money(min(gross)) if gross else None,
        "gross_max": money(max(gross)) if gross else None,
        "cash_min": money(min(cash)) if cash else None,
        "cash_max": money(max(cash)) if cash else None,
    }
    if subtype == "C1" and len(hospitals) == 2:
        per = {}
        for hospital in hospitals:
            got = [r["rate"] for r in rows if r["hospital"] == hospital and r["rate"] is not None]
            per[hospital] = money(min(got)) if got else None
        usable = {h: v for h, v in per.items() if v is not None}
        if len(usable) == 2:
            cheap, pricey = sorted(usable.items(), key=lambda kv: kv[1])
            out.update({"cheaper_hospital": cheap[0], "cheaper_rate": cheap[1],
                        "pricier_hospital": pricey[0], "pricier_rate": pricey[1],
                        "difference": money(pricey[1] - cheap[1])})
    return out


# ── main ────────────────────────────────────────────────────────────────────
def load(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=".cache/mrf_eval.duckdb")
    ap.add_argument("--dir", default="eval_dataset")
    args = ap.parse_args()

    base = Path(args.dir)
    cases = load(base / "pt_eval_v3.jsonl")
    meta = {m["eval_id"]: m for m in load(base / "pt_eval_v3_meta.jsonl")}
    con = duckdb.connect(args.db, read_only=False)

    all_codes = sorted({c for cat in CATEGORIES.values() for c in cat.codes
                        if c in codes_v3.CPT_LAY})
    ensure_cpt_table(con, all_codes)

    targets: List[Dict[str, Any]] = []
    combined: List[Dict[str, Any]] = []
    problems: List[str] = []

    for case in cases:
        m = meta[case["eval_id"]]
        subtype = m["subtype"]
        pivot = m.get("pivot_code")
        accept = list(m.get("acceptable_cpt") or (codes_v3.acceptable(pivot) if pivot else ()))
        behavior = m.get("expected_behavior", "answer")
        hospitals = case["ground_truth_hospital_name"]
        hospitals = hospitals if isinstance(hospitals, list) else ([hospitals] if hospitals else [])
        payer = case["ground_truth_insurance_provider"]
        plan = m.get("plan")
        alias = m.get("alias_used")

        scored = behavior == "answer" and bool(pivot)
        codes_for_rows = accept if scored else []

        keys = build_keys(con, codes_for_rows, hospitals[0] if hospitals else None, payer, plan)
        if subtype == "C1" and len(hospitals) == 2:
            other = build_keys(con, codes_for_rows, hospitals[1], payer, plan)
            keys = {
                "pipeline": sorted(set(keys["pipeline"]) | set(other["pipeline"])),
                "scoped": sorted(set(keys["scoped"]) | set(other["scoped"])),
                "scorable": keys["scorable"] and other["scorable"],
                "note": keys["note"] or other["note"],
            }
        pipeline_ids, scoped_ids = keys["pipeline"], keys["scoped"]

        stored = case["ground_truth_row_ids"]
        if keys["scorable"] and stored != scoped_ids:
            problems.append(f"{case['eval_id']}: stored rows {len(stored)} != plan-scoped {len(scoped_ids)}")

        rows = row_values(con, pipeline_ids)
        target = {
            "eval_id": case["eval_id"],
            "subtype": subtype,
            "set_id": m["set_id"],
            "category": m["category"],
            "ground_truth_cpt": pivot,
            "acceptable_cpt": accept,
            "code_mention": m.get("code_mention", "none"),
            "expected_behavior": behavior,
            "hospital": hospitals,
            "payer": payer,
            "plan": plan,
            "step01_entities": step01(case["eval_query"], pivot, hospitals, payer,
                                      [alias] if alias else []),
            "step02_relevant_cpt": accept,
            "step04_expected_cpt_list": accept if scored else [],
            "step05_expected_valid_cpt": accept if scored else [],
            "step06_row_ids_pipeline": pipeline_ids,
            "step06_row_ids_plan_scoped": scoped_ids,
            "row_key_scorable": keys["scorable"],
            "row_key_note": keys["note"],
            "n_rows_cpt_in_hcpcs_column": m.get("n_rows_cpt_in_hcpcs_column", 0),
            "step07_expected_values": step07(rows, subtype, hospitals),
        }
        if behavior == "clarify":
            target["missing_slot"] = m.get("withheld_field")
        targets.append(target)

        fields = ["medical"] + [f for f in ("hospital", "insurer", "plan")
                               if f != (m.get("withheld_field") if behavior == "clarify" else None)]
        combined.append({
            "eval_id": case["eval_id"],
            "query": case["eval_query"],
            "ground_truth_cpt_code": pivot or "",
            "acceptable_cpt": ";".join(accept),
            "sub_type": subtype,
            "eval_set": m["set_id"],
            "failure_mode": FAILURE_MODE.get(subtype, "single_hospital_single_plan"),
            "fields_used": ";".join(fields),
            "code_mention": m.get("code_mention", "none"),
            "expected_behavior": behavior,
        })

    with (base / "pt_eval_v3_targets.jsonl").open("w", encoding="utf-8") as fh:
        for t in targets:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    cols = ["eval_id", "query", "ground_truth_cpt_code", "acceptable_cpt", "sub_type",
            "eval_set", "failure_mode", "fields_used", "code_mention", "expected_behavior"]
    with (base / "eval_combined_v3.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(combined)

    print(f"targets: {len(targets)} | combined csv: {len(combined)} rows, {len(cols)} cols")
    if problems:
        for p in problems[:10]:
            print("MISMATCH:", p)
        print(f"{len(problems)} stored-row mismatches")
    else:
        print("stored row keys match the plan-scoped SQL for every case")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
