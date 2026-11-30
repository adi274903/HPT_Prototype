"""Flatten the 600-case HPT eval set (jsonl trio) into one CSV.

Reads  : eval_dataset/pt_eval_v2.jsonl / _targets.jsonl / _meta.jsonl
Writes : eval_dataset/pt_eval_v2.csv

List-valued fields are joined with ';' (no field value contains a ';').
Nothing in the source jsonl files is modified.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval_dataset"
OUT = EVAL / "pt_eval_v2.csv"

COLUMNS = [
    "eval_id",
    "subtype",
    "set_id",
    "category",
    "eval_query",
    "ground_truth_codes",
    "ground_truth_code_MRF",
    "ground_truth_row_ids",
    "ground_truth_hospital_name",
    "ground_truth_insurance_provider",
    "intent",
    "pivot_code",
    "n_rows_total",
    "plan",
    "setting",
    "rate",
    "cash",
    "withheld_field",
    "persona_label",
    "alias_used",
    "abstention",
    # C1-only comparison key (blank on the other nine subtypes)
    "cheapest",
    "cheapest_rate",
    "priciest",
    "priciest_rate",
    "difference",
    "n_hospitals",
    "ranking",
]
LIST_FIELDS = {
    "ground_truth_codes",
    "ground_truth_code_MRF",
    "ground_truth_row_ids",
}


def load(name: str) -> list[dict]:
    with open(EVAL / name, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    main_rows = load("pt_eval_v2.jsonl")
    targets = {r["eval_id"]: r for r in load("pt_eval_v2_targets.jsonl")}
    meta = {r["eval_id"]: r for r in load("pt_eval_v2_meta.jsonl")}

    assert len(main_rows) == 600, len(main_rows)
    assert set(targets) == {r["eval_id"] for r in main_rows}
    assert set(meta) == set(targets)

    out_rows = []
    for case in main_rows:
        cid = case["eval_id"]
        row = {**case, **{k: v for k, v in meta[cid].items() if k != "eval_id"}, "intent": targets[cid].get("intent")}
        for key in LIST_FIELDS:
            vals = row.get(key) or []
            row[key] = ";".join(str(v) for v in vals)
        # ranking is a list of {hospital, min_rate} dicts -> "Upmc Altoona=21.05; Upmc Hamot=50.63"
        row["ranking"] = ";".join(
            f"{d['hospital']}={d['min_rate']}" for d in (row.get("ranking") or [])
        )
        out_rows.append({col: ("" if row.get(col) is None else row.get(col)) for col in COLUMNS})

    # utf-8-sig: the queries contain em-dashes (—), and Excel mojibakes plain UTF-8 without
    # the BOM. pandas: pd.read_csv(path, encoding="utf-8-sig").
    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(out_rows)

    non_ascii = sum(
        1 for r in out_rows for v in r.values() if isinstance(v, str) and not v.isascii()
    )
    print(f"wrote {OUT}  rows={len(out_rows)}  cols={len(COLUMNS)}  non-ascii cells={non_ascii}")
    print("subtype counts:", {s: sum(r["subtype"] == s for r in out_rows) for s in sorted({r["subtype"] for r in out_rows})})


if __name__ == "__main__":
    main()
