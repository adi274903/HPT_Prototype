#!/usr/bin/env python3
"""Print the v3 counts the spec asks for: per subtype cases, stated vs described,
expected_behavior split, and skips with reasons.

    python3 eval_code_gen/report_v3_counts.py | tee eval_dataset/v3_counts.txt
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval_dataset"
sys.path.insert(0, str(ROOT / "eval_code_gen"))

import codes_v3  # noqa: E402

SUBTYPES = ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "D1", "D2")


def load(name):
    with (DATA / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    cases = load("pt_eval_v3.jsonl")
    meta = {m["eval_id"]: m for m in load("pt_eval_v3_meta.jsonl")}
    targets = {t["eval_id"]: t for t in load("pt_eval_v3_targets.jsonl")}

    print(f"v3 cases: {len(cases)}  (v2 was 600, incl. 86 HCPCS/INSULIN cases)")
    print(f"codes covered: {len({m.get('pivot_code') for m in meta.values() if m.get('pivot_code')})}"
          f" of {len(codes_v3.CPT_LAY)} curated CPT codes")
    print()
    header = (f"{'subtype':7s} {'cases':>5s} {'stated':>6s} {'described':>9s} {'none':>4s} "
              f"{'answer':>6s} {'clarify':>7s} {'abstain':>7s} {'keyed':>5s}")
    print(header)
    print("-" * len(header))

    totals = Counter()
    for subtype in SUBTYPES:
        ids = [eid for eid, m in meta.items() if m["subtype"] == subtype]
        mention = Counter(meta[i].get("code_mention", "none") for i in ids)
        behavior = Counter(targets[i]["expected_behavior"] for i in ids)
        keyed = sum(1 for i in ids if targets[i]["row_key_scorable"])
        print(f"{subtype:7s} {len(ids):5d} {mention['stated']:6d} {mention['described']:9d} "
              f"{mention['none']:4d} {behavior['answer']:6d} {behavior['clarify']:7d} "
              f"{behavior['abstain']:7d} {keyed:5d}")
        for key in ("answer", "clarify", "abstain"):
            totals[key] += behavior[key]
        totals["cases"] += len(ids)
        totals["stated"] += mention["stated"]
        totals["described"] += mention["described"]
    print("-" * len(header))
    print(f"{'total':7s} {totals['cases']:5d} {totals['stated']:6d} {totals['described']:9d} "
          f"{totals['cases'] - totals['stated'] - totals['described']:4d} "
          f"{totals['answer']:6d} {totals['clarify']:7d} {totals['abstain']:7d}")

    print("\nrow keys")
    unkeyed = [i for i, t in targets.items() if not t["row_key_scorable"]]
    print(f"  scorable: {len(targets) - len(unkeyed)}   not scorable: {len(unkeyed)}")
    for note, count in Counter(targets[i]["row_key_note"] for i in unkeyed).most_common():
        print(f"    {note or 'none':26s} {count}")
    sizes = [len(t["step06_row_ids_pipeline"]) for t in targets.values() if t["row_key_scorable"]]
    print(f"  pipeline rows per case: min {min(sizes)} median {sorted(sizes)[len(sizes)//2]} max {max(sizes)}")
    print(f"  plan-scoped is a subset of pipeline: "
          f"{all(set(t['step06_row_ids_plan_scoped']) <= set(t['step06_row_ids_pipeline']) for t in targets.values())}")

    print("\nC1 arithmetic")
    c1 = [t for t in targets.values() if t["subtype"] == "C1"]
    ok = 0
    for t in c1:
        v = t["step07_expected_values"]
        if "difference" in v and v["difference"] is not None:
            assert round(v["pricier_rate"] - v["cheaper_rate"], 2) == v["difference"]
            ok += 1
    print(f"  cases with two priced hospitals and pricier-cheaper == difference: {ok}/{len(c1)}")

    print("\nskips (recorded by the generator, never patched)")
    reasons = {
        "D1:hospital_prices_a_sibling_code": "hospital prices another code in the acceptable set",
        "C2:no_second_plan": "only one plan at that hospital for that code",
        "C1:no_second_priced_hospital": "no second hospital prices the code under the same plan",
        "D2:duplicate_query": "same invented service drawn twice",
        "B1:duplicate_query": "identical rendered question",
    }
    skips_path = DATA / "pt_eval_v3_skips.json"
    skips = json.loads(skips_path.read_text()) if skips_path.exists() else {}
    for key, count in sorted(skips.items(), key=lambda kv: -kv[1]):
        print(f"  {key:36s} {count:4d}  {reasons.get(key, '')}")

    print("\nHCPCS exposure of the CPT-only lookup")
    over = [(t["ground_truth_cpt"], t["n_rows_cpt_in_hcpcs_column"]) for t in targets.values()
            if t["n_rows_cpt_in_hcpcs_column"]]
    print(f"  {len(over)} cases use a code that also has {len({c for c, _ in over})} HCPCS-column entries:")
    for code, n in sorted(set(over), key=lambda kv: -kv[1])[:6]:
        print(f"    {code}: {n} rows sit in the HCPCS column only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
