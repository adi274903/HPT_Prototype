"""v4 invariants: it is exactly v3 minus A3, B2, C1, C2 and nothing else changed.

Run:  python3 -m pytest eval_code_gen/tests/test_eval_v4.py -q
No DuckDB needed — v4 is a filtered copy, so every check is file-only.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval_dataset"

DROP = {"A3", "B2", "C1", "C2"}
KEEP = ["A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2"]
EXPECT = 480


def lines(name: str) -> list[str]:
    return [l for l in (DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def load(name: str) -> dict:
    return {json.loads(l)["eval_id"]: json.loads(l) for l in lines(name)}


v4_cases = load("pt_eval_v4.jsonl")
v4_meta = load("pt_eval_v4_meta.jsonl")
v4_tg = load("pt_eval_v4_targets.jsonl")
v3_lines = {json.loads(l)["eval_id"]: l for l in lines("pt_eval_v3.jsonl")}
v3_meta_lines = {json.loads(l)["eval_id"]: l for l in lines("pt_eval_v3_meta.jsonl")}
v3_tg_lines = {json.loads(l)["eval_id"]: l for l in lines("pt_eval_v3_targets.jsonl")}


def test_size_and_subtypes():
    assert len(v4_cases) == len(v4_meta) == len(v4_tg) == EXPECT
    counts = Counter(m["subtype"] for m in v4_meta.values())
    assert set(counts) == set(KEEP), f"subtypes drifted: {sorted(set(counts) ^ set(KEEP))}"
    assert not (set(counts) & DROP)
    assert set(counts.values()) == {60}, dict(counts)


def test_case_schema_unchanged():
    keys = {tuple(c.keys()) for c in v4_cases.values()}
    assert len(keys) == 1, "v4 cases disagree on key order"
    v3_keys = {tuple(c.keys()) for c in load("pt_eval_v3.jsonl").values()}
    assert keys == v3_keys, f"v4 keys {list(keys)[0]} != v3 keys {list(v3_keys)[0]}"
    assert "ground_truth_row_ids" in list(keys)[0]


def test_ids_unique_and_aligned():
    assert len(set(v4_cases)) == len(v4_cases)
    assert set(v4_cases) == set(v4_meta) == set(v4_tg)


def test_records_are_byte_identical_to_v3():
    """The point of filtering instead of rebuilding: a v4 row IS the v3 row."""
    for eid in v4_cases:
        assert v3_lines[eid] in lines("pt_eval_v4.jsonl"), eid
        assert v3_meta_lines[eid] in lines("pt_eval_v4_meta.jsonl"), eid
        assert v3_tg_lines[eid] in lines("pt_eval_v4_targets.jsonl"), eid


def test_nothing_dropped_beyond_the_four_subtypes():
    v3_ids = set(v3_lines)
    dropped = v3_ids - set(v4_cases)
    dropped_subs = Counter(json.loads(v3_meta_lines[e])["subtype"] for e in dropped)
    assert set(dropped_subs) == DROP, sorted(dropped_subs)
    assert sum(dropped_subs.values()) == len(v3_ids) - EXPECT == 240


def test_row_ids_only_on_answered_cases():
    for eid, case in v4_cases.items():
        beh = v4_tg[eid]["expected_behavior"]
        has = bool(case.get("ground_truth_row_ids"))
        assert has == (beh == "answer"), f"{eid}: {beh} with row ids={has}"
    n = sum(len(c.get("ground_truth_row_ids") or []) for c in v4_cases.values())
    assert n == 656, n


def test_csv_matches_jsonl():
    with (DATA / "eval_combined_v4.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with (DATA / "eval_combined_v3.csv").open(encoding="utf-8-sig", newline="") as fh:
        header = next(csv.reader(fh))
    assert list(rows[0].keys()) == header
    assert len(rows) == EXPECT
    assert {r["eval_id"] for r in rows} == set(v4_cases)
    assert all(r["sub_type"] not in DROP for r in rows)
