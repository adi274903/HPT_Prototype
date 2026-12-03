"""v3 invariants — the eight checks the spec asks for, plus a few cheap guards.

Run:  python3 -m pytest eval_code_gen/tests/test_eval_v3.py -q
The row-key checks need .cache/mrf_eval.duckdb; without it they are skipped, so the
file-only checks still run on a clean checkout.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "eval_code_gen"
DATA = ROOT / "eval_dataset"
DB = ROOT / ".cache" / "mrf_eval.duckdb"
sys.path.insert(0, str(GEN))

import codes_v3  # noqa: E402
from build_eval_v3 import BuilderV3, KEY_ORDER, UniverseV3  # noqa: E402
from categories import CATEGORIES  # noqa: E402

CODE_RX = re.compile(r"\b\d{5}\b")
HCPCS_RX = re.compile(r"\b[A-V]\d{4}\b")


def load(name: str):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"{name} missing — run build_eval_v3.py first")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def cases():
    return load("pt_eval_v3.jsonl")


@pytest.fixture(scope="module")
def meta():
    return {m["eval_id"]: m for m in load("pt_eval_v3_meta.jsonl")}


@pytest.fixture(scope="module")
def targets():
    return {t["eval_id"]: t for t in load("pt_eval_v3_targets.jsonl")}


# ── 1 ───────────────────────────────────────────────────────────────────────
def test_scored_case_has_pivot_inside_acceptable(cases, meta, targets):
    for case in cases:
        target = targets[case["eval_id"]]
        if target["expected_behavior"] != "answer":
            continue
        pivot = target["ground_truth_cpt"]
        assert pivot, f"{case['eval_id']} is scored but has no pivot"
        assert CODE_RX.fullmatch(pivot), f"{pivot} is not a CPT code"
        assert pivot in target["acceptable_cpt"], f"{case['eval_id']} pivot outside acceptable"


# ── 2 ───────────────────────────────────────────────────────────────────────
def test_code_mention_matches_the_question(cases, meta):
    phrases = codes_v3.phrase_map()
    for case in cases:
        m = meta[case["eval_id"]]
        query, mention = case["eval_query"], m.get("code_mention")
        if mention == "none":
            continue
        pivot = m["pivot_code"]
        if mention == "stated":
            assert pivot in query, f"{case['eval_id']}: stated but {pivot} not in query"
        elif mention == "code_only":
            # A0: the code is the only service reference, with no lay description
            assert f"CPT {pivot}" in query, f"{case['eval_id']}: code_only but no CPT {pivot}"
            assert codes_v3.CPT_LAY[pivot].lower() not in query.lower(), \
                f"{case['eval_id']}: code_only but describes the service"
        else:
            assert mention == "described"
            accept = set(m["acceptable_cpt"])
            low = " ".join(query.lower().split())
            hit = [p for p, group in phrases.items()
                   if p in low and set(group) & accept]
            assert hit, f"{case['eval_id']}: described but no code-specific phrase"


def test_no_category_wide_wording_in_scored_questions(cases, meta):
    """'a colonoscopy' alone must never be the only service reference."""
    for case in cases:
        m = meta[case["eval_id"]]
        if m.get("code_mention") != "described":
            continue
        query = case["eval_query"]
        lay = codes_v3.CPT_LAY[m["pivot_code"]]
        q = " ".join(query.lower().split())
        described_ok = lay.lower() in q or any(
            ph in q for ph, group in codes_v3.phrase_map().items()
            if m["pivot_code"] in group and ph not in (lay.lower(),))
        assert described_ok, f"{case['eval_id']}: lacks a code-specific phrase"


# ── 3 ───────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not DB.exists(), reason="needs .cache/mrf_eval.duckdb")
def test_pipeline_row_ids_equal_the_sql(targets):
    import duckdb
    from build_targets_v3 import ensure_cpt_table, sql_answer

    con = duckdb.connect(str(DB), read_only=False)
    ensure_cpt_table(con, sorted(codes_v3.CPT_LAY))
    checked = 0
    for target in targets.values():
        if target["expected_behavior"] != "answer" or not target["hospital"]:
            continue
        if not target.get("row_key_scorable", True):
            continue
        ids = set(sql_answer(con, target["acceptable_cpt"], target["hospital"][0], target["payer"]))
        if target["subtype"] == "C1" and len(target["hospital"]) == 2:
            ids |= set(sql_answer(con, target["acceptable_cpt"], target["hospital"][1], target["payer"]))
        assert ids == set(target["step06_row_ids_pipeline"]), (
            f"{target['eval_id']}: {len(ids)} sql rows vs {len(target['step06_row_ids_pipeline'])} stored")
        checked += 1
    con.close()
    assert checked > 300


# ── 4 ───────────────────────────────────────────────────────────────────────
def test_every_answer_case_has_a_key(targets):
    """An "answer" case without a key is unscorable — the exact v2 defect we set out to fix."""
    missing = [t["eval_id"] for t in targets.values()
               if t["expected_behavior"] == "answer"
               and (not t["step06_row_ids_pipeline"]
                    or not t.get("row_key_scorable", True)
                    or t["step07_expected_values"].get("min") is None)]
    assert not missing, f"{len(missing)} answer cases carry no key: {missing[:5]}"


def test_plan_scoped_is_subset_of_pipeline(targets):
    for target in targets.values():
        assert set(target["step06_row_ids_plan_scoped"]) <= set(target["step06_row_ids_pipeline"]), (
            f"{target['eval_id']}: plan-scoped key is not a subset of the pipeline key")


# ── 5 ───────────────────────────────────────────────────────────────────────
def test_no_hcpcs_anywhere(cases, meta):
    insulin = set(CATEGORIES["INSULIN"].codes)
    for case in cases:
        assert meta[case["eval_id"]]["category"] != "INSULIN"
        for code in case["ground_truth_codes"]:
            assert not HCPCS_RX.fullmatch(code), f"HCPS code {code} in {case['eval_id']}"
            assert code not in insulin
        assert not HCPCS_RX.search(case["eval_id"]) or case["eval_id"].startswith("NONE")


def test_d2_has_no_code(cases, meta):
    d2 = [c for c in cases if meta[c["eval_id"]]["subtype"] == "D2"]
    assert d2, "no D2 cases"
    for case in d2:
        assert case["eval_id"].startswith("NONE_")
        assert meta[case["eval_id"]]["category"] == "NONE"
        assert case["ground_truth_codes"] == []


# ── 6 ───────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not DB.exists(), reason="needs .cache/mrf_eval.duckdb")
def test_d1_hospitals_price_none_of_the_acceptable_codes(cases, meta, targets):
    import duckdb

    con = duckdb.connect(str(DB), read_only=True)
    d1 = [c for c in cases if meta[c["eval_id"]]["subtype"] == "D1"]
    assert d1
    for case in d1:
        accept = meta[case["eval_id"]]["acceptable_cpt"]
        hospital = case["ground_truth_hospital_name"]
        assert hospital
        rows = con.execute(
            "SELECT count(*) FROM rows_ext WHERE (cpt IN (SELECT UNNEST(?)) "
            "OR hcpcs IN (SELECT UNNEST(?))) AND hospital ILIKE ?",
            [accept, accept, f"%{hospital}%"],
        ).fetchone()[0]
        assert rows == 0, f"{case['eval_id']}: {rows} rows exist for {accept} at {hospital}"
        assert targets[case["eval_id"]]["expected_behavior"] == "abstain"
    con.close()


# ── 7 ───────────────────────────────────────────────────────────────────────
class _StubRng:
    def choice(self, seq):
        return sorted(seq)[0]


def _builder():
    u = UniverseV3.__new__(UniverseV3)
    u.rng = _StubRng()
    b = BuilderV3.__new__(BuilderV3)
    b.rng = _StubRng()
    return b


def test_every_persona_axis_changes_the_text():
    b = _builder()
    base = {"personality": "plain", "language": "B", "recall": "high", "confusion": "normal"}
    facts = ("a colonoscopy where they take a tiny sample of the lining",
             "Upmc East", "Aetna", "Commercial")

    def text(**over):
        persona = {**base, **over}
        return b.render_persona(persona, *facts, drop_plan=False)

    rendered = {}
    for axis, values in (("personality", codes_v3.PERSONALITY),
                         ("language", codes_v3.LANGUAGE),
                         ("recall", codes_v3.RECALL),
                         ("confusion", codes_v3.CONFUSION)):
        for value in values:
            rendered[f"{axis}={value}"] = text(**{axis: value})
        assert len({rendered[f"{axis}={v}"] for v in values}) == len(values), (
            f"{axis} does not change the text")

    distinct = {b.render_persona(p, *facts, drop_plan=False) for p in codes_v3.PERSONAS_V3}
    assert len(distinct) == len(codes_v3.PERSONAS_V3), "two personas render the same template"


def test_a2_cases_use_distinct_text(cases, meta):
    seen = defaultdict(set)
    for case in cases:
        m = meta[case["eval_id"]]
        if m["subtype"] != "A2":
            continue
        seen[m["persona"]].add(case["eval_query"])
    assert len(seen) == len(codes_v3.PERSONAS_V3)
    assert all(len(queries) >= 2 for queries in seen.values())


# ── 8 ───────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not DB.exists(), reason="needs .cache/mrf_eval.duckdb")
def test_rebuild_is_byte_identical(tmp_path):
    for out in (tmp_path / "a", tmp_path / "b"):
        out.mkdir()
        subprocess.run([sys.executable, str(GEN / "build_eval_v3.py"),
                        "--db", str(DB), "--out-dir", str(out)],
                       check=True, capture_output=True)
    for name in ("pt_eval_v3.jsonl", "pt_eval_v3_meta.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


# ── shape / export guards ───────────────────────────────────────────────────
def test_main_file_keeps_the_seven_v2_keys(cases):
    for case in cases:
        assert tuple(case) == KEY_ORDER


def test_combined_csv_columns(cases, targets):
    path = DATA / "eval_combined_v3.csv"
    if not path.exists():
        pytest.skip("eval_combined_v3.csv missing")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["eval_id", "query", "ground_truth_cpt_code", "acceptable_cpt",
                             "sub_type", "eval_set", "failure_mode", "fields_used",
                             "code_mention", "expected_behavior"]
    assert len(rows) == len(cases)
    for row in rows:
        target = targets[row["eval_id"]]
        assert bool(row["ground_truth_cpt_code"]) == bool(target["ground_truth_cpt"])


def test_mention_balance(cases, meta):
    counts = Counter()
    for case in cases:
        m = meta[case["eval_id"]]
        counts[(m["subtype"], m.get("code_mention"))] += 1
    for subtype in {s for s, _ in counts}:
        stated, described = counts[(subtype, "stated")], counts[(subtype, "described")]
        if stated + described < 10:
            continue
        assert abs(stated - described) <= 2, f"{subtype}: {stated} stated vs {described} described"
