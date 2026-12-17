"""v5 invariants on a synthetic multi-system snapshot (no real MRF needed).

Run:  python3 -m pytest eval_code_gen/tests/test_eval_v5.py -q

The fixture writes six small parquet files shaped like rates/*.parquet: three systems,
four states, row ids that restart per file (as Fairview's do), one hospital that files
CPT codes under HCPCS (as Stanford does), one whose name another name contains, one
that has a code only on a professional row, and one with neither pilot code.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from categories import load_catalog  # noqa: E402

if not load_catalog().get("CPT"):
    pytest.skip("CPT catalog not found (data/codes or ~/Downloads)", allow_module_level=True)

import build_eval_v5 as v5  # noqa: E402
import codes_v3  # noqa: E402
import prepare_eval_v5_db as prep  # noqa: E402

CODES = ["45378", "70551"]
PAYERS = [("Aetna", "Commercial"), ("Aetna", "Medicare"), ("Cigna", "Commercial"),
          ("Blue Cross", "PPO"), ("Humana", "Gold Plus")]
HOSPITALS = [
    # (file stem, name, state, system, column for the pilot codes, codes priced)
    ("pa_alpha__alpha-general", "Alpha General Hospital", "PA", "alpha", "CPT", CODES),
    ("pa_alpha__beta", "Beta Medical Center", "PA", "alpha", "CPT", CODES),
    ("ca_gamma__gamma", "Gamma Hospital", "CA", "gamma", "HCPCS", CODES),
    ("ny_gamma__beta-north", "Beta Medical Center North", "NY", "gamma", "CPT", CODES),
    ("mn_delta__delta", "Delta Clinic", "MN", "delta", "CPT", ["45378"]),
    ("ny_delta__epsilon", "Epsilon Surgery Center", "NY", "delta", "CPT", []),
    # one hospital name over two files: merged, so multi-campus
    ("tx_zeta__zeta-main", "Zeta Medical Center", "TX", "zeta", "CPT", CODES),
    ("tx_zeta__zeta-annex", "Zeta Medical Center", "TX", "zeta", "CPT", CODES),
]
MIRRORED = "Gamma Hospital"     # its inpatient row repeats the outpatient price (a split "both" row)


def write_hospital(con, path: Path, name, state, system, column, codes) -> None:
    rows = []
    rid = 0
    for i, code in enumerate(codes):
        for j, (payer, plan) in enumerate(PAYERS):
            for setting in ("outpatient", "inpatient"):
                bump = 0 if name == MIRRORED else (5 if setting == "inpatient" else 0)
                rate = 100.0 + 37 * i + 11 * j + bump + len(name) + (3 if "annex" in str(path) else 0)
                cpt, hcpcs = (code, None) if column == "CPT" else (None, code)
                rows.append((rid, name, payer, plan, setting, f"PROC {code}", cpt, hcpcs,
                             rate * 2.5, rate * 1.5, rate, "fee schedule", "facility"))
                rid += 1
    if name == "Delta Clinic":    # 70551 only on a professional row: Delta is not absent
        rows.append((rid, name, "Aetna", "Commercial", "outpatient", "MRI BRAIN", "70551", None,
                     900.0, None, 400.0, "fee schedule", "professional"))
        rid += 1
    # every file carries an office visit, and one description that holds every
    # >=5-letter word of "a left-handed colonoscopy" (D2 must exclude it)
    rows.append((rid, name, "Aetna", "Commercial", "outpatient", "LEFT HANDED COLONOSCOPY KIT",
                 "99213", None, 200.0, 120.0, 90.0, "fee schedule", "facility"))
    con.execute("""CREATE OR REPLACE TABLE t (row_id BIGINT, hospital_name VARCHAR, payer_name VARCHAR,
        plan_name VARCHAR, setting VARCHAR, description VARCHAR, "CPT" VARCHAR, "HCPCS" VARCHAR,
        "standard_charge|gross" DOUBLE, "standard_charge|discounted_cash" DOUBLE,
        "standard_charge|negotiated_dollar" DOUBLE, "standard_charge|methodology" VARCHAR,
        billing_class VARCHAR)""")
    con.executemany("INSERT INTO t VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute(f"""COPY (SELECT *, '{path.stem}' AS hospital_id, '{state}' AS state,
                    '{system}' AS system FROM t) TO '{path}' (FORMAT parquet)""")


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    base = tmp_path_factory.mktemp("v5")
    rates = base / "rates"
    rates.mkdir()
    con = duckdb.connect()
    for stem, name, state, system, column, codes in HOSPITALS:
        write_hospital(con, rates / f"{stem}.parquet", name, state, system, column, codes)
    (rates / "partial.parquet.tmp").write_bytes(b"half")      # must be ignored
    con.close()
    db = base / "mrf.duckdb"
    prep.build(rates, db)
    return base, rates, db


@pytest.fixture(scope="module")
def built(snapshot):
    base, _, db = snapshot
    b = v5.build(db, base / "out", seed=13, per_subtype=8, codes=CODES, max_per_code=4)
    load = lambda n: [json.loads(l) for l in (base / "out" / n).read_text().splitlines() if l]
    return b, load("pt_eval_v5.jsonl"), load("pt_eval_v5_meta.jsonl"), load("pt_eval_v5_targets.jsonl"), db


# ── snapshot DB ─────────────────────────────────────────────────────────────
def test_snapshot_reads_parquet_only_and_namespaces_row_ids(snapshot):
    _, _, db = snapshot
    con = duckdb.connect(str(db), read_only=True)
    files = [r[0] for r in con.execute("SELECT file FROM snapshot_files").fetchall()]
    assert len(files) == len(HOSPITALS) and not any(f.endswith(".tmp") for f in files)
    assert con.execute("SELECT n_files FROM hospitals WHERE hospital = 'Zeta Medical Center'").fetchone()[0] == 2
    ids = [r[0] for r in con.execute("SELECT row_id FROM rows_ext").fetchall()]
    assert len(ids) == len(set(ids)), "row ids collide across files"
    assert all(":" in i for i in ids)
    # the professional row is out of the priced table but in coverage
    assert not con.execute("SELECT count(*) FROM rows_ext WHERE hospital='Delta Clinic' AND cpt='70551'").fetchone()[0]
    assert con.execute("SELECT count(*) FROM code_hospital WHERE hospital='Delta Clinic' AND code='70551'").fetchone()[0]
    con.close()


def test_snapshot_refuses_duplicate_ids(tmp_path):
    rates = tmp_path / "rates"
    rates.mkdir()
    con = duckdb.connect()
    write_hospital(con, rates / "pa_x__a.parquet", "X Hospital", "PA", "x", "CPT", ["45378"])
    con.execute(f"COPY (SELECT * FROM '{rates / 'pa_x__a.parquet'}') TO '{rates / 'pa_x__b.parquet'}' (FORMAT parquet)")
    con.close()
    with pytest.raises(SystemExit):     # same hospital_id, same per-file ids, two files
        prep.build(rates, tmp_path / "x.duckdb")


# ── sampling ────────────────────────────────────────────────────────────────
def test_stratified_queue_alternates_states_and_weights_hospitals_equally(snapshot):
    _, _, db = snapshot
    con = duckdb.connect(str(db), read_only=True)
    u = v5.UniverseV5(con, 13, CODES)
    queue = u.stratified("70551")
    hospitals = {unit["row"]["hospital"] for unit in queue}
    first = queue[:len({unit["state"] for unit in queue})]
    assert len({unit["state"] for unit in first}) == len(first), "first sweep repeats a state"
    sweep = queue[:len(hospitals)]
    assert {unit["row"]["hospital"] for unit in sweep} == hospitals, "a sweep skips a hospital"
    again = v5.UniverseV5(con, 13, CODES).stratified("70551")
    assert [x["key"] for x in queue] == [x["key"] for x in again]
    con.close()


def test_rebuild_is_byte_identical(snapshot, built):
    base, _, db = snapshot
    v5.build(db, base / "again", seed=13, per_subtype=8, codes=CODES, max_per_code=4)
    for name in ("pt_eval_v5.jsonl", "pt_eval_v5_meta.jsonl", "pt_eval_v5_targets.jsonl",
                 "eval_combined_v5.csv", "pt_eval_v5_snapshot.json"):
        assert (base / "out" / name).read_bytes() == (base / "again" / name).read_bytes(), name


def test_counts_mentions_and_b1_variants(built):
    _, cases, meta, _, _ = built
    by = Counter(m["subtype"] for m in meta)
    for s in ("A0", "A1", "A2", "B1", "B3", "B4", "D2"):
        assert by[s] == 8, (s, by)
    assert set(by) <= set(v5.SUBTYPES)
    for s in ("A1", "A2", "B3", "B4"):
        mention = Counter(m["code_mention"] for m in meta if m["subtype"] == s)
        assert mention["stated"] == mention["described"] == 4, (s, mention)
    withheld = Counter(m["withheld_field"] for m in meta if m["subtype"] == "B1")
    assert withheld == {"hospital": 2, "payer": 2, "plan": 2, "service": 2}
    ids = [c["eval_id"] for c in cases]
    assert len(ids) == len(set(ids)) and [int(i.split("_")[1]) for i in ids] == list(range(1, len(ids) + 1))


def test_answer_cases_avoid_hospitals_whose_name_another_contains(built):
    _, cases, meta, _, _ = built
    answered = {c["ground_truth_hospital_name"] for c, m in zip(cases, meta)
                if m.get("expected_behavior", "answer") == "answer"}
    assert "Beta Medical Center" not in answered
    assert "Gamma Hospital" in answered or "Alpha General Hospital" in answered


# ── ground truth ────────────────────────────────────────────────────────────
def test_keys_are_the_runner_query_and_hold_the_seed_rate(built):
    _, cases, meta, targets, db = built
    con = duckdb.connect(str(db), read_only=True)
    for case, m, t in zip(cases, meta, targets):
        ids = case["ground_truth_row_ids"]
        if m.get("expected_behavior", "answer") != "answer":
            assert ids == [] and t["step06_row_ids_plan_scoped"] == []
            continue
        assert ids and ids == t["step06_row_ids_plan_scoped"]
        assert set(ids) <= set(t["step06_row_ids_pipeline"])
        rows = con.execute("SELECT row_id, cpt, hcpcs, hospital, payer, plan, rate FROM rows_ext "
                           "WHERE row_id IN (SELECT UNNEST(?))", [ids]).fetchall()
        assert len(rows) == len(ids)
        for _, cpt, hcpcs, hospital, payer, plan, _ in rows:
            assert {cpt, hcpcs} & set(m["acceptable_cpt"])
            assert case["ground_truth_hospital_name"].lower() in hospital.lower()
            assert case["ground_truth_insurance_provider"].lower() in payer.lower()
            if m.get("plan"):
                assert plan == m["plan"]
        assert m["rate"] in {round(r[-1], 2) for r in rows}
    con.close()


def test_hcpcs_column_hospital_is_keyed(built):
    _, cases, _, _, _ = built
    gamma = [c for c in cases if c["ground_truth_hospital_name"] == "Gamma Hospital" and c["ground_truth_row_ids"]]
    assert gamma, "Gamma files CPT codes under HCPCS and must still be sampled and keyed"


def test_d1_is_absent_file_wide_for_every_acceptable_code(built):
    _, cases, meta, _, db = built
    con = duckdb.connect(str(db), read_only=True)
    d1 = [(c, m) for c, m in zip(cases, meta) if m["subtype"] == "D1"]
    assert d1
    for case, m in d1:
        for code in m["absence_checked_cpt"]:
            assert not con.execute("SELECT count(*) FROM code_hospital WHERE code = ? AND hospital = ?",
                                   [code, case["ground_truth_hospital_name"]]).fetchone()[0]
        assert case["ground_truth_hospital_name"] != "Delta Clinic" or m["pivot_code"] != "70551"
    con.close()


def test_d2_auto_insurer_variant(built):
    b, cases, meta, _, db = built
    auto = [(c, m) for c, m in zip(cases, meta) if m.get("variant") == "auto_insurer"]
    invented = [m for m in meta if m.get("variant") == "invented_service"]
    assert auto and abs(len(auto) - len(invented)) <= 1
    con = duckdb.connect(str(db), read_only=True)
    for case, m in auto:
        assert m["auto_insurer"] in case["eval_query"]
        assert m["expected_behavior"] == "abstain" and m["pivot_code"]
        hits = con.execute("SELECT count(*) FROM rows_ext WHERE payer ILIKE ? OR plan ILIKE ?",
                           [f"%{m['auto_insurer']}%"] * 2).fetchone()[0]
        assert hits == 0
        # the procedure is priced at that hospital: only the insurer makes it unanswerable
        assert con.execute("SELECT count(*) FROM combos WHERE code = ? AND hospital = ?",
                           [m["pivot_code"], case["ground_truth_hospital_name"]]).fetchone()[0]
    con.close()


def test_d2_services_pass_the_corpus_check(built):
    _, _, meta, _, _ = built
    used = {m["invented_service"] for m in meta if m["subtype"] == "D2" and m.get("invented_service")}
    assert used and "a left-handed colonoscopy" not in used
    assert used <= set(v5.INVENTED_SERVICES)


# ── schema the runner reads ─────────────────────────────────────────────────
def test_schema_is_v4_compatible(snapshot, built):
    base, _, _, = snapshot
    _, cases, meta, targets, _ = built
    for case, m, t in zip(cases, meta, targets):
        assert tuple(case) == v5.KEY_ORDER
        assert case["eval_id"].rsplit("_", 1)[-1] == m["subtype"] == t["subtype"]
        assert t["intent"] == "price" and "step01_entities" in t and "canonical" in t
        if case["ground_truth_row_ids"]:
            assert isinstance(m["rate"], float)
        if m["subtype"] == "D2":
            assert case["eval_id"].startswith("NONE_") == (m["variant"] == "invented_service")
            assert not case["ground_truth_row_ids"] and case["ground_truth_insurance_provider"] is None
    v5.stage(base / "out", base / "stage")
    staged = [json.loads(l) for l in (base / "stage" / "pt_eval_v2.jsonl").read_text().splitlines()]
    assert [s["eval_id"] for s in staged] == [c["eval_id"] for c in cases]
    assert all("subtype" in s for s in staged)
    assert (base / "stage" / "pt_eval_v2_meta.jsonl").exists()


def test_nicknames_match_exactly_one_hospital(built):
    b, cases, meta, _, _ = built
    names = [h.lower() for h in b.u.hospitals_all]
    for hospital, (nick, _) in b.nicknames.items():
        assert sum(nick.lower() in n for n in names) == 1, nick
        assert nick.lower() != hospital.lower()
    for case, m in zip(cases, meta):
        if m["subtype"] == "B4":
            assert m["alias_used"] in case["eval_query"]
            assert case["ground_truth_hospital_name"] not in case["eval_query"]


def test_nickname_candidates():
    assert v5.nickname_candidates("Fairview Maple Grove Surgery Center", "fairview")[0] == "Maple Grove"
    assert v5.nickname_candidates("Yale New Haven Hospital", "yale_nhh")[0] == "New Haven"
    assert v5.nickname_candidates("Upmc St Margaret", "upmc")[0] == "St Margaret"


# ── quality scorer (no model: the endpoint is faked) ────────────────────────
import v5_score  # noqa: E402


def test_deterministic_flags_clean_on_built_set_and_catch_tampering(snapshot, built):
    base, *_ = snapshot
    items = v5_score.load_set(base / "out")
    assert all(v5_score.deterministic_flags(c, m) == [] for c, m, _ in items)
    case, m, _ = next(x for x in items if x[1]["subtype"] == "A1" and x[1]["code_mention"] == "stated")
    bad = {**case, "eval_query": case["eval_query"].replace(m["pivot_code"], "99999") + " It was $250."}
    flags = v5_score.deterministic_flags(bad, m)
    assert "stated_code_missing" in flags and "dollar_figure_in_question" in flags


def test_service_options_are_seeded_and_hold_the_target(snapshot, built):
    base, *_ = snapshot
    catalog = load_catalog()["CPT"]
    for case, m, _ in v5_score.load_set(base / "out"):
        text, letter, codes = v5_score.service_options(case, m, catalog)
        assert (text, letter, codes) == v5_score.service_options(case, m, catalog)
        if m.get("pivot_code"):
            assert codes[" ABCD".index(letter) - 1] == m["pivot_code"]
            assert not set(codes) - {m["pivot_code"]} & set(m["acceptable_cpt"])


def test_match_rules():
    assert v5_score.match("UPMC Mercy", "Upmc Mercy") == "ok"
    assert v5_score.match(None, "Aetna") == "missing"
    assert v5_score.match("Cigna", "Aetna") == "mismatch"
    assert v5_score.match(None, None) == "n/a"


def test_score_set_caches_and_reports(snapshot, built, monkeypatch, tmp_path):
    base, *_ = snapshot
    import shutil
    target = tmp_path / "set"
    shutil.copytree(base / "out", target)
    calls = []

    def fake_chat(url, model, prompt, seed, timeout=120):
        calls.append(prompt)
        return json.dumps({"naturalness": 2, "flags": ["template_like"], "explanation": "x",
                           "hospital": None, "insurer": None, "plan": None, "cpt_code": None,
                           "asks_for_price": True, "service_choice": "A"})

    monkeypatch.setattr(v5_score, "chat", fake_chat)
    monkeypatch.setattr(v5_score, "endpoint_info", lambda url: {})
    v5_score.score_set(target, "http://x/v1", "m", "r", concurrency=2)
    n = len(calls)
    assert n == len(v5_score.load_set(target))
    first = (target / "v5_quality_report.md").read_text()
    v5_score.score_set(target, None, "m", "r")            # all cached: no endpoint needed
    assert len(calls) == n
    assert (target / "v5_quality_report.md").read_text() == first
    recs = [json.loads(l) for l in (target / "v5_quality.jsonl").read_text().splitlines()]
    a0 = next(r for r in recs if r["subtype"] == "A0")["validator"]
    assert a0["naturalness_raw"] == 2 and a0["naturalness"] == 3 and a0["floored"]


def test_nickname_candidates_reject_fragments_and_state_names():
    assert v5.nickname_candidates("Renown South Meadows Medical Center", "renown")[0] == "South Meadows"
    assert v5.nickname_candidates("Houston Methodist The Woodlands Hospital", "houston_methodist")[0] == "The Woodlands"
    assert "For Rehabilitation" not in v5.nickname_candidates(
        "CLEVELAND CLINIC CHILDREN'S HOSPITAL FOR REHABILITATION", "cleveland_clinic")
    assert "Alabama" not in v5.nickname_candidates("University of Alabama Hospital", "uab")


def test_a0_is_drawn_last_and_leaves_other_ids_unchanged(snapshot, built, monkeypatch):
    base, _, db = snapshot
    _, cases, meta, _, _ = built
    seq = {m["subtype"]: [] for m in meta}
    for m in meta:
        seq[m["subtype"]].append(int(m["eval_id"].split("_")[1]))
    assert min(seq["A0"]) > max(n for s, ns in seq.items() if s != "A0" for n in ns)
    for case, m in zip(cases, meta):
        if m["subtype"] == "A0":
            assert m["code_mention"] == "code_only" and isinstance(m["rate"], float)
            assert f"CPT {m['pivot_code']}" in case["eval_query"]
            assert codes_v3.CPT_LAY[m["pivot_code"]] not in case["eval_query"]
    monkeypatch.setattr(v5, "GEN_ORDER", tuple(s for s in v5.GEN_ORDER if s != "A0"))
    v5.build(db, base / "no_a0", seed=13, per_subtype=8, codes=CODES, max_per_code=4)
    without = (base / "no_a0" / "pt_eval_v5.jsonl").read_text().splitlines()
    with_a0 = [l for l in (base / "out" / "pt_eval_v5.jsonl").read_text().splitlines() if "_A0\"" not in l]
    assert without == with_a0



# ── 1,200-case layout rules ─────────────────────────────────────────────────
def test_code_cap_holds(snapshot):
    base, _, db = snapshot
    b = v5.build(db, base / "capped", seed=13, per_subtype=8, codes=CODES)   # default cap 3
    per = Counter((m["subtype"], m["cluster"]) for m in b.meta)
    assert max(per.values()) <= v5.MAX_PER_CODE
    assert all(Counter(m["subtype"] for m in b.meta)[s] <= 2 * v5.MAX_PER_CODE for s in v5.SUBTYPES if s != "D2")


def test_multi_campus_kept_out_of_hospital_level_subtypes(built):
    b, cases, meta, _, _ = built
    assert b.u.hospital_info["Zeta Medical Center"]["multi_campus"]
    for case, m in zip(cases, meta):
        if m["subtype"] in v5.HOSPITAL_LEVEL:
            assert case["ground_truth_hospital_name"] != "Zeta Medical Center", case["eval_id"]
    others = {c["ground_truth_hospital_name"] for c, m in zip(cases, meta) if m["subtype"] not in v5.HOSPITAL_LEVEL}
    assert "Zeta Medical Center" in others        # still usable where one hospital is not the point


def test_mirrored_pair_is_one_unit_and_one_price(built):
    b, cases, meta, targets, db = built
    gamma = [u for u in b.u.units["45378"] if u["row"]["hospital"] == "Gamma Hospital"]
    assert len(gamma) == len({u["key"] for u in gamma}) == len(PAYERS)   # not 2 x payers
    con = duckdb.connect(str(db), read_only=True)
    for case, m, t in zip(cases, meta, targets):
        if case["ground_truth_hospital_name"] == "Gamma Hospital" and case["ground_truth_row_ids"]:
            assert len(case["ground_truth_row_ids"]) == 2 * m["n_prices"]     # both copies keyed
            assert t["step07_expected_values"]["n_rows"] == len(t["step06_row_ids_pipeline"]) // 2
    con.close()


# ── confidence intervals ────────────────────────────────────────────────────
import v5_ci  # noqa: E402


def test_interval_numbers():
    lo, hi = v5_ci.wilson(146, 150)                      # 97.3% at n = 150
    assert abs(lo - 0.93345) < 1e-4 and abs(hi - 0.98958) < 1e-4
    assert abs(v5_ci.clopper_pearson(150, 150)[0] - 0.025 ** (1 / 150)) < 1e-6   # 97.6%
    assert abs(v5_ci.wilson(150, 150)[0] - 150 / (150 + v5_ci.Z ** 2)) < 1e-9
    lo, hi = v5_ci.clopper_pearson(5, 10)
    assert abs(lo - 0.187086) < 1e-4 and abs(hi - 0.812914) < 1e-4    # textbook values
    lo, hi = v5_ci.wilson(1170, 1200)
    assert 0.964 < lo < 0.966 and 0.981 < hi < 0.983


def test_cluster_bootstrap_is_seeded_and_wider_for_clustered_failures():
    spread = {f"c{i}": [i != 0] * 3 for i in range(50)}           # one code fails all 3
    even = {f"c{i}": [True, True, i % 3 != 0] for i in range(50)}  # failures spread out
    assert v5_ci.cluster_bootstrap(spread, 2000) == v5_ci.cluster_bootstrap(spread, 2000)
    w = lambda iv: iv[1] - iv[0]
    assert w(v5_ci.cluster_bootstrap(spread, 2000)) <= w(v5_ci.cluster_bootstrap(even, 2000)) + 0.05


def test_scoring_uses_the_runner_rule(snapshot, built):
    base, *_ = snapshot
    cases = [json.loads(l) for l in (base / "out" / "pt_eval_v5.jsonl").read_text().splitlines()]
    meta = {m["eval_id"]: m for m in map(json.loads, (base / "out" / "pt_eval_v5_meta.jsonl").read_text().splitlines())}
    records = []
    for c in cases:
        m = meta[c["eval_id"]]
        if c["ground_truth_row_ids"]:     # a perfect answer: key code, key rate, figure cited
            records.append({"eval_id": c["eval_id"], "n_rows_gt": len(c["ground_truth_row_ids"]),
                            "codes_pred": c["ground_truth_codes"], "rates_pred": [m["rate"]],
                            "cash_pred": [], "rates": {"cited": [m["rate"]]}})
        else:                             # silent on clarify/abstain
            records.append({"eval_id": c["eval_id"], "n_rows_gt": 0, "rates": {"cited": []}})
    scored = v5_ci.score(records, base / "out")
    assert len(scored) == len(cases) and all(ok for *_, ok in scored.values())
    records[0]["rates_pred"] = [0.01]     # the price the runner looks for is gone
    assert not v5_ci.score(records, base / "out")[records[0]["eval_id"]][2]
    assert "| total |" in v5_ci.table(scored, reps=200)
