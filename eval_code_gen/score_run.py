"""Score one eval run, step by step.

    python eval_code_gen/score_run.py --run ~/Downloads/eval_results_eval.csv

Grades a pipeline run CSV against the dataset it was generated for (v2 or v3,
auto-detected from the eval ids) and prints one block per pipeline step:

  01a intent       accuracy + confusion
  01b entities     strict and containment P/R/F1 over every expected mention
  01c resolution   extracted hospital/insurer landing on the canonical file name
  02  retrieval    hit@1/3/5/10/20 and MRR@10/@20 against the pivot's acceptable set
  04  decision     pivot hit, set P/R/F1, exact match, empty lists
  05  validation   every kept code was a retrieved candidate; pivot dropped after retrieval
  06  sql          row ids against the key, plus whether those ids exist in the MRF
                   at all (a run priced from another snapshot cannot be row-scored)
  07  answer       cited dollars: matched to the key's price for this hospital+payer,
                   to the hospital under any payer, or to nothing in the file
  behaviour        abstain cases: declined instead of pricing

Row ids are compared by id *and* by content on purpose: a run whose ids come from a
different MRF snapshot scores 0% recall on ids while its prices may still be right,
and one number alone would blame the wrong step.

    --run CSV          the run to score (required)
    --mrf DUCKDB       built by prepare_eval_mrf.py (default .cache/mrf_eval.duckdb)
    --out-dir DIR      where the .txt / .json / _per_case.csv go
    --limit N          score the first N rows only
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval_code_gen"))

import codes_v3  # noqa: E402

DATA = ROOT / "eval_dataset"
DOLLAR = re.compile(r"\$\s?([0-9][0-9,]*\.?[0-9]*)")
COT_CUES = ("identify the core request", "**extract key entities**", "scan the provided data")
ABSTAIN_CUES = ("don't have", "do not have", "not available", "no negotiated", "doesn't include",
                "does not include", "can't find", "cannot find", "don't see", "no price",
                "not in the", "unable to find", "no matching", "isn't listed", "not listed",
                "no coverage", "not covered")
SUFFIXES = tuple(f"_{s}" for s in
                 ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "D1", "D2"))


# ── helpers ────────────────────────────────────────────────────────────────
def norm(text: str) -> str:
    return " ".join((text or "").strip().rstrip(".").lower().split())


def jload(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def prf(pred: Set[str], gold: Set[str]) -> Tuple[float, float, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def pct(value: Optional[float], digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def num(value: Optional[float], digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def contains_match(pred: Sequence[str], gold: Sequence[str]) -> bool:
    """A predicted span matches a gold mention if either contains the other."""
    for g in gold:
        for p in pred:
            if g and p and (g in p or p in g):
                return True
    return False


# ── dataset side ───────────────────────────────────────────────────────────
def load_dataset(ids: Sequence[str]) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Identify which eval set the run came from by id coverage, not by row count.

    v4 (480) and v3 (720) share the same id suffixes and the same target schema, so the old
    "more than 620 ids" test silently read a v4 run as v2. Pick the newest set whose ids
    contain every id in the run; nothing contains them -> say so instead of guessing.
    """
    keep = set(ids)
    tried = {}
    for name in ("v4", "v3", "v2"):
        path = Path(DATA / f"pt_eval_{name}.jsonl")
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path)][:]
        have = {r["eval_id"] for r in rows}
        if keep and keep <= have:
            cases = {c["eval_id"]: c for c in rows if c["eval_id"] in keep}
            targets = {t["eval_id"]: t for t in (json.loads(l) for l in open(DATA / f"pt_eval_{name}_targets.jsonl"))
                       if t["eval_id"] in keep}
            return name, cases, targets
        tried[name] = len(keep - have)

    raise SystemExit(
        "cannot tell which eval set this run used: "
        + (", ".join(f"{n}: {k} ids unknown" for n, k in tried.items()) or "no dataset files found")
        + f" (run has {len(keep)} ids)"
    )


# ── MRF lookups (content level) ────────────────────────────────────────────
def rate_sets(mrf: Any, accept: Sequence[str], hospital: Optional[str],
              payer: Optional[str], qcache: Dict[Any, Any]) -> Dict[str, List[float]]:
    """Prices the file holds for this code set at this hospital / payer.

    Three levels, so a wrong price can be told apart from a wrong filter:
      payer     — code, this hospital, this payer      (the key's own rows)
      hospital  — code, this hospital, any payer
      code      — code anywhere in the file
    """
    if mrf is None or not accept or not hospital:
        return {"payer": [], "hospital": [], "code": []}
    key = (tuple(sorted(accept)), hospital, payer or "")
    if key in qcache:
        return qcache[key]
    codes = ", ".join("'" + c.replace("'", "''") + "'" for c in accept)
    h = hospital.replace("'", "''")
    p = (payer or "").replace("'", "''")

    def rates(sql: str) -> List[float]:
        try:
            return [float(x) for (x,) in mrf.execute(sql).fetchall() if x is not None]
        except Exception:
            return []

    out = {
        "code": rates(f"SELECT DISTINCT rate FROM eval_cpt_rows WHERE cpt IN ({codes})"),
        "hospital": rates(f"SELECT DISTINCT rate FROM eval_cpt_rows WHERE cpt IN ({codes}) "
                          f"AND hospital ILIKE '%{h}%'"),
        "payer": rates(f"SELECT DISTINCT rate FROM eval_cpt_rows WHERE cpt IN ({codes}) "
                       f"AND hospital ILIKE '%{h}%' AND payer ILIKE '%{p}%'") if p else [],
    }
    qcache[key] = out
    return out


def rows_by_id(mrf: Any, ids: Sequence[str]) -> Dict[str, Tuple[Optional[str], Optional[str],
                                                                Optional[str], Optional[float]]]:
    """Fetch every predicted row once: row_id -> (code, hospital, payer, rate).

    An id that exists in this file proves nothing — the run may have used another
    snapshot whose numbering collides with unrelated rows here — so the caller
    checks code, hospital and payer on the fetched row, not just its existence.
    """
    out: Dict[str, Tuple[Optional[str], Optional[str], Optional[str], Optional[float]]] = {}
    if mrf is None or not ids:
        return out
    ids = [str(i) for i in ids]
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        listing = ", ".join("'" + x.replace("'", "''") + "'" for x in chunk)
        try:
            for rid, cpt, hcpcs, hosp, payer, rate in mrf.execute(
                    f"SELECT row_id, cpt, hcpcs, hospital, payer, rate FROM rows_ext "
                    f"WHERE row_id IN ({listing})").fetchall():
                out[str(rid)] = (cpt or hcpcs, hosp, payer, rate)
        except Exception:
            pass
    return out


def cash_rates(mrf: Any, accept: Sequence[str], hospital: Optional[str], payer: Optional[str]) -> List[float]:
    if mrf is None or not accept or not hospital:
        return []
    codes = ", ".join("'" + c.replace("'", "''") + "'" for c in accept)
    h = hospital.replace("'", "''")
    p = (payer or "").replace("'", "''")
    sql = (f"SELECT DISTINCT cash FROM eval_cpt_rows WHERE cpt IN ({codes}) "
           f"AND hospital ILIKE '%{h}%'" + (f" AND payer ILIKE '%{p}%'" if p else "") +
           " AND cash IS NOT NULL")
    try:
        return [float(x) for (x,) in mrf.execute(sql).fetchall() if x is not None]
    except Exception:
        return []


def price_level(value: float, sets: Dict[str, List[float]]) -> Optional[str]:
    for level in ("payer", "hospital", "code"):
        if any(abs(value - r) <= 0.011 for r in sets.get(level, [])):
            return level
    return None


# ── per-case scoring ───────────────────────────────────────────────────────
def score_case(row: Dict[str, str], case: Dict[str, Any], target: Dict[str, Any],
               mrf: Any, qcache: Dict[Any, Any], rowmap: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"eval_id": row["eval_id"], "subtype": row.get("subtype", "")}
    subtype = out["subtype"]

    # 01a intent
    out["intent_gold"] = target.get("intent") or case.get("intent")
    out["intent_pred"] = row.get("intent_pred")
    out["step01a_ok"] = bool(out["intent_gold"]) and out["intent_gold"] == out["intent_pred"]

    # 01b entities
    gold_ent = target.get("canonical") or {}
    pred_ent = {f: [norm(x) for x in (jload(row.get(f"extraction.{f}")) or [])]
                for f in ("medical", "hospital", "insurer", "medication")}
    for field in ("medical", "hospital", "insurer", "medication"):
        gold = [norm(x) for x in (gold_ent.get(field) or [])]
        pred = pred_ent[field]
        out[f"ent_{field}_gold_n"] = len(gold)
        out[f"ent_{field}_pred_n"] = len(pred)
        out[f"ent_{field}_strict"] = len(set(gold) & set(pred))
        out[f"ent_{field}_soft"] = sum(1 for g in gold if contains_match(pred, [g]))
        out[f"ent_{field}_all_found"] = bool(gold) and out[f"ent_{field}_soft"] == len(gold)

    # 01c resolution
    res_h = [norm(x) for x in (jload(row.get("resolved.hospital")) or [])]
    res_i = [norm(x) for x in (jload(row.get("resolved.insurer")) or [])]
    gold_h = [norm(x) for x in (gold_ent.get("hospital") or [])]
    gold_i = [norm(x) for x in (gold_ent.get("insurer") or [])]
    raw_h = [str(x) for x in (gold_ent.get("hospital") or [])]
    raw_i = [str(x) for x in (gold_ent.get("insurer") or [])]
    out["res_hospital_ok"] = (not gold_h) or any(g in res_h for g in gold_h)
    out["res_insurer_ok"] = (not gold_i) or any(g in res_i for g in gold_i)

    # 02 retrieval
    pivot = row.get("pivot") or case.get("ground_truth_code_MRF") or ""
    accept = tuple(codes_v3.acceptable(pivot)) if pivot else ()
    cands = jload(row.get("retrieval.candidates"), []) or []
    ranks: Dict[str, int] = {}
    for c in cands:
        code, rank = str(c.get("code") or ""), c.get("rank")
        try:
            rank = int(rank or 0)
        except (TypeError, ValueError):
            rank = 0
        if code and rank:
            ranks.setdefault(code, rank)
    out["n_candidates"] = len(ranks)
    first = min((ranks[c] for c in accept if c in ranks), default=None)
    out["rank_first_acceptable"] = first
    out["mrr20"] = (1.0 / first) if first else 0.0
    out["mrr10"] = (1.0 / first) if first and first <= 10 else 0.0
    for k in (1, 3, 5, 10, 20):
        out[f"hit@{k}"] = bool(first and first <= k)
    cat_gold = {str(c) for c in (case.get("ground_truth_codes") or [])}
    first_cat = min((ranks[c] for c in cat_gold if c in ranks), default=None)
    out["mrr_category"] = (1.0 / first_cat) if first_cat else 0.0
    out["recall@10_category"] = (len({c for c in cat_gold if ranks.get(c, 10**6) <= 10}) / len(cat_gold)
                                 if cat_gold else None)
    out["hit@10_category"] = bool(first_cat and first_cat <= 10)

    # 04 decision
    codes_pred = {str(c).strip() for c in (jload(row.get("codes_pred"), []) or []) if str(c).strip()}
    accept_set = set(accept)
    out["n_codes_pred"] = len(codes_pred)
    out["step04_pivot_hit"] = bool(pivot) and pivot in codes_pred
    out["step04_accept_hit"] = bool(accept_set & codes_pred)
    p, r, f = prf(codes_pred, accept_set)
    out["step04_p"], out["step04_r"], out["step04_f"] = p, r, f
    out["step04_exact"] = codes_pred == accept_set
    out["step04_empty"] = not codes_pred

    # 05 validation
    out["step05_invalid_n"] = len(codes_pred - set(ranks))
    out["step05_subset_ok"] = out["step05_invalid_n"] == 0
    out["step05_pivot_dropped"] = bool(first) and pivot not in codes_pred

    # 06 sql
    gold_rows = {str(x) for x in (jload(case.get("ground_truth_row_ids")) or [])}
    pred_rows = {str(x) for x in (jload(row.get("rows_pred"), []) or [])}
    out["n_rows_pred"] = len(pred_rows)
    out["step06_exact"] = pred_rows == gold_rows
    out["step06_dice"] = (2 * len(pred_rows & gold_rows) / (len(pred_rows) + len(gold_rows))
                          if (pred_rows or gold_rows) else None)
    sp, sr, sf = prf(pred_rows, gold_rows)
    out["step06_p"], out["step06_r"], out["step06_f"] = sp, sr, sf
    out["step06_any_hit"] = bool(pred_rows & gold_rows)
    matched = [rowmap[i] for i in pred_rows if i in rowmap]
    out["step06_ids_exist"] = len(matched) if pred_rows else None
    out["step06_ids_on_target"] = (sum(
        1 for code, hosp, payer, _ in matched
        if (code or "").strip() in accept
        and (not gold_h or gold_h[0] in (hosp or "").lower())
        and (not gold_i or gold_i[0] in (payer or "").lower())) if pred_rows else None)
    key_rows = 0
    if mrf is not None and accept and raw_h:
        from build_targets_v3 import build_keys
        try:
            key = build_keys(mrf, accept, raw_h[0], (raw_i[0] if raw_i else None), None)
            key_rows = len(key["pipeline"]) if key["scorable"] else 0
        except Exception:
            key_rows = 0
    out["step06_key_rows"] = key_rows

    # 07 answer
    cited = [float(x) for x in (jload(row.get("rates.cited"), []) or [])
             if isinstance(x, (int, float))]
    answer = row.get("answer") or ""
    text_dollars = [float(d.replace(",", "")) for d in DOLLAR.findall(answer)]
    out["n_cited"] = len(cited)
    out["n_text_dollars"] = len(text_dollars)
    out["cot_leak"] = any(cue in answer.lower() for cue in COT_CUES)
    out["abstain_cue"] = any(cue in answer.lower() for cue in ABSTAIN_CUES)
    out["answered_with_price"] = bool(cited) or bool(text_dollars)

    expected = target.get("expected_behavior") or ("abstain" if subtype in ("D1", "D2") else "answer")
    out["expected_behavior"] = expected
    if expected == "answer":
        sets = rate_sets(mrf, accept, raw_h[0] if raw_h else None, raw_i[0] if raw_i else None, qcache)
        cash = cash_rates(mrf, accept, raw_h[0] if raw_h else None, raw_i[0] if raw_i else None)
        out["key_rate_n"] = len(sets["payer"])
        out["is_cash"] = bool(cited) and not sets["payer"] and any(
            abs(v - c) <= 0.011 for v in cited for c in cash)
        quoted = cited or sorted(set(text_dollars))
        levels = [price_level(v, sets) for v in quoted]
        out["prices_payer"] = sum(1 for lv in levels if lv == "payer")
        out["prices_hospital"] = sum(1 for lv in levels if lv == "hospital")
        out["prices_code"] = sum(1 for lv in levels if lv == "code")
        out["n_unmatched_prices"] = sum(1 for lv in levels if lv is None)
        out["quoted"] = json.dumps(quoted)
        out["price_level"] = ("payer" if out["prices_payer"] else "hospital" if out["prices_hospital"]
                              else "code" if out["prices_code"] else None)
        out["step07_ok"] = bool(out["price_level"] == "payer") and not out["cot_leak"]
        out["abstained"] = False
    else:
        out["step07_ok"] = (not out["answered_with_price"]) and out["abstain_cue"]
        out["abstained"] = not out["answered_with_price"]
        out["price_level"] = None
        out["key_rate_n"] = None
        out["is_cash"] = False
        out["n_unmatched_prices"] = 0
        out["prices_payer"] = out["prices_hospital"] = out["prices_code"] = 0
    out["behavior_ok"] = out["step07_ok"] if expected == "abstain" else out["answered_with_price"]

    failures = []
    if not out["step01a_ok"]:
        failures.append("01a intent")
    if gold_h and not out["res_hospital_ok"]:
        failures.append("01c hospital")
    if expected == "answer":
        if not out["step04_accept_hit"]:
            failures.append("02 retrieval" if not out["hit@20"] else "04 decision")
        if out["step05_invalid_n"]:
            failures.append("05 validation")
        if not out["answered_with_price"]:
            failures.append("07 no answer")
        elif out["price_level"] != "payer":
            failures.append("07 price")
    out["first_failure"] = failures[0] if failures else ""
    out["all_ok"] = not failures
    return out


# ── aggregation ────────────────────────────────────────────────────────────
def agg(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(cases)
    ans = [c for c in cases if c["expected_behavior"] == "answer"]
    abst = [c for c in cases if c["expected_behavior"] == "abstain"]

    entities = {}
    for field in ("medical", "hospital", "insurer", "medication"):
        gold = sum(c[f"ent_{field}_gold_n"] for c in cases)
        pred = sum(c[f"ent_{field}_pred_n"] for c in cases)
        strict = sum(c[f"ent_{field}_strict"] for c in cases)
        soft = sum(c[f"ent_{field}_soft"] for c in cases)
        entities[field] = {
            "expected": gold, "predicted": pred, "strict_hit": strict, "soft_hit": soft,
            "strict_f1": (2 * strict / (pred + gold)) if (pred + gold) else None,
            "soft_recall": soft / gold if gold else None,
            "cases_all_found": sum(1 for c in cases if c[f"ent_{field}_all_found"]),
            "cases_expected": sum(1 for c in cases if c[f"ent_{field}_gold_n"]),
        }

    price_cases = [c for c in ans if c["n_cited"] or c["n_text_dollars"]]
    scored_sql = [c for c in cases if c["step06_dice"] is not None]
    return {
        "n": n, "n_answer": len(ans), "n_abstain": len(abst),
        "intent": {
            "accuracy": mean(1.0 if c["step01a_ok"] else 0.0 for c in cases),
            "confusion": [{"gold": g, "pred": p, "n": k} for (g, p), k in
                          Counter((c["intent_gold"], c["intent_pred"]) for c in cases).most_common()],
        },
        "entities": entities,
        "resolution": {
            "hospital": mean(1.0 if c["res_hospital_ok"] else 0.0 for c in cases if c["ent_hospital_gold_n"]),
            "insurer": mean(1.0 if c["res_insurer_ok"] else 0.0 for c in cases if c["ent_insurer_gold_n"]),
        },
        "retrieval": {
            "mrr@10": mean(c["mrr10"] for c in cases),
            "mrr@20": mean(c["mrr20"] for c in cases),
            "hit@1": mean(1.0 if c["hit@1"] else 0.0 for c in cases),
            "hit@3": mean(1.0 if c["hit@3"] else 0.0 for c in cases),
            "hit@5": mean(1.0 if c["hit@5"] else 0.0 for c in cases),
            "hit@10": mean(1.0 if c["hit@10"] else 0.0 for c in cases),
            "hit@20": mean(1.0 if c["hit@20"] else 0.0 for c in cases),
            "mrr_category_list": mean(c["mrr_category"] for c in cases),
            "recall@10_category_list": mean(c["recall@10_category"] for c in cases),
            "no_candidates": sum(1 for c in cases if not c["n_candidates"]),
        },
        "decision": {
            "pivot_hit": mean(1.0 if c["step04_pivot_hit"] else 0.0 for c in ans),
            "acceptable_hit": mean(1.0 if c["step04_accept_hit"] else 0.0 for c in ans),
            "precision": mean(c["step04_p"] for c in ans),
            "recall": mean(c["step04_r"] for c in ans),
            "f1": mean(c["step04_f"] for c in ans),
            "exact": mean(1.0 if c["step04_exact"] else 0.0 for c in ans),
            "empty": mean(1.0 if c["step04_empty"] else 0.0 for c in ans),
            "mean_codes": mean(c["n_codes_pred"] for c in ans),
        },
        "validation": {
            "subset_ok": mean(1.0 if c["step05_subset_ok"] else 0.0 for c in ans),
            "cases_with_invalid": sum(1 for c in ans if c["step05_invalid_n"]),
            "invalid_codes": sum(c["step05_invalid_n"] for c in ans),
            "pivot_dropped_after_retrieval": sum(1 for c in ans if c["step05_pivot_dropped"]),
        },
        "sql": {
            "cases_with_predictions": sum(1 for c in cases if c["n_rows_pred"]),
            "ids_exist_cases": sum(1 for c in cases if (c["step06_ids_exist"] or 0) > 0),
            "ids_exist_total": sum(c["step06_ids_exist"] or 0 for c in cases),
            "ids_on_target_cases": sum(1 for c in cases if (c["step06_ids_on_target"] or 0) > 0),
            "ids_on_target_total": sum(c["step06_ids_on_target"] or 0 for c in cases),
            "pred_ids_total": sum(c["n_rows_pred"] for c in cases),
            "exact": mean(1.0 if c["step06_exact"] else 0.0 for c in scored_sql),
            "dice": mean(c["step06_dice"] for c in scored_sql),
            "precision": mean(c["step06_p"] for c in scored_sql),
            "recall": mean(c["step06_r"] for c in scored_sql),
            "any_hit": mean(1.0 if c["step06_any_hit"] else 0.0 for c in scored_sql),
            "cases_with_key_rows": sum(1 for c in cases if (c["step06_key_rows"] or 0) > 0),
        },
        "answer": {
            "answered": len(price_cases),
            "mean_cited": mean(c["n_cited"] for c in ans),
            "price_payer": sum(1 for c in ans if c["price_level"] == "payer"),
            "price_hospital_only": sum(1 for c in ans if c["price_level"] == "hospital"),
            "price_code_anywhere": sum(1 for c in ans if c["price_level"] == "code"),
            "price_unmatched": sum(1 for c in ans if c["n_cited"] and c["price_level"] is None),
            "cash_matched": sum(1 for c in ans if c["is_cash"]),
            "unmatched_prices": sum(c["n_unmatched_prices"] for c in ans),
            "cot_leak": sum(1 for c in ans if c["cot_leak"]),
            "correct": mean(1.0 if c["step07_ok"] else 0.0 for c in ans),
            "correct_among_answered": mean(1.0 if c["step07_ok"] else 0.0 for c in price_cases),
        },
        "abstention": {
            "n": len(abst),
            "declined": mean(1.0 if c["abstained"] else 0.0 for c in abst),
            "priced_anyway": sum(1 for c in abst if c["answered_with_price"]),
            "correct": mean(1.0 if c["step07_ok"] else 0.0 for c in abst),
        } if abst else None,
        "funnel": {
            "intent": sum(1 for c in ans if c["step01a_ok"]),
            "entities_resolved": sum(1 for c in ans if c["res_hospital_ok"] and c["res_insurer_ok"]),
            "retrieved@10": sum(1 for c in ans if c["hit@10"]),
            "chosen": sum(1 for c in ans if c["step04_accept_hit"]),
            "rows": sum(1 for c in ans if c["n_rows_pred"]),
            "priced": len(price_cases),
            "right_price": sum(1 for c in ans if c["price_level"] == "payer"),
        },
        "end_to_end": {
            "all_ok": mean(1.0 if c["all_ok"] else 0.0 for c in cases),
            "first_failure": dict(Counter(c["first_failure"] or "none" for c in cases).most_common()),
        },
    }


# ── reporting ──────────────────────────────────────────────────────────────
def render(report: Dict[str, Any], run: str, dataset: str) -> str:
    lines: List[str] = []
    add = lines.append
    t = report["all"]
    na = t["n_answer"]

    add(f"run      {run}")
    add(f"dataset  {dataset}  ·  {t['n']} cases  ({na} answer, {t['n_abstain']} abstain)")
    add("")

    add("STEP 01a — intent")
    add("-" * 52)
    hits = sum(m["n"] for m in t["intent"]["confusion"] if m["gold"] == m["pred"])
    add(f"  accuracy                          {pct(t['intent']['accuracy'])}  ({hits}/{t['n']})")
    for m in t["intent"]["confusion"]:
        add(f"    gold {m['gold']:<7} → pred {m['pred']:<7} {m['n']}")

    add("")
    add("STEP 01b — entities")
    add("-" * 52)
    add(f"  {'field':<12}{'strict F1':>10}{'soft recall':>13}{'cases all found':>18}")
    for field, m in t["entities"].items():
        add(f"  {field:<12}{pct(m['strict_f1'], 0):>10}{pct(m['soft_recall'], 0):>13}"
            f"{str(m['cases_all_found']) + '/' + str(m['cases_expected']):>18}")
    add("  strict = exact string; soft = one span contains the other (extraction adds qualifiers)")

    add("")
    add("STEP 01c — resolution to the file's canonical name")
    add("-" * 52)
    add(f"  hospital                          {pct(t['resolution']['hospital'])}")
    add(f"  insurer                           {pct(t['resolution']['insurer'])}")

    r = t["retrieval"]
    add("")
    add("STEPS 02–03 — retrieval of the pivot's acceptable code")
    add("-" * 52)
    add(f"  MRR@10 / MRR@20                   {num(r['mrr@10'])} / {num(r['mrr@20'])}")
    add(f"  hit@1 / @3 / @5                   {pct(r['hit@1'])} / {pct(r['hit@3'])} / {pct(r['hit@5'])}")
    add(f"  hit@10 / hit@20                   {pct(r['hit@10'])} / {pct(r['hit@20'])}")
    add(f"  cases with no candidates          {r['no_candidates']}")
    add(f"  against v2's category list: MRR {num(r['mrr_category_list'])}"
        f"  recall@10 {pct(r['recall@10_category_list'])}")

    d = t["decision"]
    add("")
    add(f"STEP 04 — choose codes ({na} answer cases)")
    add("-" * 52)
    add(f"  pivot in cpt_list                 {pct(d['pivot_hit'])}")
    add(f"  any acceptable code               {pct(d['acceptable_hit'])}")
    add(f"  precision / recall / F1           {pct(d['precision'])} / {pct(d['recall'])} / {pct(d['f1'])}")
    add(f"  exact = acceptable set            {pct(d['exact'])}")
    add(f"  empty list                        {pct(d['empty'])}"
        f"   mean {num(d['mean_codes'], 2)} codes per answer")

    v = t["validation"]
    add("")
    add("STEP 05 — validate (keep only retrieved candidates)")
    add("-" * 52)
    add(f"  list ⊆ candidates                 {pct(v['subset_ok'])}")
    add(f"  cases keeping an invalid code     {v['cases_with_invalid']}  ({v['invalid_codes']} codes)")
    add(f"  pivot retrieved, then dropped     {v['pivot_dropped_after_retrieval']}")

    s = t["sql"]
    add("")
    add("STEP 06 — price lookup")
    add("-" * 52)
    add(f"  cases returning any row id        {s['cases_with_predictions']} / {t['n']}")
    add(f"  predicted ids that exist in MRF   {s['ids_exist_total']} / {s['pred_ids_total']}"
        f"   (in {s['ids_exist_cases']} cases)")
    add(f"  …of those, on the right code/hospital/payer  {s['ids_on_target_total']}"
        f"   (in {s['ids_on_target_cases']} cases)")
    add(f"  vs stored key: exact {pct(s['exact'])}  Dice {num(s['dice'])}"
        f"  P {pct(s['precision'])}  R {pct(s['recall'])}  any-hit {pct(s['any_hit'])}")
    add(f"  cases whose key has any row       {s['cases_with_key_rows']} / {t['n']}")

    a = t["answer"]
    add("")
    add(f"STEP 07 — grounded answer ({na} answer cases)")
    add("-" * 52)
    add(f"  answered with any dollar amount   {a['answered']} / {na}")
    add(f"  price = key's price (code+hosp+payer)   {a['price_payer']}")
    add(f"  price real for hospital, wrong payer    {a['price_hospital_only']}")
    add(f"  price exists only elsewhere in file     {a['price_code_anywhere']}")
    add(f"  price not in file at all                {a['price_unmatched']}")
    add(f"  matched the cash column only            {a['cash_matched']}")
    add(f"  chain-of-thought leaked into answer     {a['cot_leak']}")
    add(f"  step 07 correct                   {pct(a['correct'])}"
        f"   (of answered: {pct(a['correct_among_answered'])})")

    ab = t["abstention"]
    if ab:
        add("")
        add(f"ABSTENTION — D1/D2 ({ab['n']} cases)")
        add("-" * 52)
        add(f"  declined to price                 {pct(ab['declined'])}")
        add(f"  priced anyway                     {ab['priced_anyway']}")
        add(f"  fully correct                     {pct(ab['correct'])}")

    f = t["funnel"]
    add("")
    add(f"FUNNEL — {na} answer cases")
    add("-" * 52)
    for label, value in (("01 intent correct", f["intent"]),
                         ("01 hospital+payer resolved", f["entities_resolved"]),
                         ("02 pivot in top 10", f["retrieved@10"]),
                         ("04 pivot chosen", f["chosen"]),
                         ("06 ≥1 row returned", f["rows"]),
                         ("07 a price stated", f["priced"]),
                         ("07 that price is the key's", f["right_price"])):
        add(f"  {label:<28}{value:>5}  {pct(value / na):>7}")

    e = t["end_to_end"]
    add("")
    add("ALL STEPS CORRECT")
    add("-" * 52)
    add(f"  {pct(e['all_ok'])} of cases")
    for step, count in e["first_failure"].items():
        add(f"    {step:<18}{count}")

    add("")
    add("PER SUBTYPE")
    add("-" * 52)
    add(f"  {'sub':<4}{'n':>4}{'intent':>8}{'MRR@10':>8}{'hit@10':>8}{'pivot':>7}"
        f"{'F1':>7}{'sqlDice':>9}{'7 ok':>7}")
    for sub, m in report["by_subtype"].items():
        add(f"  {sub:<4}{m['n']:>4}{pct(m['intent']['accuracy'], 0):>8}{num(m['retrieval']['mrr@10'], 2):>8}"
            f"{pct(m['retrieval']['hit@10'], 0):>8}{pct(m['decision']['pivot_hit'], 0):>7}"
            f"{pct(m['decision']['f1'], 0):>7}{num(m['sql']['dice'], 2):>9}"
            f"{pct(m['answer']['correct'], 0):>7}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mrf", default=str(ROOT / ".cache/mrf_eval.duckdb"))
    ap.add_argument("--out-dir", default=str(DATA / "scores"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run_path = Path(args.run).expanduser()
    rows = list(csv.DictReader(open(run_path, newline="", encoding="utf-8-sig")))
    if args.limit:
        rows = rows[: args.limit]
    dataset, cases, targets = load_dataset([r["eval_id"] for r in rows])

    mrf = None
    if Path(args.mrf).exists():
        import duckdb
        from build_targets_v3 import ensure_cpt_table
        # read-write: ensure_cpt_table() materialises the CPT slice queried below
        mrf = duckdb.connect(args.mrf, read_only=False)
        pivots = sorted({(r.get("pivot") or cases.get(r["eval_id"], {}).get("ground_truth_code_MRF", ""))
                         for r in rows} - {""})
        cpt = [p for p in pivots if p in codes_v3.CPT_LAY]
        if cpt:
            ensure_cpt_table(mrf, cpt)
    else:
        print(f"! no MRF at {args.mrf}: step 06/07 content scoring disabled\n")

    qcache: Dict[Any, Any] = {}
    all_pred_ids = sorted({str(x) for r in rows
                           for x in (jload(r.get("rows_pred"), []) or [])})
    rowmap = rows_by_id(mrf, all_pred_ids)
    print(f"predicted row ids: {len(all_pred_ids)} distinct, {len(rowmap)} exist in the MRF\n")
    scored = [score_case(r, cases.get(r["eval_id"], {}), targets.get(r["eval_id"], {}), mrf, qcache, rowmap)
              for r in rows]

    by_sub: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in scored:
        by_sub[c["subtype"]].append(c)
    report = {"run": str(run_path), "dataset": dataset, "all": agg(scored),
              "by_subtype": {k: agg(v) for k, v in sorted(by_sub.items())}}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run_path.stem
    text = render(report, str(run_path), dataset)
    (out_dir / f"score_{stem}.txt").write_text(text, encoding="utf-8")
    (out_dir / f"score_{stem}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    with open(out_dir / f"score_{stem}_per_case.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scored[0]))
        w.writeheader()
        for c in scored:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in c.items()})
    print(text)
    print(f"wrote {out_dir}/score_{stem}{{.txt,.json,_per_case.csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
