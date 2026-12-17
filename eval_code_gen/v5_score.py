#!/usr/bin/env python3
"""Quality report for a built v5 set: naturalness scores and field-faithfulness flags.

It never rewrites a question. The questions and keys come from build_eval_v5.py and
stay byte-identical; this script only judges them, so a score can change from run to
run without touching the answer key.

Two layers:

  deterministic  every case, no model: each stated field is in the text verbatim,
                 each withheld field is absent, a code appears iff the case states
                 one, no dollar figure.
  validator      one LLM call per case on any OpenAI-compatible endpoint (vLLM on
                 Colab by default): naturalness 1-5, flags, a one-line reason, the
                 facts read back, and a multiple-choice pick of the service among
                 the code's category neighbours. JSON is enforced with the
                 endpoint's json_schema response format; temperature 0, fixed seed.

    # deterministic only (laptop is fine: no model)
    python3 eval_code_gen/v5_score.py --set eval_dataset/v5_pilot --no-llm
    # with the validator (run where the model is served, e.g. the Colab VM)
    python3 eval_code_gen/v5_score.py --set eval_dataset/v5_pilot \
        --base-url http://127.0.0.1:8000/v1 --model NousResearch/Hermes-4-14B \
        --revision d6ce765c8b83f847357b98254be079afa0c6ca76

Every response is cached under the set (v5_quality_cache.jsonl, keyed by model,
revision and prompt hash), so the report rebuilds offline and byte-identically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import codes_v3  # noqa: E402
from categories import CATEGORIES, load_catalog  # noqa: E402

PROMPT = _HERE / "v5_prompts" / "validator.txt"
THRESHOLD = 3          # naturalness below this is "low" (the paper's rewrite trigger)
FLAGS = ("awkward_grammar", "template_like", "duplicated_phrase", "garbled_name",
         "contains_price", "multiple_questions", "not_a_question", "unclear_service",
         "unclear_hospital", "unclear_insurer")
SCHEMA = {
    "type": "object",
    "properties": {
        "naturalness": {"type": "integer", "minimum": 1, "maximum": 5},
        "flags": {"type": "array", "items": {"type": "string", "enum": list(FLAGS)}},
        "explanation": {"type": "string"},
        "hospital": {"type": ["string", "null"]},
        "insurer": {"type": ["string", "null"]},
        "plan": {"type": ["string", "null"]},
        "cpt_code": {"type": ["string", "null"]},
        "asks_for_price": {"type": "boolean"},
        "service_choice": {"type": "string"},
    },
    "required": ["naturalness", "flags", "explanation", "hospital", "insurer", "plan",
                 "cpt_code", "asks_for_price", "service_choice"],
}
DOLLAR_RX = re.compile(r"\$\s?\d|\b\d[\d,.]*\s*(?:dollars|usd)\b", re.I)
CODE_RX = re.compile(r"\b\d{4}[0-9A-Z]\b")
SETTING_WORDS = ("inpatient", "outpatient")


def load_set(directory: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    read = lambda n: [json.loads(l) for l in (directory / n).read_text(encoding="utf-8").splitlines() if l]
    meta = {m["eval_id"]: m for m in read("pt_eval_v5_meta.jsonl")}
    targets = {t["eval_id"]: t for t in read("pt_eval_v5_targets.jsonl")}
    return [(c, meta[c["eval_id"]], targets[c["eval_id"]]) for c in read("pt_eval_v5.jsonl")]


# ── deterministic layer ─────────────────────────────────────────────────────
def deterministic_flags(case: Dict[str, Any], m: Dict[str, Any]) -> List[str]:
    """What the text must and must not say, given the case's own record."""
    q = case["eval_query"]
    low = q.lower()
    flags = []
    if DOLLAR_RX.search(q):
        flags.append("dollar_figure_in_question")
    hospital = case["ground_truth_hospital_name"]
    spoken = m.get("alias_used") if m["subtype"] == "B4" else hospital
    if hospital and spoken.lower() not in low:
        flags.append("hospital_not_stated")
    if m["subtype"] == "B4" and hospital and hospital.lower() in low:
        flags.append("canonical_hospital_in_alias_case")
    payer = case["ground_truth_insurance_provider"]
    if payer and payer.lower() not in low:
        flags.append("payer_not_stated")
    if m.get("plan") and m["plan"].lower() not in low:
        flags.append("plan_not_stated")
    withheld = m.get("withheld_field")
    if withheld == "plan" and m.get("plan"):
        flags.append("withheld_plan_keyed")
    pivot = m.get("pivot_code")
    codes_in_text = set(CODE_RX.findall(q))
    if m.get("code_mention") in ("stated", "code_only"):
        if pivot not in codes_in_text:
            flags.append("stated_code_missing")
    elif codes_in_text:
        flags.append("unexpected_code_in_text")
    if m.get("code_mention") == "described" and pivot:
        lay = codes_v3.CPT_LAY.get(pivot, "").lower()
        clinical = " ".join(str(m.get("descriptor") or "").strip().rstrip(".").lower().split())
        if lay not in low and (not clinical or clinical not in low):
            flags.append("service_phrase_missing")
    if any(w in low for w in SETTING_WORDS):
        flags.append("setting_stated")          # v4 never states a setting; the key ignores it
    if m.get("expected_behavior", "answer") == "answer" and not case["ground_truth_row_ids"]:
        flags.append("answer_without_key")
    return flags


# ── validator layer ─────────────────────────────────────────────────────────
def service_options(case: Dict[str, Any], m: Dict[str, Any], catalog: Dict[str, str]
                    ) -> Tuple[str, Optional[str], List[str]]:
    """Lettered catalog descriptors: the case's code and up to three neighbours from its
    category, in an order seeded by the eval id. Returns (text, target letter, codes)."""
    pivot = m.get("pivot_code") or m.get("seed_code")
    category = CATEGORIES.get(m.get("category") or "")
    if category is None and pivot:
        category = next((c for c in CATEGORIES.values() if pivot in c.codes), None)
    accept = set(m.get("acceptable_cpt") or ([pivot] if pivot else []))
    pool = sorted(c for c in (category.codes if category else []) if c in catalog and c not in accept)
    rng = random.Random(case["eval_id"])
    codes = rng.sample(pool, min(3, len(pool)))
    target = m.get("pivot_code")
    if target and target in catalog:
        codes.append(target)
    rng.shuffle(codes)
    letters = "ABCD"
    text = "\n".join(f"   {letters[i]}. {catalog[c].strip()}" for i, c in enumerate(codes))
    letter = letters[codes.index(target)] if target in codes else None
    return text, letter, codes


def prompt_for(case, m, catalog) -> Tuple[str, Optional[str], List[str]]:
    options, letter, codes = service_options(case, m, catalog)
    template = PROMPT.read_text(encoding="utf-8")
    return template.format(query=case["eval_query"], options=options or "   (none)"), letter, codes


def chat(base_url: str, model: str, prompt: str, seed: int, timeout: int = 120) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 400, "seed": seed,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "review", "schema": SCHEMA}}}
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def endpoint_info(base_url: str) -> Dict[str, Any]:
    """What the server says it is serving, and its vLLM version when it has one."""
    info: Dict[str, Any] = {}
    base = base_url.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    for url, key in ((base + "/models", "served_models"), (root + "/version", "server_version")):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                data = json.loads(r.read())
            info[key] = [x.get("id") for x in data.get("data", [])] if key == "served_models" else data
        except Exception as exc:  # the report says what it could not learn
            info[key] = f"unavailable: {type(exc).__name__}"
    return info


def match(said: Optional[str], expected: Optional[str]) -> str:
    """ok when the read-back and the expected value contain each other (case-folded)."""
    if not expected:
        return "n/a" if not said else "extra"
    if not said:
        return "missing"
    a, b = said.casefold().strip(" .\"'"), expected.casefold()
    return "ok" if a and (a in b or b in a) else "mismatch"


def judge(case, m, review: Dict[str, Any], letter: Optional[str]) -> Dict[str, Any]:
    hospital = m.get("alias_used") if m["subtype"] == "B4" else case["ground_truth_hospital_name"]
    fields = {
        "hospital": match(review.get("hospital"), hospital),
        "insurer": match(review.get("insurer"), case["ground_truth_insurance_provider"]),
        "plan": match(review.get("plan"), m.get("plan")),
        "cpt_code": ("ok" if (review.get("cpt_code") or "") == m.get("pivot_code") else "mismatch")
        if m.get("code_mention") in ("stated", "code_only")
        else ("extra" if review.get("cpt_code") else "n/a"),
        "service": ("ok" if review.get("service_choice") == letter else "mismatch") if letter
        else ("ok" if review.get("service_choice") in ("none", "unclear") else "mismatch"),
    }
    # A2 personas that blur on purpose are exempt, as in the paper
    exempt = m["subtype"] == "A2" and (m.get("persona_recall") == "low" or m.get("persona_confusion") == "high")
    # a plan read back when the question named none is often the plan-like tail of a
    # payer name; it is reported, not failed
    failing = [k for k, v in fields.items() if v in ("missing", "mismatch")]
    return {"fields": fields, "exempt": exempt, "faithful": exempt or not failing,
            "failing": failing}


def floor(m: Dict[str, Any], score: Optional[int]) -> Tuple[Optional[int], bool]:
    """Precise register is intentional in A0, stated codes and B3's clinical variant:
    those are floored at the threshold rather than marked unnatural (paper rule)."""
    precise = (m["subtype"] == "A0" or m.get("code_mention") == "stated"
               or m.get("variant") == "clinical")
    if score is not None and precise and score < THRESHOLD:
        return THRESHOLD, True
    return score, False


def score_set(directory: Path, base_url: Optional[str], model: Optional[str],
              revision: Optional[str], concurrency: int = 16, seed: int = 13) -> Dict[str, Any]:
    items = load_set(directory)
    catalog = load_catalog()["CPT"]
    cache_path = directory / "v5_quality_cache.jsonl"
    cache = {}
    if cache_path.exists():
        cache = {r["key"]: r["response"] for r in map(json.loads, cache_path.read_text().splitlines()) if r}

    prompts = [prompt_for(c, m, catalog) for c, m, _ in items]
    prompt_sha = hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    keys = [hashlib.sha256(f"{model}|{revision}|{p}".encode()).hexdigest() for p, _, _ in prompts]

    if model:
        todo = [i for i, k in enumerate(keys) if k not in cache]
        if todo and not base_url:
            raise SystemExit(f"{len(todo)} cases are not cached; pass --base-url")

        def call(i: int) -> Tuple[int, str]:
            try:
                return i, chat(base_url, model, prompts[i][0], seed)
            except Exception as exc:
                return i, json.dumps({"_error": f"{type(exc).__name__}: {exc}"})

        with ThreadPoolExecutor(max_workers=concurrency) as pool, cache_path.open("a") as fh:
            for start in range(0, len(todo), 10 * concurrency):   # batches of ten per worker
                for i, text in pool.map(call, todo[start:start + 10 * concurrency]):
                    if "_error" not in text:
                        cache[keys[i]] = text
                        fh.write(json.dumps({"key": keys[i], "eval_id": items[i][0]["eval_id"],
                                             "response": text}) + "\n")

    records = []
    for (case, m, _), (_, letter, codes), key in zip(items, prompts, keys):
        record = {"eval_id": case["eval_id"], "subtype": m["subtype"],
                  "deterministic_flags": deterministic_flags(case, m)}
        if model:
            raw = cache.get(key)
            try:
                review = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                review = None
            if review is None:
                record["validator"] = {"status": "no_response" if raw is None else "unparsed"}
            else:
                score = review.get("naturalness")
                floored, was_floored = floor(m, score if isinstance(score, int) else None)
                record["validator"] = {
                    "status": "ok", "naturalness_raw": score, "naturalness": floored,
                    "floored": was_floored, "flags": sorted(set(review.get("flags") or [])),
                    "explanation": review.get("explanation"),
                    "read_back": {k: review.get(k) for k in ("hospital", "insurer", "plan", "cpt_code",
                                                              "asks_for_price", "service_choice")},
                    "service_options": codes, "service_target": letter,
                    **judge(case, m, review, letter)}
        records.append(record)

    run = {"model": model, "revision": revision, "prompt_sha256": prompt_sha, "seed": seed,
           "temperature": 0, "threshold": THRESHOLD,
           "endpoint": endpoint_info(base_url) if (model and base_url) else None}
    with (directory / "v5_quality.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    (directory / "v5_quality_run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
    (directory / "v5_quality_report.md").write_text(report(items, records, run), encoding="utf-8")
    return {"records": records, "run": run}


# ── report ──────────────────────────────────────────────────────────────────
def report(items, records, run) -> str:
    by_sub: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_sub[r["subtype"]].append(r)
    lines = ["# v5 quality report", "",
             f"Validator: `{run['model'] or 'none (deterministic checks only)'}`"
             + (f" @ `{run['revision']}`" if run.get("revision") else "")
             + f"; prompt sha256 `{run['prompt_sha256'][:12]}`; temperature 0, seed {run['seed']}.", "",
             "| subtype | n | det. flags | naturalness mean (raw) | < 3 raw | floored | faithful | service pick ok | top validator flags |",
             "|---|---|---|---|---|---|---|---|---|"]
    for sub in sorted(by_sub):
        rs = by_sub[sub]
        det = sum(1 for r in rs if r["deterministic_flags"])
        vs = [r["validator"] for r in rs if r.get("validator", {}).get("status") == "ok"]
        raw = [v["naturalness_raw"] for v in vs if isinstance(v["naturalness_raw"], int)]
        mean = f"{sum(raw) / len(raw):.2f}" if raw else "–"
        low = sum(1 for x in raw if x < THRESHOLD)
        flo = sum(1 for v in vs if v["floored"])
        faithful = f"{sum(1 for v in vs if v['faithful'])}/{len(vs)}" if vs else "–"
        svc = f"{sum(1 for v in vs if v['fields']['service'] == 'ok')}/{len(vs)}" if vs else "–"
        top = Counter(f for v in vs for f in v["flags"]).most_common(3)
        lines.append(f"| {sub} | {len(rs)} | {det} | {mean} | {low} | {flo} | {faithful} | {svc} | "
                     + (", ".join(f"{f} {n}" for f, n in top) or "–") + " |")
    missing = sum(1 for r in records if r.get("validator", {}).get("status") not in (None, "ok"))
    if missing:
        lines += ["", f"{missing} cases have no usable validator response (see v5_quality.jsonl)."]

    lines += ["", "## Spot check", "",
              "Three cases per subtype. `key` = row ids in the answer key, `rate` = the seed row's "
              "negotiated rate the runner looks for.", "",
              "| eval_id | state | question | expect | key | rate | nat. | flags / unfaithful fields |",
              "|---|---|---|---|---|---|---|---|"]
    rec = {r["eval_id"]: r for r in records}
    shown: Counter = Counter()
    for case, m, t in items:
        if shown[m["subtype"]] >= 3:
            continue
        shown[m["subtype"]] += 1
        r = rec[case["eval_id"]]
        v = r.get("validator") or {}
        notes = r["deterministic_flags"] + v.get("flags", []) + [f"unfaithful:{f}" for f in v.get("failing", [])]
        q = case["eval_query"].replace("|", "/")
        lines.append(f"| {case['eval_id']} | {m.get('state') or '–'} | {q} | {t['expected_behavior']} | "
                     f"{len(case['ground_truth_row_ids'])} | {m.get('rate') or '–'} | "
                     f"{v.get('naturalness_raw', '–')} | {', '.join(notes) or '–'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, required=True, help="directory with pt_eval_v5*.jsonl")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    model = None if args.no_llm else args.model
    if not args.no_llm and not model:
        ap.error("pass --model (and --base-url), or --no-llm")
    out = score_set(args.set, args.base_url, model, args.revision, args.concurrency, args.seed)
    flagged = sum(1 for r in out["records"] if r["deterministic_flags"])
    print(f"{len(out['records'])} cases, {flagged} with deterministic flags -> {args.set}/v5_quality_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
