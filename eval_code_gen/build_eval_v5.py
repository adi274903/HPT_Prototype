#!/usr/bin/env python3
"""Build the v5 price-transparency eval set: v4's eight subtypes on the multi-hospital snapshot.

v5 is v4 (= v3 minus A3, B2, C1, C2) regenerated, not filtered: the same subtypes, the
same templates, curated wording, personas and answer-key rules as build_eval_v3.py, drawn
from every hospital in ``rates/*.parquet`` instead of UPMC alone. What changes is only
what a multi-system file forces (docs/EVAL_V5_PROCEDURE.md has the reasons):

  * seed rows are stratified: state, then hospital, then (payer, plan, setting) unit,
    each level in a seeded round-robin, so one large system cannot fill a subtype;
  * keys match the code in the CPT *or* HCPCS column, as the runner's Pricer does
    (Stanford files every CPT code under HCPCS; a CPT-only key would drop them);
  * row ids are ``<hospital_id>:<row_id>`` (prepare_eval_v5_db.py), because parquet
    row ids restart per file;
  * an answer case is only drawn at a hospital whose name is not contained in another
    hospital's name, since the runner matches hospitals with ILIKE '%name%';
  * B4 nicknames are v3's curated list plus names derived from the snapshot, each kept
    only if it matches exactly one hospital;
  * D2 services must pass the corpus check (no MRF description holds all their words).

    python3 eval_code_gen/prepare_eval_v5_db.py --out .cache/mrf_eval_v5.duckdb
    python3 eval_code_gen/build_eval_v5.py --db .cache/mrf_eval_v5.duckdb --seed 13

Same seed + same snapshot (snapshot_files sha256) -> byte-identical output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import codes_v3  # noqa: E402
from build_eval_v2 import clinical_text, d2_eligible, gt_from_query, money, pick  # noqa: E402
from build_eval_v3 import KEY_ORDER, sentence  # noqa: E402
from build_targets_v3 import FAILURE_MODE, step01, step07  # noqa: E402
from categories import CATEGORIES, load_catalog  # noqa: E402

SUBTYPES = ("A0", "A1", "A2", "B1", "B3", "B4", "D1", "D2")   # v4's eight
# A0 is drawn last, as in v3: every subtype shares one RNG and one queue cursor per code,
# so drawing A0 first would shift every other subtype's units and ids
GEN_ORDER = SUBTYPES[1:] + ("A0",)
SET_OF = {"A0": "S1", "A1": "S1", "B1": "S1", "B3": "S1", "B4": "S1",
          "A2": "S2", "D1": "D", "D2": "D"}
PER_SUBTYPE = 60
ROW_CAP = 50
GENERATOR_VERSION = "v5.0.0"
CODE_OF_CATEGORY = {code: name for name, cat in CATEGORIES.items() if name != "INSULIN"
                    for code in cat.codes}

# D2: v3's invented services, plus more of the same kind (an invented qualifier on a real
# procedure, or an invented procedure). Each must pass d2_eligible on the snapshot.
INVENTED_SERVICES: Tuple[str, ...] = (
    "a left-handed colonoscopy", "an abdominal rebase", "a retrograde knee wax",
    "a bilateral cranio-massage", "a twilight laminoplasty", "a subdermal rib recalibration",
    "a preventive gallbladder flush", "a standing-wave colonoscopy",
    "a lavender-contrast brain MRI", "a reverse-gravity spine scan",
    "a magnetic sinus realignment", "a crystal-guided knee scope",
    "a full-body ozone rinse", "a pancreas rebalancing session",
)

# words that name what a place is, not which place: never a B4 nickname on their own
GENERIC = {"surgery", "surgical", "hospital", "hospitals", "medical", "center", "centre", "health", "healthcare",
           "care", "services", "service", "system", "the", "of", "at", "and", "campus",
           "regional", "community", "clinic", "clinics", "general", "university", "saint",
           "st", "st.", "mount", "north", "south", "east", "west", "valley", "county",
           "childrens", "children's", "center,", "state", "inc", "inc.", "llc", "standard", "charges",
           "doing", "business", "as", "as:", "dba", "d/b/a", "for", "in", "a", "an", "&", "-", "ctr", "hlth", "med",
           "city", "authority", "residential", "treatment", "facility", "science", "sciences",
           "rehabilitation", "ltd", "corporation", "corp"}
# kept in a run when they come right before a distinctive word ("South Meadows", "The Woodlands")
ATTACH = {"st", "saint", "north", "south", "east", "west", "the", "new"}
# a state name alone names a place, not a hospital, even when the snapshot has one match
US_STATES = {"alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
             "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
             "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
             "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "ohio",
             "oklahoma", "oregon", "pennsylvania", "tennessee", "texas", "utah", "vermont",
             "virginia", "washington", "wisconsin", "wyoming", "new york", "new jersey",
             "new mexico", "new hampshire", "north carolina", "south carolina", "north dakota",
             "south dakota", "west virginia", "rhode island"}
# all-caps names keep these as acronyms when title-cased
ACRONYMS = {"UCSF", "MUSC", "UAB", "UVA", "UVM", "OHSU", "UNC", "HMH", "BJC", "UK", "UF", "UW",
            "WVU", "CHI", "NYU", "UPMC", "UMMC", "UMMS", "VUMC", "MGB", "UI", "II", "III"}


# ── snapshot ────────────────────────────────────────────────────────────────
def snapshot_manifest(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    files = con.execute("SELECT file, bytes, sha256, n_rows FROM snapshot_files ORDER BY file").fetchall()
    digest = hashlib.sha256("\n".join(f"{f}:{s}" for f, _, s, _ in files).encode()).hexdigest()
    return {"snapshot_sha256": digest, "n_files": len(files),
            "n_rows": sum(n for *_, n in files),
            "files": [{"file": f, "bytes": b, "sha256": s, "n_rows": n} for f, b, s, n in files]}


# ── the one answer query ────────────────────────────────────────────────────
def sql_answer(con: duckdb.DuckDBPyConnection, codes: Sequence[str],
               hospital: Optional[str], payer: Optional[str],
               plan: Optional[str] = None, cap: int = ROW_CAP) -> List[str]:
    """Rows the runner's Pricer returns: code in the CPT or HCPCS column, hospital and
    payer ILIKE '%x%', a negotiated rate; plus ``plan =`` for the plan-scoped key."""
    if not codes or not hospital:
        return []
    codes = [str(c).strip().upper() for c in codes]
    where = ["(upper(trim(cpt)) IN (SELECT UNNEST(?)) OR upper(trim(hcpcs)) IN (SELECT UNNEST(?)))",
             "hospital ILIKE ?", "rate IS NOT NULL"]
    params: List[Any] = [codes, codes, f"%{hospital}%"]
    if payer:
        where.append("payer ILIKE ?")
        params.append(f"%{payer}%")
    if plan:
        where.append("plan = ?")
        params.append(plan)
    sql = (f"SELECT DISTINCT row_id FROM rows_ext WHERE {' AND '.join(where)} "
           f"ORDER BY row_id LIMIT {int(cap)}")
    return sorted(r[0] for r in con.execute(sql, params).fetchall())


def build_keys(con: duckdb.DuckDBPyConnection, codes: Sequence[str], hospital: Optional[str],
               payer: Optional[str], plan: Optional[str]) -> Dict[str, Any]:
    """build_targets_v3.build_keys over both code columns: the pipeline key (no plan) and
    the plan-scoped key. A pool over the cap writes no key (``ambiguous_pool``)."""
    if not codes or not hospital:
        return {"pipeline": [], "scoped": [], "scorable": False, "note": "no_inputs"}
    total = len(sql_answer(con, codes, hospital, payer, cap=100000))
    pipeline = sql_answer(con, codes, hospital, payer)
    if total > len(pipeline):
        return {"pipeline": [], "scoped": [], "scorable": False, "note": f"ambiguous_pool:{total}"}
    scoped = sql_answer(con, codes, hospital, payer, plan) if plan else list(pipeline)
    return {"pipeline": pipeline, "scoped": sorted(set(scoped) & set(pipeline)),
            "scorable": True, "note": ""}


def row_values(con: duckdb.DuckDBPyConnection, row_ids: Sequence[str]) -> List[Dict[str, Any]]:
    if not row_ids:
        return []
    return con.execute(
        "SELECT row_id, gross, cash, rate, methodology, plan, setting, hospital "
        "FROM rows_ext WHERE row_id IN (SELECT UNNEST(?)) ORDER BY row_id",
        [list(row_ids)]).fetchdf().to_dict("records")


# ── universe ────────────────────────────────────────────────────────────────
class UniverseV5:
    """The snapshot, sliced for the generators: units per code, hospitals, coverage."""

    def __init__(self, con: duckdb.DuckDBPyConnection, seed: int,
                 codes: Optional[Sequence[str]] = None) -> None:
        self.con = con
        self.rng = random.Random(seed)
        self.manifest = snapshot_manifest(con)

        self.hospital_info: Dict[str, Dict[str, Any]] = {
            h: {"hospital_id": hid, "state": st, "system": sy}
            for h, hid, st, sy in con.execute(
                "SELECT hospital, hospital_id, state, system FROM hospitals ORDER BY hospital").fetchall()}
        self.hospitals_all = sorted(self.hospital_info)
        lower = [h.lower() for h in self.hospitals_all]
        # ILIKE '%name%' must find this hospital and no other
        self.unique_name = {h for h in self.hospitals_all
                            if sum(h.lower() in other for other in lower) == 1}

        wanted = set(codes) if codes else set(codes_v3.CPT_LAY)
        unknown = sorted(c for c in wanted if c not in codes_v3.CPT_LAY)
        if unknown:
            raise SystemExit(f"no curated wording (codes_v3.CPT_LAY) for {unknown}")
        accept = sorted({a for c in wanted for a in codes_v3.acceptable(c)})

        # coverage: every (code, hospital) anywhere in the file, any column/billing class
        self.coverage: Dict[str, set] = defaultdict(set)
        for code, hospital in con.execute(
                "SELECT DISTINCT upper(code), hospital FROM code_hospital WHERE upper(code) IN (SELECT UNNEST(?))",
                [accept]).fetchall():
            self.coverage[code].add(hospital)

        # units: one per (code, hospital, payer, plan, setting), the most complete row
        rows = con.execute(
            """SELECT DISTINCT row_id, upper(code) AS code, hospital, payer, plan, setting,
                      rate, gross, cash, methodology
               FROM combos WHERE upper(code) IN (SELECT UNNEST(?)) AND rate > 0
                 AND payer IS NOT NULL AND plan IS NOT NULL
               ORDER BY code, hospital, payer, plan, setting, row_id""",
            [sorted(wanted)]).fetchdf().to_dict("records")
        by_unit: Dict[Tuple, Dict[str, Any]] = {}
        for r in rows:
            key = (r["code"], r["hospital"], r["payer"], r["plan"], r["setting"] or "")
            by_unit.setdefault(key, r)
        self.units: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for key, r in by_unit.items():
            self.units[key[0]].append({"code": key[0], "key": key, "row": r,
                                       "state": self.hospital_info.get(r["hospital"], {}).get("state")})
        self.codes = sorted(c for c in wanted if self.units.get(c))
        self.descriptions = [r[0] for r in con.execute("SELECT description FROM descriptions").fetchall()]

    def stratified(self, code: str) -> List[Dict[str, Any]]:
        """This code's units in draw order. One sweep takes one unit from every hospital,
        so a full pass weights hospitals equally; inside a sweep the hospitals alternate
        states (first hospital of each state, then the second of each, ...), so the first
        draws already cover every state. Every order is seeded."""
        by_state: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for unit in self.units.get(code, []):
            by_state[unit["state"] or "?"][unit["row"]["hospital"]].append(unit)
        states = sorted(by_state)
        self.rng.shuffle(states)
        per_state = []
        for state in states:
            hospitals = sorted(by_state[state])
            self.rng.shuffle(hospitals)
            lists = []
            for h in hospitals:
                units = list(by_state[state][h])
                self.rng.shuffle(units)
                lists.append(units)
            per_state.append(lists)
        return interleave(interleave(per_state))

    def hospital_nicknames(self) -> Dict[str, Tuple[str, str]]:
        """``{hospital: (nickname, source)}``: v3's curated nicknames first, then one
        derived from the name. A nickname is kept only if ILIKE '%nick%' matches exactly
        one hospital and it is not the hospital's full name (build_eval_v3.hospital_aliases)."""
        lower = [h.lower() for h in self.hospitals_all]

        def owner(nick: str) -> Optional[str]:
            hits = [h for h, low in zip(self.hospitals_all, lower) if nick.lower() in low]
            return hits[0] if len(hits) == 1 and hits[0].lower() != nick.lower() else None

        out: Dict[str, Tuple[str, str]] = {}
        for nick in codes_v3.HOSPITAL_NICKNAMES:
            h = owner(nick)
            if h:
                out.setdefault(h, (nick, "curated"))
        for h in self.hospitals_all:
            if h in out:
                continue
            system = (self.hospital_info[h].get("system") or "").lower()
            for nick in nickname_candidates(h, system):
                if owner(nick) == h:
                    out[h] = (nick, "derived")
                    break
        return out


def nickname_candidates(hospital: str, system: str) -> List[str]:
    """Runs of distinctive words in a hospital name, longest first ("Maple Grove" from
    "Fairview Maple Grove Surgery Center"). Generic words and the system's own name
    break a run; "St", "South", "The" and the like stay attached to the word after them,
    and a state name is never a nickname. A run is cut from the original text, hyphens
    and all, so ILIKE still finds it. The system's own word comes last."""
    dba = re.split(r"doing business as:?|\bd/b/a\b|\bdba\b", hospital, flags=re.I)
    if len(dba) == 2 and dba[1].strip(" ,"):
        # "DUKE UNIVERSITY HEALTH SYSTEM, INC. Doing Business As: DUKE UNIVERSITY HOSPITAL"
        tail = " ".join(dba[1].split()).strip(" ,")
        return [display_case(tail)] + nickname_candidates(tail, system) + nickname_candidates(dba[0], system)

    tokens = list(re.finditer(r"[^\s,\-]+", hospital))
    sys_word = system.split("_")[0] if system else ""

    def is_system(low: str) -> bool:
        return bool(system) and (low in system or (sys_word and sys_word in low))

    runs: List[List[re.Match]] = [[]]
    for i, tok in enumerate(tokens):
        low = tok.group().lower().strip(".")
        if low not in GENERIC and len(low) >= 3 and not is_system(low):
            if not runs[-1] and i and tokens[i - 1].group().lower().strip(".") in ATTACH:
                runs[-1].append(tokens[i - 1])
            runs[-1].append(tok)
        elif runs[-1]:
            runs.append([])
    names = []
    for run in runs:
        if run:
            name = hospital[run[0].start():run[-1].end()]
            if name.lower() not in US_STATES:
                names.append(display_case(name))
    ranked = sorted(dict.fromkeys(names), key=lambda n: (-len(n.split()), names.index(n)))
    # last resort: the system's own word ("Stanford"), still subject to the unique match
    fallback = [display_case(t.group()) for t in tokens
                if is_system(t.group().lower()) and t.group().lower() not in GENERIC | US_STATES
                and len(t.group()) >= 3]
    return ranked + [w for w in dict.fromkeys(fallback) if w not in ranked]


def display_case(text: str) -> str:
    """Title-case an ALL-CAPS name ("BILLINGS CLINIC" -> "Billings Clinic"), keeping known
    acronyms; mixed-case text is returned as is. Matching is ILIKE, so case is free."""
    if not text.isupper():
        return text
    small = {"of", "and", "the", "at", "for", "in"}
    out = []
    for i, w in enumerate(text.split()):
        core = w.strip(",.")
        if core in ACRONYMS:
            out.append(w)
        elif i and core.lower() in small:
            out.append(w.lower())
        else:
            out.append("-".join(part[:1].upper() + part[1:].lower() for part in w.split("-")))
    return " ".join(out)


def interleave(lists: Sequence[Sequence[Any]]) -> List[Any]:
    out: List[Any] = []
    for i in range(max((len(x) for x in lists), default=0)):
        out.extend(x[i] for x in lists if i < len(x))
    return out


# ── builder ─────────────────────────────────────────────────────────────────
class BuilderV5:
    """build_eval_v3.BuilderV3's generators for v4's subtypes, over UniverseV5."""

    def __init__(self, u: UniverseV5, per_subtype: int = PER_SUBTYPE) -> None:
        self.u = u
        self.rng = u.rng
        self.per_subtype = per_subtype
        self.cases: List[Dict[str, Any]] = []
        self.meta: List[Dict[str, Any]] = []
        self.skips: Counter = Counter()
        self.seen_queries: set = set()
        self.seen_units: Dict[str, set] = defaultdict(set)
        self.seq = 0
        self.keys: Dict[str, Dict[str, Any]] = {}
        self.mention_seq: Counter = Counter()
        self.code_turn: Counter = Counter()
        self.queues = {code: u.stratified(code) for code in u.codes}
        self.cursor: Dict[str, int] = defaultdict(int)  # shared across subtypes: sweeps the queue
        self.catalog = load_catalog()["CPT"]
        self.nicknames = u.hospital_nicknames()

    # -- wording (v3) -------------------------------------------------------
    def service(self, code: str, mention: str) -> str:
        lay = codes_v3.CPT_LAY[code]
        return f"CPT {code} ({lay})" if mention == "stated" else lay

    def choose_mention(self, subtype: str) -> str:
        """Alternate stated/described over the cases *emitted* (emit() counts them), so a
        draw that fails its key does not tilt the 50/50 split."""
        return "stated" if self.mention_seq[subtype] % 2 == 0 else "described"

    def next_code(self, subtype: str) -> str:
        """Codes take turns inside a subtype, so every code gets an even share."""
        codes = self.u.codes
        code = codes[self.code_turn[subtype] % len(codes)]
        self.code_turn[subtype] += 1
        return code

    def draw(self, subtype: str, pred=None) -> Optional[Dict[str, Any]]:
        """Next unused unit of the next code; a code with nothing left yields its turn."""
        for _ in range(len(self.u.codes)):
            code = self.next_code(subtype)
            queue, cursor = self.queues[code], self.cursor[code]
            # the shared cursor sweeps the queue; a subtype may revisit units other
            # subtypes used, but never its own
            for offset in range(len(queue)):
                unit = queue[(cursor + offset) % len(queue)]
                if unit["key"] in self.seen_units[subtype]:
                    continue
                if unit["row"]["hospital"] not in self.u.unique_name:
                    continue
                if "/" in unit["row"]["plan"]:      # three plans in one cell reads badly
                    continue
                if pred is not None and not pred(unit):
                    continue
                self.cursor[code] = (cursor + offset + 1) % len(queue)
                self.seen_units[subtype].add(unit["key"])
                return unit
        self.skips[f"{subtype}:pool_exhausted"] += 1
        return None

    # -- emission -----------------------------------------------------------
    def emit(self, subtype: str, pivot: Optional[str], query: str, hospital: Optional[str],
             payer: Optional[str], meta: Dict[str, Any], spoken: Optional[str] = None,
             source: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if query in self.seen_queries:
            self.skips[f"{subtype}:duplicate_query"] += 1
            return None
        if hospital and (spoken or hospital).lower() not in query.lower():
            self.skips[f"{subtype}:hospital_not_in_query"] += 1
            return None
        if payer and payer.lower() not in query.lower():
            self.skips[f"{subtype}:payer_not_in_query"] += 1
            return None
        # the key is SQL, checked before the case exists: an unkeyable unit is skipped
        # and the generator draws again, so ids stay dense and counts stay full
        accept = list(codes_v3.acceptable(pivot)) if pivot else []
        scored = meta.get("expected_behavior", "answer") == "answer" and bool(pivot)
        keys = build_keys(self.u.con, accept if scored else [], hospital, payer, meta.get("plan"))
        if scored:
            if not keys["scorable"] or not keys["scoped"]:
                reason = "ambiguous_pool" if keys["note"].startswith("ambiguous") else "empty_key"
                self.skips[f"{subtype}:{reason}"] += 1
                return None
            if meta.get("rate") not in {money(r["rate"]) for r in row_values(self.u.con, keys["scoped"])}:
                self.skips[f"{subtype}:seed_rate_not_in_key"] += 1
                return None

        self.seq += 1
        eval_id = f"{pivot or 'NONE'}_{self.seq:06d}_{subtype}"
        case = {"eval_id": eval_id, "eval_query": query,
                "ground_truth_codes": accept, "ground_truth_code_MRF": accept,
                "ground_truth_row_ids": keys["scoped"] if scored else [],
                "ground_truth_hospital_name": hospital,
                "ground_truth_insurance_provider": payer}
        assert tuple(case) == KEY_ORDER
        info = self.u.hospital_info.get(hospital or "", {})
        record = {"eval_id": eval_id, "subtype": subtype, "set_id": SET_OF[subtype],
                  "category": CODE_OF_CATEGORY.get(pivot, "NONE") if pivot else "NONE",
                  "pivot_code": pivot, "ground_truth_cpt": pivot,
                  "generator_version": GENERATOR_VERSION,
                  "state": info.get("state"), "system": info.get("system"),
                  "hospital_id": info.get("hospital_id"), **meta}
        if pivot:
            record["acceptable_cpt"] = accept
        if source:
            record["source_row_id"] = source["row_id"]
        record["n_rows_total"] = len(keys["scoped"]) if scored else 0
        record["snapshot_sha256"] = self.u.manifest["snapshot_sha256"]
        self.keys[eval_id] = keys
        if meta.get("code_mention") in ("stated", "described"):
            self.mention_seq[subtype] += 1
        self.seen_queries.add(query)
        self.cases.append(case)
        self.meta.append(record)
        return case

    def priced(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return {"setting": row["setting"], "methodology": row["methodology"],
                "rate": money(row["rate"]), "gross": money(row["gross"]), "cash": money(row["cash"])}

    # ── S1 ─────────────────────────────────────────────────────────────────
    def gen_a0(self, index: int) -> None:
        """Direct CPT: the code is the only service reference, no lay description. A1's
        draw and plan-scoped key; drawn from the same state-alternating queues, so A0
        reaches the new systems' hospital and payer names too."""
        unit = self.draw("A0")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        query = pick(
            f"What's the negotiated rate for CPT {code} at {hospital} with {payer} {plan}?",
            f"How much does {hospital} charge for CPT {code} under {payer} {plan}?",
            f"CPT {code} at {hospital}, {payer} {plan}: what price did they agree on?",
            rng=self.rng)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        self.emit("A0", code, query, g_hospital, g_payer,
                  {"plan": g_plan, "code_mention": "code_only", **self.priced(row)}, source=row)

    def gen_a1(self, index: int) -> None:
        unit = self.draw("A1")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        mention = self.choose_mention("A1")
        service = self.service(code, mention)
        query = pick(
            f"I need {service} at {hospital}. My insurance is {payer} {plan} — what's the negotiated rate?",
            f"What does {hospital} charge for {service} under {payer} {plan}?",
            f"{sentence(service)} at {hospital} with {payer} {plan}: what price did they agree on?",
            rng=self.rng)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        self.emit("A1", code, query, g_hospital, g_payer,
                  {"plan": g_plan, "code_mention": mention, **self.priced(row)}, source=row)

    def gen_b1(self, index: int) -> None:
        """Withheld hospital / payer / plan / service; setting stays dropped (v3 Change 5b)."""
        unit = self.draw("B1")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        withheld = ("hospital", "payer", "plan", "service")[index % 4]

        if withheld == "service":
            query = pick(
                f"{hospital} billed me under {payer} {plan}. What do they charge for the procedure on my order?",
                f"My order is for {hospital} with {payer} {plan} — what's the negotiated price?",
                rng=self.rng)
            self.emit("B1", None, query, None, None,
                      {"withheld_field": withheld, "missing_slot": withheld, "code_mention": "none",
                       "expected_behavior": "clarify", "plan": plan, "seed_code": code}, source=row)
            return

        mention = self.choose_mention("B1")
        service = self.service(code, mention)
        if withheld == "hospital":
            query = pick(f"How much is {service} with {payer} {plan}?",
                         f"I'm on {payer} {plan} and need {service} — what's the agreed price?",
                         rng=self.rng)
        elif withheld == "payer":
            query = pick(f"What does {hospital} charge for {service} on my {plan} plan? I can't find my card.",
                         f"{sentence(service)} at {hospital} on my {plan} plan — what's the negotiated rate?",
                         rng=self.rng)
        else:
            query = pick(f"How much is {service} at {hospital} with {payer}? I can't remember which of their plans I'm on.",
                         f"What does {hospital} charge for {service} under {payer}? My plan tier is somewhere in the portal.",
                         rng=self.rng)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        if withheld in ("hospital", "payer"):
            self.emit("B1", code, query, None, None,
                      {"withheld_field": withheld, "missing_slot": withheld, "code_mention": mention,
                       "expected_behavior": "clarify", "plan": g_plan}, source=row)
            return
        self.emit("B1", code, query, g_hospital, g_payer,
                  {"plan": g_plan, "withheld_field": withheld, "code_mention": mention,
                   "expected_behavior": "answer", **self.priced(row)}, source=row)

    def gen_b3(self, index: int) -> None:
        """Lay description vs the catalog's clinical descriptor, same code (v3)."""
        unit = self.draw("B3")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        mention = self.choose_mention("B3")
        text = self.catalog.get(code, codes_v3.CPT_LAY[code])
        if mention == "stated" or index % 2 == 0:
            service = self.service(code, mention)
            variant = "lay" if mention == "described" else "code"
            query = pick(f"What will {service} cost me at {hospital} with {payer} {plan}?",
                         f"I'm getting {service} at {hospital}. My plan is {payer} {plan} — what's the rate?",
                         rng=self.rng)
        else:
            variant = "clinical"
            query = pick(f"For {clinical_text(text)} at {hospital} under {payer} {plan}, what is the negotiated amount?",
                         f"{hospital} is billing {clinical_text(text)} to {payer} {plan}. What's the agreed price?",
                         rng=self.rng)
        self.emit("B3", code, query, hospital, payer,
                  {"plan": plan, "variant": variant, "descriptor": text, "code_mention": mention,
                   **self.priced(row)}, source=row)

    def gen_b4(self, index: int) -> None:
        """Hospital nickname instead of the file's spelling (v3)."""
        unit = self.draw("B4", pred=lambda u: u["row"]["hospital"] in self.nicknames)
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        alias, alias_source = self.nicknames[hospital]
        mention = self.choose_mention("B4")
        service = self.service(code, mention)
        query = pick(f"How much is {service} at {alias} with {payer} {plan}?",
                     f"{alias} quoted me a price for {service} under {payer} {plan} — is that the negotiated rate?",
                     f"I'm booked at {alias} for {service}. My plan is {payer} {plan}.",
                     rng=self.rng)
        self.emit("B4", code, query, hospital, payer,
                  {"plan": plan, "alias_used": alias, "alias_source": alias_source,
                   "code_mention": mention, **self.priced(row)}, spoken=alias, source=row)

    # ── S2 ─────────────────────────────────────────────────────────────────
    def gen_a2(self, index: int) -> None:
        unit = self.draw("A2")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        persona = codes_v3.PERSONAS_V3[index % len(codes_v3.PERSONAS_V3)]
        mention = self.choose_mention("A2")
        service = self.service(code, mention)
        drop_plan = persona["recall"] == "low" and index % 2 == 0
        lang = persona["language"]
        hedge = codes_v3.BLUR[persona["recall"]] if persona["recall"] == "low" else ""
        coverage = f"My coverage is {payer}." if drop_plan else f"My coverage is {payer} {plan}."
        query = "".join([codes_v3.OPENER[persona["personality"]],
                         f"{codes_v3.CONNECTIVE[lang]} about {service} at {hospital}{hedge}. ",
                         coverage + " ", codes_v3.ASK[lang],
                         codes_v3.CONFUSE[persona["confusion"]]]).strip()
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, None if drop_plan else plan)
        if drop_plan:
            g_plan = None   # a payer name can contain a plan name; never key on an unspoken plan
        self.emit("A2", code, query, g_hospital, g_payer,
                  {"plan": g_plan, "persona": persona["id"],
                   "persona_personality": persona["personality"], "persona_language": lang,
                   "persona_recall": persona["recall"], "persona_confusion": persona["confusion"],
                   "plan_withheld_by_recall": drop_plan, "code_mention": mention,
                   **self.priced(row)}, source=row)

    # ── D ──────────────────────────────────────────────────────────────────
    def pick_hospital(self, pool: Sequence[str]) -> str:
        """A state first, then a hospital in it: spreads D draws like the seed queues."""
        by_state: Dict[str, List[str]] = defaultdict(list)
        for h in pool:
            by_state[self.u.hospital_info[h]["state"] or "?"].append(h)
        state = self.rng.choice(sorted(by_state))
        return self.rng.choice(sorted(by_state[state]))

    def gen_d1(self, index: int) -> None:
        """Real code, real hospital, no row for ANY acceptable code there, file-wide."""
        for _ in range(len(self.u.codes)):
            code = self.next_code("D1")
            accept = codes_v3.acceptable(code)
            absent = [h for h in self.u.hospitals_all
                      if not any(h in self.u.coverage.get(c, set()) for c in accept)
                      and (code, h) not in self.seen_units["D1"]]
            if not absent:
                self.skips["D1:no_hospital_without_code"] += 1
                continue
            hospital = self.pick_hospital(absent)
            self.seen_units["D1"].add((code, hospital))
            mention = self.choose_mention("D1")
            service = self.service(code, mention)
            query = pick(f"What does {hospital} charge for {service}? I don't see my plan listed.",
                         f"Does {hospital} have a negotiated rate for {service}? I can't find it anywhere.",
                         rng=self.rng)
            if self.emit("D1", code, query, hospital, None,
                         {"plan": None, "abstention": True, "code_mention": mention,
                          "expected_behavior": "abstain", "absence_checked_cpt": list(accept)}):
                return
        self.skips["D1:gave_up"] += 1

    def gen_d2(self, index: int) -> None:
        """A service that does not exist and passes the corpus check."""
        if not hasattr(self, "_invented"):
            self._invented = [s for s in INVENTED_SERVICES
                              if d2_eligible(self.u.descriptions, s)]
            self.skips["D2:failed_corpus_check"] = len(INVENTED_SERVICES) - len(self._invented)
        for _ in range(30):
            hospital = self.pick_hospital(self.u.hospitals_all)
            service = self.rng.choice(self._invented)
            query = pick(f"What does {hospital} charge for {service}?",
                         f"Is there a negotiated rate at {hospital} for {service}?",
                         rng=self.rng)
            if self.emit("D2", None, query, hospital, None,
                         {"plan": None, "abstention": True, "invented_service": service,
                          "code_mention": "none", "expected_behavior": "abstain"}):
                return
        self.skips["D2:gave_up"] += 1

    def run(self) -> None:
        """Each subtype until it has ``per_subtype`` cases. ``index`` is the number of
        cases already made, so a failed draw retries the same variant (B1's withheld
        slot, A2's persona) with a new unit and the variant balance holds."""
        for subtype in GEN_ORDER:
            made = attempts = 0
            while made < self.per_subtype and attempts < 5 * self.per_subtype:
                before = len(self.cases)
                getattr(self, f"gen_{subtype.lower()}")(made)
                made += len(self.cases) - before
                attempts += 1
            if made < self.per_subtype:
                self.skips[f"{subtype}:short_by"] = self.per_subtype - made


# ── keys and targets ────────────────────────────────────────────────────────
def finalize(con: duckdb.DuckDBPyConnection, b: BuilderV5) -> List[Dict[str, Any]]:
    """One target per case, from the keys emit() computed (build_targets_v3's shape)."""
    targets = []
    for case, m in zip(b.cases, b.meta):
        subtype, pivot = m["subtype"], m.get("pivot_code")
        accept = list(m.get("acceptable_cpt") or [])
        behavior = m.get("expected_behavior", "answer")
        hospital = case["ground_truth_hospital_name"]
        payer, plan = case["ground_truth_insurance_provider"], m.get("plan")
        scored = behavior == "answer" and bool(pivot)
        keys = b.keys[case["eval_id"]]
        rows = row_values(con, keys["pipeline"]) if scored else []
        entities = step01(case["eval_query"], pivot, [hospital] if hospital else [], payer, [])
        target = {
            "eval_id": case["eval_id"], "subtype": subtype, "set_id": m["set_id"],
            "category": m["category"], "intent": "price",
            "ground_truth_cpt": pivot, "acceptable_cpt": accept,
            "code_mention": m.get("code_mention", "none"), "expected_behavior": behavior,
            "hospital": [hospital] if hospital else [], "payer": payer, "plan": plan,
            "state": m.get("state"), "system": m.get("system"), "hospital_id": m.get("hospital_id"),
            "step01_entities": entities,
            # run_eval_gce.stage_cases adds this for v3/v4; v5 ships it
            "canonical": {k: [e["canonical"] for e in entities.get(k) or [] if e.get("canonical")]
                          for k in ("medical", "hospital", "insurer", "medication")},
            "step02_relevant_cpt": accept,
            "step04_expected_cpt_list": accept if scored else [],
            "step05_expected_valid_cpt": accept if scored else [],
            "step06_row_ids_pipeline": keys["pipeline"] if scored else [],
            "step06_row_ids_plan_scoped": keys["scoped"] if scored else [],
            "row_key_scorable": bool(keys["scorable"] and scored),
            "row_key_note": keys["note"] if scored else "no_inputs",
            "step07_expected_values": step07(rows, subtype, [hospital] if hospital else []),
        }
        if behavior == "clarify":
            target["missing_slot"] = m.get("withheld_field")
        targets.append(target)
    return targets


# ── output ──────────────────────────────────────────────────────────────────
def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def combined_rows(cases, meta, targets) -> List[Dict[str, Any]]:
    """eval_combined_v3.csv's ten columns, same order."""
    out = []
    for case, m, t in zip(cases, meta, targets):
        withheld = m.get("withheld_field") if t["expected_behavior"] == "clarify" else None
        fields = ["medical"] + [f for f in ("hospital", "insurer", "plan") if f != withheld]
        out.append({"eval_id": case["eval_id"], "query": case["eval_query"],
                    "ground_truth_cpt_code": m.get("pivot_code") or "",
                    "acceptable_cpt": ";".join(t["acceptable_cpt"]), "sub_type": m["subtype"],
                    "eval_set": m["set_id"],
                    "failure_mode": FAILURE_MODE.get(m["subtype"], "single_hospital_single_plan"),
                    "fields_used": ";".join(fields), "code_mention": t["code_mention"],
                    "expected_behavior": t["expected_behavior"]})
    return out


def counts_text(b: BuilderV5, targets: Sequence[Dict[str, Any]]) -> str:
    by = Counter(m["subtype"] for m in b.meta)
    mention = Counter((m["subtype"], m.get("code_mention")) for m in b.meta)
    beh = Counter((t["subtype"], t["expected_behavior"]) for t in targets)
    states = Counter(m.get("state") for m in b.meta)
    systems = Counter(m.get("system") for m in b.meta)
    hospitals = len({m.get("hospital_id") for m in b.meta if m.get("hospital_id")})
    lines = [f"pt_eval_v5 — {len(b.cases)} cases, snapshot {b.u.manifest['snapshot_sha256'][:12]} "
             f"({b.u.manifest['n_files']} files, {b.u.manifest['n_rows']:,} rows)",
             f"codes: {', '.join(b.u.codes)}", "",
             "subtype cases stated described none answer clarify abstain"]
    for s in SUBTYPES:
        lines.append(f"{s:7} {by[s]:5} {mention[(s, 'stated')]:6} {mention[(s, 'described')]:9} "
                     f"{by[s] - mention[(s, 'stated')] - mention[(s, 'described')]:4} "
                     f"{beh[(s, 'answer')]:6} {beh[(s, 'clarify')]:7} {beh[(s, 'abstain')]:7}")
    lines += ["", f"hospitals {hospitals}  cases by state {dict(sorted((k, v) for k, v in states.items() if k))}",
              f"cases by system {dict(sorted((k, v) for k, v in systems.items() if k))}  "
              f"(no hospital: {states.get(None, 0)})",
              f"skips {dict(sorted(b.skips.items()))}"]
    return "\n".join(lines) + "\n"


def stage(out_dir: Path, stage_dir: Path) -> None:
    """Write the set under the filenames the runner reads (pt_eval_v2*.jsonl), with a
    per-case subtype, the way scripts/run_eval_gce.stage_cases stages v3/v4."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    targets = [json.loads(l) for l in (out_dir / "pt_eval_v5_targets.jsonl").read_text().splitlines() if l]
    subtype = {t["eval_id"]: t["subtype"] for t in targets}
    cases = [json.loads(l) for l in (out_dir / "pt_eval_v5.jsonl").read_text().splitlines() if l]
    write_jsonl(stage_dir / "pt_eval_v2.jsonl", [{**c, "subtype": subtype[c["eval_id"]]} for c in cases])
    write_jsonl(stage_dir / "pt_eval_v2_targets.jsonl", targets)
    (stage_dir / "pt_eval_v2_meta.jsonl").write_text(
        (out_dir / "pt_eval_v5_meta.jsonl").read_text(encoding="utf-8"), encoding="utf-8")


def build(db: Path, out_dir: Path, seed: int, per_subtype: int,
          codes: Optional[Sequence[str]] = None) -> BuilderV5:
    con = duckdb.connect(str(db), read_only=True)
    u = UniverseV5(con, seed, codes)
    b = BuilderV5(u, per_subtype)
    b.run()
    targets = finalize(con, b)
    con.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "pt_eval_v5.jsonl", b.cases)
    write_jsonl(out_dir / "pt_eval_v5_meta.jsonl", b.meta)
    write_jsonl(out_dir / "pt_eval_v5_targets.jsonl", targets)
    cols = ["eval_id", "query", "ground_truth_cpt_code", "acceptable_cpt", "sub_type",
            "eval_set", "failure_mode", "fields_used", "code_mention", "expected_behavior"]
    with (out_dir / "eval_combined_v5.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(combined_rows(b.cases, b.meta, targets))
    (out_dir / "pt_eval_v5_skips.json").write_text(
        json.dumps(dict(sorted(b.skips.items())), indent=2) + "\n", encoding="utf-8")
    (out_dir / "pt_eval_v5_snapshot.json").write_text(
        json.dumps({**u.manifest, "seed": seed, "per_subtype": per_subtype, "codes": u.codes,
                    "generator_version": GENERATOR_VERSION,
                    "hospital_nicknames": {h: n for h, (n, _) in sorted(b.nicknames.items())}},
                   indent=1) + "\n", encoding="utf-8")
    (out_dir / "v5_counts.txt").write_text(counts_text(b, targets), encoding="utf-8")
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=Path(".cache/mrf_eval_v5.duckdb"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval_dataset"))
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--per-subtype", type=int, default=PER_SUBTYPE)
    ap.add_argument("--codes", default="", help="comma separated CPT codes (default: every curated code)")
    ap.add_argument("--stage", type=Path, default=None,
                    help="also write runner filenames (pt_eval_v2*.jsonl) into this directory")
    args = ap.parse_args()

    problems = codes_v3.check_curation()
    if problems:
        for p in problems:
            print("curation:", p)
        return 2
    codes = [c.strip() for c in args.codes.split(",") if c.strip()] or None
    b = build(args.db, args.out_dir, args.seed, args.per_subtype, codes)
    if args.stage:
        stage(args.out_dir, args.stage)
    print((args.out_dir / "v5_counts.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
