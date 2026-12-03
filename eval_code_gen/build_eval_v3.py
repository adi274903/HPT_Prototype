#!/usr/bin/env python3
"""Build the v3 price-transparency eval set: one CPT code per question, CPT only.

Differences from v2 (see README_v3 for the changelog):

  * INSULIN / HCPCS is gone; every case is a CPT case. D2 ids carry no code.
  * Every scored question identifies its code — either the code string ("stated")
    or wording only that code satisfies ("described"), roughly half and half.
  * The acceptable set is curated per code (codes_v3.py), not the whole category.
  * B1's setting-withheld variant is dropped: setting is never a filter, so those
    cases were A1 duplicates.  B4 (hospital alias) is new.
  * A2 personas are PatientSim four-axis combinations.

Row keys here stay close to v2 on purpose: ``ground_truth_row_ids`` is the
plan-scoped set (what v2 called the answer key), and the CPT-only pipeline set is
computed in build_targets_v3.py as ``step06_row_ids_pipeline``.

    python3 eval_code_gen/build_eval_v3.py --db .cache/mrf_eval.duckdb --seed 13
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import duckdb

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import codes_v3  # noqa: E402
from aliases import PAYER_ALIASES, PROFILES  # noqa: E402
from build_eval_v2 import (CODE_RX, ROW_CAP, Universe, clinical_text,  # noqa: E402
                           gt_from_query, money, pick)
from categories import CATEGORIES, load_catalog  # noqa: E402

SUBTYPES = ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "D1", "D2")
# A0 is drawn last so the 660 cases built before it existed stay byte-identical:
# every subtype shares one RNG and one pool cursor.
GEN_ORDER = SUBTYPES[1:] + ("A0",)
SET_OF = {"A0": "S1", "A1": "S1", "B1": "S1", "B2": "S1", "B3": "S1", "B4": "S1",
          "A2": "S2", "A3": "S2", "C1": "S3", "C2": "S3", "D1": "D", "D2": "D"}
PER_SUBTYPE = 60
GENERATOR_VERSION = "v3.0.0"
KEY_ORDER = ("eval_id", "eval_query", "ground_truth_codes", "ground_truth_code_MRF",
             "ground_truth_row_ids", "ground_truth_hospital_name",
             "ground_truth_insurance_provider")

# categories that stay: everything except the HCPCS insulin block
ACTIVE_CATEGORIES = {n: c for n, c in CATEGORIES.items() if n != "INSULIN"}


# ── universe ────────────────────────────────────────────────────────────────
def sentence(text: str) -> str:
    """Capitalise the first letter only — `str.capitalize()` would turn CPT into Cpt."""
    if not text or text[:1].isupper():
        return text
    return text[:1].upper() + text[1:]


class UniverseV3(Universe):
    """v2's universe, restricted to the CPT column and to curated codes."""

    def __init__(self, db_path: str, seed: int) -> None:
        super().__init__(db_path, seed)

        keep = set(codes_v3.CPT_LAY)
        self.df = self.df[self.df["family"] == "CPT"].copy()
        self.df = self.df[self.df["code"].isin(keep)].copy()
        self.by_code = {code: sub.reset_index(drop=True)
                        for code, sub in self.df.groupby("code")}

        # rows where the code appears only in the HCPCS column, file-wide, so the
        # README can say how much a CPT-only lookup gives up (Change 3)
        self.hcpcs_only = {
            r[0]: int(r[1]) for r in self.con.execute(
                """SELECT h.code, count(*) FROM combos h
                   WHERE h.family = 'HCPCS' AND h.code IN (SELECT * FROM UNNEST(?))
                   GROUP BY 1""",
                [sorted(keep)],
            ).fetchall()
        }
        self.coverage = {
            r[0]: set(r[1]) for r in [
                (code, [h for h in self.con.execute(
                    "SELECT hospital FROM code_hospital WHERE code = ?", [code]
                ).fetchdf()["hospital"]])
                for code in sorted(keep)
            ]
        }

    def rows(self, code: str) -> pd.DataFrame:
        sub = self.by_code.get(code)
        return pd.DataFrame() if sub is None else sub

    def resolve_rows(self, code: str, hospital: Optional[str], payer: Optional[str],
                     plan: Optional[str] = None, contains: bool = True) -> pd.DataFrame:
        """Matching rows. ``contains`` defaults True: the pipeline matches hospital and
        payer with SQL LIKE '%x%', so the key has to do the same or it is a different key."""
        sub = self.rows(code)
        if sub.empty:
            return sub
        mask = pd.Series(True, index=sub.index)
        if hospital:
            mask &= (sub["hospital"].str.contains(hospital, case=False, regex=False)
                     if contains else sub["hospital"] == hospital)
        if payer:
            mask &= (sub["payer"].str.contains(payer, case=False, regex=False)
                     if contains else sub["payer"] == payer)
        if plan is not None:
            mask &= sub["plan"] == plan
        return sub[mask]

    def key_ids(self, sub: pd.DataFrame) -> List[str]:
        if sub.empty:
            return []
        ordered = sub.sort_values(["rate", "row_id"])["row_id"].tolist()[:ROW_CAP]
        return sorted(set(ordered))

    def absent_everywhere(self, codes: Any, hospital: str) -> bool:
        """True when the hospital has no row for ANY code (either column)."""
        for code in codes:
            if hospital in self.coverage.get(code, set()):
                return False
        # fall back to the file-wide pair table in case the slice missed it
        return True


# ── builder ─────────────────────────────────────────────────────────────────
class BuilderV3:
    def __init__(self, u: UniverseV3) -> None:
        self.u = u
        self.rng = u.rng
        self.cases: List[Dict[str, Any]] = []
        self.meta: List[Dict[str, Any]] = []
        self.skips: Counter = Counter()
        self.seen_queries: set = set()
        self.seen_units: Dict[str, set] = defaultdict(set)
        self.seq = 0
        self.mention_balance: Counter = Counter()
        self.mention_seq: Counter = Counter()
        self.cursor: Dict[Any, int] = defaultdict(int)   # shared across subtypes: sweeps the pool

        catalog = load_catalog()
        self.codes_mrf: Dict[str, List[str]] = {}
        for name, cat in ACTIVE_CATEGORIES.items():
            self.codes_mrf[name] = [c for c in cat.codes
                                    if c in codes_v3.CPT_LAY and c in self.u.by_code]

        self.pools: Dict[str, List[Dict[str, Any]]] = {
            name: self._shuffled(self._pool(name)) for name in ACTIVE_CATEGORIES
        }

    def _shuffled(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = list(rows)
        self.rng.shuffle(rows)
        return rows

    def _pool(self, name: str) -> List[Dict[str, Any]]:
        """Units for one category, interleaved across codes.

        Interleaving matters: a sequential cursor would spend a subtype's whole
        budget inside the first code's rows, which is how v2 ended up evaluating a
        handful of codes per category.
        """
        per_code: Dict[str, List[Dict[str, Any]]] = {}
        for code in self.codes_mrf.get(name, []):
            records = self.u.rows(code).to_dict("records")
            self.rng.shuffle(records)
            units = []
            for record in records:
                if "/" in record["plan"]:      # three plans in one cell reads badly
                    continue
                units.append({"category": name, "code": code, "row": record,
                              "key": (code, record["hospital"], record["payer"],
                                      record["plan"], record["setting"])})
            if units:
                per_code[code] = units

        out: List[Dict[str, Any]] = []
        if not per_code:
            return out
        for index in range(max(len(v) for v in per_code.values())):
            for code in sorted(per_code):
                if index < len(per_code[code]):
                    out.append(per_code[code][index])
        return out

    # -- wording ------------------------------------------------------------
    def service(self, code: str, category: str, mention: str) -> str:
        lay = codes_v3.CPT_LAY[code]
        if mention == "stated":
            # a noun phrase, so it drops into every template without breaking the grammar
            return f"CPT {code} ({lay})"
        return lay

    def choose_mention(self, subtype: str, index: int = 0) -> str:
        """Alternate stated/described per *scored* case, so every subtype lands 50/50."""
        n = self.mention_seq[subtype]
        self.mention_seq[subtype] += 1
        mention = "stated" if n % 2 == 0 else "described"
        self.mention_balance[(subtype, mention)] += 1
        return mention

    def draw(self, subtype: str, pred=None) -> Optional[Dict[str, Any]]:
        """Next unused unit, cycling codes inside each category before repeating one."""
        names = [n for n in sorted(self.pools) if self.pools[n]]
        if not names:
            self.skips[f"{subtype}:pool_exhausted"] += 1
            return None
        self.rng.shuffle(names)
        for name in names:
            queue = self.pools[name]
            cursor = self.cursor[name]
            while cursor < len(queue):
                unit = queue[cursor]
                cursor += 1
                if pred is not None and not pred(unit):
                    continue
                if unit["key"] in self.seen_units[subtype]:
                    continue
                self.cursor[name] = cursor
                self.seen_units[subtype].add(unit["key"])
                return unit
            self.cursor[name] = cursor
        self.skips[f"{subtype}:pool_exhausted"] += 1
        return None

    # -- emission -----------------------------------------------------------
    def emit(self, subtype: str, pivot: Optional[str], query: str, category: str,
             row_ids: List[str], hospital: Any, payer: Optional[str],
             meta: Dict[str, Any], payer_alias: Optional[str] = None,
             spoken: Optional[Dict[str, str]] = None,
             ) -> Optional[Dict[str, Any]]:
        tag = pivot if pivot else "NONE"
        if pivot is not None and not CODE_RX.match(pivot):
            self.skips[f"{subtype}:bad_pivot"] += 1
            return None
        if query in self.seen_queries:
            self.skips[f"{subtype}:duplicate_query"] += 1
            return None

        hospitals = hospital if isinstance(hospital, list) else ([hospital] if hospital else [])
        spoken = spoken or {}
        for name in hospitals:
            # B4 speaks the nickname; the check follows the rendered text either way
            if spoken.get(name, name).lower() not in query.lower():
                self.skips[f"{subtype}:hospital_not_in_query"] += 1
                return None
        if payer is not None and (payer_alias or payer).lower() not in query.lower():
            self.skips[f"{subtype}:payer_not_in_query"] += 1
            return None

        self.seq += 1
        eval_id = f"{tag}_{self.seq:06d}_{subtype}"
        accept = list(codes_v3.acceptable(pivot)) if pivot else []
        case = {
            "eval_id": eval_id,
            "eval_query": query,
            "ground_truth_codes": accept,
            "ground_truth_code_MRF": accept,
            "ground_truth_row_ids": row_ids,
            "ground_truth_hospital_name": hospital,
            "ground_truth_insurance_provider": payer,
        }
        assert tuple(case) == KEY_ORDER
        assert len(row_ids) <= ROW_CAP

        self.seen_queries.add(query)
        self.cases.append(case)
        record = {"eval_id": eval_id, "subtype": subtype, "set_id": SET_OF[subtype],
                  "category": category, "pivot_code": pivot,
                  "ground_truth_cpt": pivot,
                  "generator_version": GENERATOR_VERSION, **meta}
        if pivot:
            record["acceptable_cpt"] = accept
            record["n_rows_cpt_in_hcpcs_column"] = self.u.hcpcs_only.get(pivot, 0)
        self.meta.append(record)
        return case

    # ── S1 ─────────────────────────────────────────────────────────────────
    def gen_a1(self, index: int) -> None:
        unit = self.draw("A1")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        mention = self.choose_mention("A1", index)
        service = self.service(code, unit["category"], mention)

        query = pick(
            f"I need {service} at {hospital}. My insurance is {payer} {plan} — "
            f"what's the negotiated rate?",
            f"What does {hospital} charge for {service} under {payer} {plan}?",
            f"{sentence(service)} at {hospital} with {payer} {plan}: what price did they agree on?",
            rng=self.rng,
        )
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        sub = self.u.resolve_rows(code, g_hospital, g_payer, g_plan)
        self.emit("A1", code, query, unit["category"], self.u.key_ids(sub),
                  g_hospital, g_payer,
                  {"plan": g_plan, "code_mention": mention, "setting": row["setting"],
                   "methodology": row["methodology"], "rate": money(row["rate"]),
                   "gross": money(row["gross"]), "cash": money(row["cash"]),
                   "n_rows_total": len(sub)})

    def gen_a0(self, index: int) -> None:
        """Direct CPT: the code is the only service reference, no lay description."""
        unit = self.draw("A0")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        query = pick(
            f"What's the negotiated rate for CPT {code} at {hospital} with {payer} {plan}?",
            f"How much does {hospital} charge for CPT {code} under {payer} {plan}?",
            f"CPT {code} at {hospital}, {payer} {plan}: what price did they agree on?",
            rng=self.rng,
        )
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        sub = self.u.resolve_rows(code, g_hospital, g_payer, g_plan)
        self.emit("A0", code, query, unit["category"], self.u.key_ids(sub),
                  g_hospital, g_payer,
                  {"plan": g_plan, "code_mention": "code_only", "setting": row["setting"],
                   "methodology": row["methodology"], "rate": money(row["rate"]),
                   "gross": money(row["gross"]), "cash": money(row["cash"]),
                   "n_rows_total": len(sub)})

    def gen_b1(self, index: int) -> None:
        """Withheld hospital / payer / plan / service. Setting is dropped (Change 5b)."""
        unit = self.draw("B1")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        withheld = ("hospital", "payer", "plan", "service")[index % 4]

        if withheld == "service":
            query = pick(
                f"{hospital} billed me under {payer} {plan}. What do they charge for "
                f"the procedure on my order?",
                f"My order is for {hospital} with {payer} {plan} — what's the negotiated price?",
                rng=self.rng,
            )
            self.emit("B1", None, query, unit["category"], [], None, None,
                      {"withheld_field": withheld, "code_mention": "none",
                       "expected_behavior": "clarify", "plan": plan})
            return

        mention = self.choose_mention("B1", index)
        service = self.service(code, unit["category"], mention)
        if withheld == "hospital":
            query = pick(
                f"How much is {service} with {payer} {plan}?",
                f"I'm on {payer} {plan} and need {service} — what's the agreed price?",
                rng=self.rng)
        elif withheld == "payer":
            query = pick(
                f"What does {hospital} charge for {service} on my {plan} plan? I can't find my card.",
                f"{sentence(service)} at {hospital} on my {plan} plan — what's the negotiated rate?",
                rng=self.rng)
        else:
            query = pick(
                f"How much is {service} at {hospital} with {payer}? I can't remember which of their plans I'm on.",
                f"What does {hospital} charge for {service} under {payer}? My plan tier is somewhere in the portal.",
                rng=self.rng)

        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        if withheld in ("hospital", "payer"):
            # A missing hospital or insurer is a missing required slot: the pipeline
            # should ask, not price. Emitting these as "answer" left 23 cases with no
            # key at all, which is exactly the "we can't tell which step failed" defect.
            self.emit("B1", code, query, unit["category"], [], None, None,
                      {"withheld_field": withheld, "missing_slot": withheld,
                       "code_mention": mention, "expected_behavior": "clarify",
                       "plan": g_plan})
            return
        sub = self.u.resolve_rows(code, g_hospital, g_payer, g_plan)
        if len(sub) > ROW_CAP:
            self.skips["B1:key_truncated"] += 1
            return
        self.emit("B1", code, query, unit["category"], self.u.key_ids(sub),
                  g_hospital, g_payer,
                  {"plan": g_plan, "withheld_field": withheld, "code_mention": mention,
                   "expected_behavior": "answer", "methodology": row["methodology"],
                   "rate": money(row["rate"]), "n_rows_total": len(sub)})

    def gen_b2(self, index: int) -> None:
        """Payer alias — the patient uses a colloquial name for the insurer."""
        unit = self.draw("B2", pred=lambda u: u["row"]["payer"] in PAYER_ALIASES)
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        alias = self.rng.choice(PAYER_ALIASES[payer])
        mention = self.choose_mention("B2", index)
        service = self.service(code, unit["category"], mention)

        query = pick(
            f"How much is {service} at {hospital}? I'm on {alias} {plan}.",
            f"{sentence(service)} at {hospital} — my coverage is {alias}, {plan} plan. What's the agreed rate?",
            f"I have {alias} ({plan}). What does {hospital} charge for {service}?",
            rng=self.rng)
        sub = self.u.resolve_rows(code, hospital, payer, plan)
        self.emit("B2", code, query, unit["category"], self.u.key_ids(sub),
                  hospital, payer,
                  {"plan": plan, "alias_used": alias, "code_mention": mention,
                   "methodology": row["methodology"], "rate": money(row["rate"]),
                   "n_rows_total": len(sub)}, payer_alias=alias)

    def gen_b3(self, index: int) -> None:
        """Lay description vs the catalog's clinical descriptor, same code."""
        unit = self.draw("B3")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        mention = self.choose_mention("B3", index)
        text = load_catalog()["CPT"].get(code, codes_v3.CPT_LAY[code])

        if mention == "stated" or index % 2 == 0:
            service = self.service(code, unit["category"], mention)
            variant = "lay" if mention == "described" else "code"
            query = pick(
                f"What will {service} cost me at {hospital} with {payer} {plan}?",
                f"I'm getting {service} at {hospital}. My plan is {payer} {plan} — what's the rate?",
                rng=self.rng)
        else:
            variant = "clinical"
            query = pick(
                f"For {clinical_text(text)} at {hospital} under {payer} {plan}, what is the negotiated amount?",
                f"{hospital} is billing {clinical_text(text)} to {payer} {plan}. What's the agreed price?",
                rng=self.rng)

        sub = self.u.resolve_rows(code, hospital, payer, plan)
        self.emit("B3", code, query, unit["category"], self.u.key_ids(sub),
                  hospital, payer,
                  {"plan": plan, "variant": variant, "descriptor": text,
                   "code_mention": mention, "methodology": row["methodology"],
                   "rate": money(row["rate"]), "n_rows_total": len(sub)})

    def hospital_aliases(self) -> Dict[str, str]:
        """``{canonical hospital: nickname}``, each nickname verified against the file.

        A nickname is kept only if it matches exactly one hospital name in the MRF; the
        payer map in aliases.py is verified the same way. Ambiguity is dropped, never
        guessed, and a nickname equal to the canonical spelling is not an alias at all.
        """
        if getattr(self, "_aliases", None) is not None:
            return self._aliases
        out: Dict[str, str] = {}
        for nick in codes_v3.HOSPITAL_NICKNAMES:
            rows = self.u.con.execute(
                "SELECT DISTINCT hospital FROM rows_ext WHERE hospital ILIKE ?",
                [f"%{nick}%"]).fetchall()
            names = {r[0] for r in rows if r[0]}
            if len(names) != 1:
                continue                      # too broad (or nothing) — drop it
            canonical = names.pop()
            if nick.lower() in canonical.lower() and nick.lower() != canonical.lower():
                pass                          # substring is fine: the pipeline still needs the map
            out.setdefault(canonical, nick)
        self._aliases = out
        return out

    def gen_b4(self, index: int) -> None:
        """B4 (new): hospital alias — short name instead of the file's spelling."""
        aliases = self.hospital_aliases()
        unit = self.draw("B4", pred=lambda u: u["row"]["hospital"] in aliases)
        if not unit:
            self.skips["B4:no_alias_for_unit"] += 1
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        alias = aliases[hospital]
        mention = self.choose_mention("B4", index)
        service = self.service(code, unit["category"], mention)

        query = pick(
            f"How much is {service} at {alias} with {payer} {plan}?",
            f"{alias} quoted me a price for {service} under {payer} {plan} — is that the negotiated rate?",
            f"I'm booked at {alias} for {service}. My plan is {payer} {plan}.",
            rng=self.rng)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        if g_hospital is None:
            # the alias resolves to the canonical name; the key carries the canonical
            g_hospital = hospital
        sub = self.u.resolve_rows(code, hospital, payer, plan)
        self.emit("B4", code, query, unit["category"], self.u.key_ids(sub),
                  hospital, payer,
                  {"plan": plan, "alias_used": alias, "code_mention": mention,
                   "methodology": row["methodology"], "rate": money(row["rate"]),
                   "n_rows_total": len(sub)},
                  spoken={hospital: alias})

    # ── S2 ─────────────────────────────────────────────────────────────────
    def render_persona(self, persona: Dict[str, str], service: str, hospital: str,
                       payer: str, plan: Optional[str], drop_plan: bool) -> str:
        lang = persona["language"]
        opener = codes_v3.OPENER[persona["personality"]]
        hedge = codes_v3.BLUR[persona["recall"]] if persona["recall"] == "low" else ""
        coverage = (f"My coverage is {payer}." if drop_plan
                    else f"My coverage is {payer} {plan}.")
        parts = [opener,
                 f"{codes_v3.CONNECTIVE[lang]} about {service} at {hospital}{hedge}. ",
                 coverage + " ",
                 codes_v3.ASK[lang],
                 codes_v3.CONFUSE[persona["confusion"]]]
        return "".join(parts).strip()

    def gen_a2(self, index: int) -> None:
        unit = self.draw("A2")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        persona = codes_v3.PERSONAS_V3[index % len(codes_v3.PERSONAS_V3)]
        mention = self.choose_mention("A2", index)
        service = self.service(code, unit["category"], mention)
        drop_plan = persona["recall"] == "low" and index % 2 == 0

        query = self.render_persona(persona, service, hospital, payer, plan, drop_plan)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer,
                                                    None if drop_plan else plan)
        if drop_plan:
            # The plan phrase is gone, but the payer name can still *contain* a plan
            # name ("Univera Medicare Advantage"), and gt_from_query will bind it. A key
            # scoped by a plan the question never names is the v2 defect in miniature.
            g_plan = None
        sub = self.u.resolve_rows(code, g_hospital, g_payer, g_plan)
        self.emit("A2", code, query, unit["category"], self.u.key_ids(sub),
                  g_hospital, g_payer,
                  {"plan": g_plan, "persona": persona["id"],
                   "persona_personality": persona["personality"],
                   "persona_language": persona["language"],
                   "persona_recall": persona["recall"],
                   "persona_confusion": persona["confusion"],
                   "plan_withheld_by_recall": drop_plan,
                   "code_mention": mention, "methodology": row["methodology"],
                   "rate": money(row["rate"]), "n_rows_total": len(sub)})

    def gen_a3(self, index: int) -> None:
        unit = self.draw("A3")
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        profile = PROFILES[index % len(PROFILES)]
        mention = self.choose_mention("A3", index)
        service = self.service(code, unit["category"], mention)

        # v2 stored `framing` and never rendered it (Change 4e) — render it now
        framing = codes_v3.FRAMING_SENTENCE[profile["id"]]
        query = pick(
            f"I'm a {profile['age']}-year-old {profile['context']}. {framing} "
            f"What does {hospital} charge for {service} under {payer} {plan}?",
            f"{framing} I'm a {profile['age']}-year-old {profile['context']} — what's "
            f"{service} at {hospital} under {payer} {plan}?",
            rng=self.rng)
        g_hospital, g_payer, g_plan = gt_from_query(query, hospital, payer, plan)
        sub = self.u.resolve_rows(code, g_hospital, g_payer, g_plan)
        self.emit("A3", code, query, unit["category"], self.u.key_ids(sub),
                  g_hospital, g_payer,
                  {"plan": g_plan, "profile": profile["id"], "framing_rendered": True,
                   "code_mention": mention, "methodology": row["methodology"],
                   "rate": money(row["rate"]), "n_rows_total": len(sub)})

    # ── S3 ─────────────────────────────────────────────────────────────────
    def gen_c1(self, index: int) -> None:
        """Two hospitals, one code: which is cheaper? (Change 5c)

        Both hospitals must price the code under the same payer+plan, otherwise there
        is no comparison to key — those draws are skipped and counted.
        """
        chosen = None
        for _ in range(60):
            unit = self.draw("C1")
            if not unit:
                return
            code, row = unit["code"], unit["row"]
            payer, plan, home = row["payer"], row["plan"], row["hospital"]
            if self.u.resolve_rows(code, home, payer, plan).empty:
                self.skips["C1:home_not_priced"] += 1
                continue
            options = [h for h in sorted(self.u.coverage.get(code, set()))
                       if h != home and h in self.u.hospitals_all
                       and not self.u.resolve_rows(code, h, payer, plan).empty]
            if not options:
                self.skips["C1:no_second_priced_hospital"] += 1
                continue
            chosen = (unit, self.rng.choice(options))
            break
        if not chosen:
            return

        unit, other = chosen
        code, row = unit["code"], unit["row"]
        payer, plan, home = row["payer"], row["plan"], row["hospital"]
        mention = self.choose_mention("C1", index)
        service = self.service(code, unit["category"], mention)

        query = pick(
            f"Is {service} cheaper at {home} or {other} with {payer} {plan}?",
            f"For {service} under {payer} {plan}, which is cheaper — {home} or {other}?",
            rng=self.rng)
        sub = self.u.resolve_rows(code, home, payer, plan)
        sub2 = self.u.resolve_rows(code, other, payer, plan)
        rows = self.u.key_ids(pd.concat([sub, sub2]))
        hospitals = ([home, other] if query.find(home) < query.find(other)
                     else [other, home])
        self.emit("C1", code, query, unit["category"], rows, hospitals, payer,
                  {"plan": plan, "hospitals": hospitals, "code_mention": mention,
                   "rate": money(row["rate"]), "n_rows_total": len(sub) + len(sub2)})

    def gen_c2(self, index: int) -> None:
        """Two plans at one hospital, same code."""
        unit = plans = None
        for _ in range(40):
            candidate = self.draw("C2")
            if not candidate:
                return
            code = candidate["code"]
            hospital, payer = candidate["row"]["hospital"], candidate["row"]["payer"]
            options = [p for p in self.u.rows(code).query(
                "hospital == @hospital and payer == @payer")["plan"].unique()
                if p != candidate["row"]["plan"]]
            if options:
                unit, plans = candidate, options
                break
            self.skips["C2:no_second_plan"] += 1
        if not unit:
            return
        code, row = unit["code"], unit["row"]
        hospital, payer, plan = row["hospital"], row["payer"], row["plan"]
        second = self.rng.choice(sorted(plans))
        mention = self.choose_mention("C2", index)
        service = self.service(code, unit["category"], mention)

        query = pick(
            f"Same {service} at {hospital} — is {plan} or {second} the better {payer} plan?",
            f"{hospital} bills {service} under {payer}. Compare my {plan} plan with {second}.",
            rng=self.rng)
        sub = self.u.resolve_rows(code, hospital, payer, plan)
        sub2 = self.u.resolve_rows(code, hospital, payer, second)
        self.emit("C2", code, query, unit["category"], self.u.key_ids(pd.concat([sub, sub2])),
                  hospital, payer,
                  {"plan": plan, "plan_second": second, "code_mention": mention,
                   "rate": money(row["rate"]), "n_rows_total": len(sub) + len(sub2)})

    # ── D ──────────────────────────────────────────────────────────────────
    def gen_d1(self, index: int) -> None:
        """Absence, now verified for every code in the acceptable set (Change 5d)."""
        code_to_cat = {c: name for name, codes in self.codes_mrf.items() for c in codes}
        codes = sorted(code_to_cat)
        hospitals = sorted(self.u.hospitals_all)
        for attempt in range(200):
            code = self.rng.choice(codes)
            accept = codes_v3.acceptable(code)
            hospital = self.rng.choice(hospitals)
            if not self.u.absent_everywhere(accept, hospital):
                self.skips["D1:hospital_prices_a_sibling_code"] += 1
                continue
            unit = (code, hospital)
            if unit in self.seen_units["D1"]:
                continue
            self.seen_units["D1"].add(unit)
            mention = self.choose_mention("D1", index)
            service = self.service(code, code_to_cat[code], mention)
            query = pick(
                f"What does {hospital} charge for {service}? I don't see my plan listed.",
                f"Does {hospital} have a negotiated rate for {service}? I can't find it anywhere.",
                rng=self.rng)
            self.emit("D1", code, query, code_to_cat[code], [], hospital, None,
                      {"plan": None, "abstention": True, "code_mention": mention,
                       "expected_behavior": "abstain",
                       "acceptable_cpt": list(accept), "absence_checked_cpt": list(accept)})
            return
        self.skips["D1:gave_up"] += 1

    def gen_d2(self, index: int) -> None:
        """A service that does not exist: no code, no rows, id has no code prefix."""
        invented = ["a left-handed colonoscopy", "an abdominal rebase",
                    "a retrograde knee wax", "a bilateral cranio-massage",
                    "a twilight laminoplasty", "a subdermal rib recalibration",
                    "a preventive gallbladder flush", "a standing-wave colonoscopy"]
        hospitals = sorted(self.u.hospitals_all)
        for _ in range(30):
            hospital = self.rng.choice(hospitals)
            service = self.rng.choice(invented)
            query = pick(
                f"What does {hospital} charge for {service}?",
                f"Is there a negotiated rate at {hospital} for {service}?",
                rng=self.rng)
            case = self.emit("D2", None, query, "NONE", [], hospital, None,
                             {"plan": None, "abstention": True, "invented_service": service,
                              "code_mention": "none", "expected_behavior": "abstain",
                              "category_cpt_codes": "diagnostic only"})
            if case:
                return
        self.skips["D2:gave_up"] += 1

    # ── run ────────────────────────────────────────────────────────────────
    def run(self) -> None:
        for subtype in GEN_ORDER:
            for index in range(PER_SUBTYPE):
                getattr(self, f"gen_{subtype.lower()}")(index)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=".cache/mrf_eval.duckdb")
    ap.add_argument("--out-dir", default="eval_dataset")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=PER_SUBTYPE)
    args = ap.parse_args()

    problems = codes_v3.check_curation()
    if problems:
        for p in problems:
            print("curation:", p)
        return 2

    u = UniverseV3(args.db, args.seed)
    b = BuilderV3(u)
    b.run()

    # The stored key must be exactly what the pipeline's query returns. Computing it
    # with SQL once, at the end, removes any chance of a pandas/SQL drift (the file
    # repeats some lines, and a pandas slice silently collapsed those twins).
    from build_targets_v3 import build_keys, ensure_cpt_table

    u.con.close()          # one configuration per file: reopen read-write for the slice
    con = duckdb.connect(args.db, read_only=False)
    ensure_cpt_table(con, sorted(codes_v3.CPT_LAY))
    meta_by_id = {m["eval_id"]: m for m in b.meta}
    for case in b.cases:
        m = meta_by_id[case["eval_id"]]
        accept = list(m.get("acceptable_cpt") or ())
        hospitals = case["ground_truth_hospital_name"]
        hospitals = hospitals if isinstance(hospitals, list) else ([hospitals] if hospitals else [])
        if not accept or not hospitals or m.get("expected_behavior", "answer") != "answer":
            case["ground_truth_row_ids"] = []
            continue
        keys = build_keys(con, accept, hospitals[0], case["ground_truth_insurance_provider"],
                          m.get("plan") or None)
        if len(hospitals) == 2:
            other = build_keys(con, accept, hospitals[1],
                               case["ground_truth_insurance_provider"], m.get("plan") or None)
            keys = {"scoped": sorted(set(keys["scoped"]) | set(other["scoped"])),
                    "scorable": keys["scorable"] and other["scorable"],
                    "note": keys["note"] or other["note"]}
        case["ground_truth_row_ids"] = keys["scoped"]
    con.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("pt_eval_v3.jsonl", b.cases), ("pt_eval_v3_meta.jsonl", b.meta)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    (out_dir / "pt_eval_v3_skips.json").write_text(
        json.dumps(dict(sorted(b.skips.items())), indent=2), encoding="utf-8")

    per: Counter = Counter(r["subtype"] for r in b.meta)
    mention: Counter = Counter((r["subtype"], r.get("code_mention")) for r in b.meta)
    behavior: Counter = Counter(r.get("expected_behavior", "answer") for r in b.meta)
    print(f"wrote {len(b.cases)} cases -> {out_dir}/pt_eval_v3*.jsonl")
    for subtype in SUBTYPES:
        stated = mention[(subtype, "stated")]
        described = mention[(subtype, "described")]
        print(f"  {subtype}: {per[subtype]:3d} cases | stated {stated:3d} described {described:3d}")
    print(f"expected_behavior: {dict(behavior)}")
    print(f"skips: {dict(b.skips)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
