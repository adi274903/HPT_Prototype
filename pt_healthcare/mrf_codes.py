"""The billing codes the price file actually prices.

The code index (Qdrant, and its export ``eval_dataset/code_catalog.json.gz``) holds
every CPT/HCPCS code ever loaded: 15,927 "CPT" and 13,497 HCPCS entries. The UPMC
price file prices far fewer (2026-12-04 snapshot: 6,742 CPT and 1,944 HCPCS Level II
codes). Only 42% of the index's CPT entries and 14% of its HCPCS entries have a price
anywhere, and the rest include lookalikes that read almost exactly like the billed
code: 27490 "Arthroscopy, knee, for meniscus repair" (priced nowhere) next to 29882
"Arthroscopy, knee, surgical; meniscus repair, medial OR lateral" (15 hospitals).
A model choosing between the two cannot tell them apart; this list can.

A code is read from either MRF column (the HCPCS column also carries CPT-shaped codes)
and normalised: a modifier suffix is dropped ("45378-PT", "P9017BL" -> 45378, P9017),
and anything not shaped like a CPT or HCPCS Level II code (10-digit charge numbers,
"(BLANK)", local W-Z codes) is ignored.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

# CPT: five digits, or four digits plus A (vaccines), F/T (Category II/III),
# M (lab algorithms) or U (lab analyses). HCPCS Level II: a letter A-V plus four
# digits. An optional two-character modifier may follow, with or without a hyphen
# (group 2).
CODE_SHAPE = r"^([0-9]{4}[0-9AFMTU]|[A-V][0-9]{4})(?:-?([A-Z0-9]{2}))?$"
_CODE_RX = re.compile(CODE_SHAPE)

# A professional (physician) line: modifier 26 on the code — 1,397 rows over 48 codes
# in the 2026-12-04 snapshot — or a description that says it is a fee ("PRO FEE LEVEL
# 3", "CYTO PROF FEE"). Plain "PROFESSIONAL" is not enough: CPT descriptors say
# "physician or other qualified health care professional", and "PF" there means
# preservative-free.
PROFESSIONAL_MODIFIER = "26"
PROFESSIONAL_RX = (r"PROFESSIONAL FEE|PROFESSIONAL COMPONENT|PROF FEE|PRO FEE"
                   r"|PHYSICIAN FEE|PHYS FEE|PROF COMP")

#: One row per priced code over the eval's ``rows_ext`` table. "Priced" means a
#: negotiated rate exists, matching the eval's price lookup (``rate IS NOT NULL``).
#: The hospitals' own descriptions are kept: the most common one and the top three,
#: plus whether any line is a professional fee (see ``PROFESSIONAL_RX``).
def mrf_codes_sql(description: str = "trim(description)") -> str:
    """The query, for a ``rows_ext`` with (default) or without a description column
    (pass ``"NULL"``: older test databases have none)."""
    return f"""
    WITH raw AS (
        SELECT upper(trim(cpt)) AS raw, hospital, {description} AS description
        FROM rows_ext WHERE cpt IS NOT NULL AND rate IS NOT NULL
        UNION ALL
        SELECT upper(trim(hcpcs)) AS raw, hospital, {description} AS description
        FROM rows_ext WHERE hcpcs IS NOT NULL AND rate IS NOT NULL
    ), norm AS (
        SELECT regexp_extract(raw, '{CODE_SHAPE}', 1) AS code,
               hospital, description,
               (regexp_extract(raw, '{CODE_SHAPE}', 2) = '{PROFESSIONAL_MODIFIER}'
                OR regexp_matches(upper(coalesce(description, '')), '{PROFESSIONAL_RX}'))
                   AS professional
        FROM raw
    ), codes AS (
        SELECT code, count(DISTINCT hospital) AS n_hospitals, count(*) AS n_rows,
               bool_or(professional) AS has_professional
        FROM norm WHERE code <> '' GROUP BY code
    ), descs AS (
        SELECT code, description,
               row_number() OVER (PARTITION BY code ORDER BY count(*) DESC, description) AS rk
        FROM norm
        WHERE code <> '' AND description IS NOT NULL AND description <> ''
        GROUP BY code, description
    )
    SELECT c.code,
           CASE WHEN regexp_matches(c.code, '^[A-V]') THEN 'HCPCS' ELSE 'CPT' END AS family,
           c.n_hospitals,
           c.n_rows,
           max(CASE WHEN d.rk = 1 THEN d.description END) AS mrf_description,
           string_agg(d.description, ' | ' ORDER BY d.rk) FILTER (WHERE d.rk <= 3)
               AS mrf_descriptions,
           c.has_professional
    FROM codes c LEFT JOIN descs d ON d.code = c.code
    GROUP BY c.code, c.n_hospitals, c.n_rows, c.has_professional
"""


MRF_CODES_SQL = mrf_codes_sql()


def normalize(raw: Any) -> str:
    """The base code in ``raw``, upper-cased, or "" when it is not a code."""
    match = _CODE_RX.match(str(raw or "").strip().upper())
    return match.group(1) if match else ""


def family(code: str) -> str:
    """``HCPCS`` for a letter-first code, else ``CPT``."""
    return "HCPCS" if code[:1].isalpha() else "CPT"


def from_frame(mrf_data: Any) -> Dict[str, Dict[str, Any]]:
    """``{code: {"n_hospitals", "mrf_description", "has_professional"}}`` from the
    app's in-memory MRF DataFrame.

    The live pipeline prices from this frame with :func:`pricing.sql_answer`, which
    does not require a negotiated rate, so here a code counts if any row lists it.
    """
    import pandas as pd

    def column(name: str) -> "pd.Series":
        if name in mrf_data.columns:
            return mrf_data[name]
        return pd.Series([""] * len(mrf_data), index=mrf_data.index)

    hospital, description = column("hospital_name"), column("description")
    parts = []
    for name in ("CPT", "HCPCS"):
        if name not in mrf_data.columns:
            continue
        found = (mrf_data[name].dropna().astype(str).str.strip().str.upper()
                 .str.extract(CODE_SHAPE))
        text = description.loc[found.index].fillna("").astype(str).str.strip()
        parts.append(pd.DataFrame({
            "code": found[0],
            "hospital": hospital.loc[found.index],
            "description": text,
            "professional": (found[1] == PROFESSIONAL_MODIFIER)
                            | text.str.upper().str.contains(PROFESSIONAL_RX, regex=True),
        }))

    if not parts:
        return {}

    long = pd.concat(parts).dropna(subset=["code"])
    long = long[long["code"] != ""]
    n_hospitals = long.groupby("code")["hospital"].nunique()
    named = long[long["description"] != ""]
    top = (named.groupby(["code", "description"]).size().reset_index(name="n")
           .sort_values(["code", "n", "description"], ascending=[True, False, True])
           .drop_duplicates("code").set_index("code")["description"])
    has_professional = long.groupby("code")["professional"].any()

    return {
        code: {
            "n_hospitals": int(count),
            "mrf_description": str(top.get(code, "")),
            "has_professional": bool(has_professional.get(code, False)),
        }
        for code, count in n_hospitals.items()
    }



def candidate_fields(info: Dict[str, Any]) -> Dict[str, Any]:
    """Fields a priced candidate carries into the decision prompt, beside the index
    descriptor: how many hospitals bill it, how they describe it, and whether some of
    its lines are professional fees. Separate fields, so the descriptor's length
    limit cannot cut them off."""
    fields: Dict[str, Any] = {"hospitals": int(info.get("n_hospitals") or 0)}
    if info.get("mrf_description"):
        fields["billed_as"] = str(info["mrf_description"])
    if info.get("has_professional"):
        fields["professional_fee"] = True
    return fields


def merge_candidates(
    searched: Iterable[Mapping[str, Any]],
    proposed: Iterable[str],
    priced: Mapping[str, Mapping[str, Any]],
    index_text: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """One candidate list from the search and the model's own codes, for consensus.

    ``searched`` are the (already priced-narrowed) search candidates, ``proposed``
    the codes the model named before seeing them, ``index_text`` the index
    descriptor of each proposed code ("" when the index does not hold it: such a
    code is dropped as made up). Each entry says where it came from -- "search",
    "model", or "search+model" when both found it -- and carries the price-file
    context. A proposed code the price file does not price stays in the list with
    ``hospitals`` 0, so the right code can still win and answer "no published
    price". Sorted by code: position must carry no meaning.
    """
    merged: Dict[str, Dict[str, Any]] = {}

    for item in searched:
        code = str(item.get("code", "")).strip().upper()
        if not code or code in merged:
            continue
        entry = {"code": code, "family": family(code), "source": "search",
                 "text": str(item.get("text") or item.get("description") or "")}
        info = priced.get(code)
        entry.update(candidate_fields(info) if info else {"hospitals": 0})
        merged[code] = entry

    for raw in proposed:
        code = normalize(raw)
        if not code:
            continue
        if code in merged:
            merged[code]["source"] = "search+model"
            continue
        text = str(index_text.get(code) or "")
        if not text:
            continue  # not in the index: a made-up or retired code
        entry = {"code": code, "family": family(code), "source": "model", "text": text}
        info = priced.get(code)
        entry.update(candidate_fields(info) if info else {"hospitals": 0})
        merged[code] = entry

    return [merged[code] for code in sorted(merged)]


def split_families(candidates: Iterable[Mapping[str, Any]]) -> tuple:
    """(CPT candidates, HCPCS candidates) from a merged list."""
    cpt: List[Dict[str, Any]] = []
    hcpcs: List[Dict[str, Any]] = []
    for item in candidates:
        (hcpcs if item.get("family") == "HCPCS" else cpt).append(dict(item))
    return cpt, hcpcs
