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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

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


def _stem(text: str, words: int = 3) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold())[:words])


def family_siblings(
    anchors: Iterable[str],
    describe: Callable[[List[str]], Mapping[str, str]],
    priced: Mapping[str, Mapping[str, Any]],
    span: int = 20,
    per_anchor: int = 4,
) -> Dict[str, str]:
    """Priced codes from the same descriptor family as each anchor: ``{code: text}``.

    The search ranks by similarity of whole descriptors, so the code next to the
    right one often stands in for it: "chest x-ray, just one front view" retrieved
    71048 (4 or more views) and never 71045 (single view); "without and then with
    contrast" retrieved 70551 and 70552 and never 70553. All 13 code misses on the
    2026-12-17 v4 run were of this kind, the key code absent from the candidates.
    CPT numbers a family's variants next to each other under one stem
    ("Radiologic examination, chest", "Arthroscopy, knee, surgical"), so for each
    5-digit anchor this adds the nearest priced codes within ``span`` whose
    descriptor opens with the same three words. ``describe`` maps codes to their
    index descriptor ("" when the index lacks one).
    """
    anchors = [code for code in dict.fromkeys(normalize(a) for a in anchors) if code.isdigit()]
    if not anchors:
        return {}

    nearby = {anchor: [f"{int(anchor) + step:05d}" for offset in range(1, span + 1)
                       for step in (-offset, offset) if 0 < int(anchor) + step <= 99999]
              for anchor in anchors}
    wanted = sorted({code for codes in nearby.values() for code in codes if code in priced}
                    | set(anchors))
    text = {code: str(value or "") for code, value in describe(wanted).items()}

    found: Dict[str, str] = {}
    for anchor in anchors:
        stem = _stem(text.get(anchor, ""))
        if not stem:
            continue
        kept = 0
        for code in nearby[anchor]:
            if kept >= per_anchor:
                break
            if code in priced and text.get(code) and _stem(text[code]) == stem:
                kept += 1
                if code not in anchors:
                    found.setdefault(code, text[code])
    return found


#: "without contrast and then with contrast", "without then with", "with and without".
_BOTH_PHASES = re.compile(
    r"\bwithout\b(?:\s+contrast)?[\s,]+(?:and\s+then|and|then|followed\s+by)\s+with\b"
    r"|\bwith\s+and\s+without\b|\bbefore\s+and\s+after\s+contrast\b",
    re.IGNORECASE)
_COMBINED = re.compile(r"without contrast.*followed by contrast", re.IGNORECASE)
_PHASE = re.compile(r"[;,]?\s*(?:without|with)\s+contrast.*$", re.IGNORECASE)


def _imaging_stem(text: str) -> str:
    """The study without its contrast phase: "Computed tomography, abdomen"."""
    return _PHASE.sub("", str(text)).strip(" ;,").casefold()


def combined_contrast_codes(
    codes: Sequence[str],
    question: str,
    describe: Callable[[List[str]], Mapping[str, str]],
    priced: Mapping[str, Mapping[str, Any]],
    span: int = 20,
) -> List[str]:
    """Swap a "without" / "with" contrast pair for the study that does both.

    CPT bills an imaging study done without and then with contrast as one code
    ("..., without contrast material, followed by contrast material(s) and further
    sections": 70553, 74170, 74178), never as the two single-phase codes. Asked for
    exactly that, MedGemma returned the pair (70551 + 70552, 74150 + 74160, 74176 +
    74177: 3 of the 13 code misses on the 2026-12-17 v4 run). When the question asks
    for both phases, each single-phase code is replaced by the priced combined code
    of the same study; anything else is returned unchanged.
    """
    codes = list(codes)
    if not codes or not _BOTH_PHASES.search(question or ""):
        return codes

    numeric = [code for code in codes if code.isdigit()]
    nearby = sorted({f"{int(code) + step:05d}" for code in numeric for step in range(-span, span + 1)
                     if 0 < int(code) + step <= 99999})
    text = {code: str(value or "") for code, value in describe(nearby).items()}

    out: List[str] = []
    for code in codes:
        own = text.get(code, "")
        if code.isdigit() and own and not _COMBINED.search(own) and re.search(r"contrast", own, re.I):
            stem = _imaging_stem(own)
            combined = [other for other in nearby
                        if other in priced and _COMBINED.search(text.get(other, ""))
                        and _imaging_stem(text[other]) == stem]
            if combined:
                code = min(combined, key=lambda other: abs(int(other) - int(code)))
        if code not in out:
            out.append(code)
    return out


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def descriptor_index(catalog: Mapping[str, Mapping[str, str]], min_words: int = 4) -> Dict[str, List[str]]:
    """``{normalised descriptor: [codes]}`` for every index descriptor of at least
    ``min_words`` words, for quoted_descriptor_codes."""
    index: Dict[str, List[str]] = {}
    for family_codes in catalog.values():
        for code, text in family_codes.items():
            words = _norm_words(text)
            if len(words.split()) >= min_words:
                index.setdefault(words, []).append(str(code).upper())
    return index


def quoted_descriptor_codes(question: str, descriptors: Mapping[str, Sequence[str]],
                            priced: Mapping[str, Any]) -> Dict[str, str]:
    """Priced codes whose index descriptor the question quotes word for word.

    A question that spells out the official descriptor ("billing revision or
    replacement, knee joint") names its code as surely as one that types it, but the
    categorizer may keep only part of it ("knee joint") and the search then never
    sees the code. On the 720 v3 questions, 30 quote a descriptor of 4+ words for a
    priced code, and all 30 are that question's key code. A descriptor inside a
    longer quoted one is dropped, so the longest quote wins.
    """
    text = f" {_norm_words(question)} "
    quoted = [words for words in descriptors if f" {words} " in text]
    quoted = [words for words in quoted
              if not any(other != words and f" {words} " in f" {other} " for other in quoted)]
    return {code: words for words in quoted for code in descriptors[words] if code in priced}


#: An imaging-guidance code: "Ultrasound guidance for biopsy", "Fluoroscopic
#: guidance for needle placement". Billed with a procedure, never the procedure.
_GUIDANCE = re.compile(
    r"^(?:ultrasound|ultrasonic|fluoroscopic|computed tomography|magnetic resonance"
    r"|mammographic|radiological|stereotactic)\s+guidance\b", re.IGNORECASE)


def drop_guidance(codes: Sequence[str], describe: Callable[[List[str]], Mapping[str, str]]) -> List[str]:
    """The codes without imaging-guidance add-ons, when a procedure code is also there.

    Asked about "an upper scope with ultrasound and a fine needle sample", MedGemma
    picked 43238 and 76942 (ultrasound guidance for the needle). Where the asked
    hospital does not price 43238, the answer then quoted the guidance fee as the
    procedure's price. The procedure's price is the answer; guidance alone is kept
    only when it is all that was picked. No v3 key holds a guidance code.
    """
    text = {code: str(value or "") for code, value in describe(list(codes)).items()}
    procedures = [code for code in codes if not _GUIDANCE.search(text.get(code, ""))]
    return procedures if procedures else list(codes)


def merge_candidates(
    searched: Iterable[Mapping[str, Any]],
    proposed: Iterable[str],
    priced: Mapping[str, Mapping[str, Any]],
    index_text: Mapping[str, str],
    siblings: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, Any]]:
    """One candidate list from the search and the model's own codes, for consensus.

    ``searched`` are the (already priced-narrowed) search candidates, ``proposed``
    the codes the model named before seeing them, ``index_text`` the index
    descriptor of each proposed code ("" when the index does not hold it: such a
    code is dropped as made up), ``siblings`` codes from the same family as those
    (family_siblings). Each entry says where it came from -- "search", "model",
    "search+model" when both found it, or "family" -- and carries the price-file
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

    for code, text in (siblings or {}).items():
        if code in merged or not text:
            continue
        entry = {"code": code, "family": family(code), "source": "family", "text": str(text)}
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
