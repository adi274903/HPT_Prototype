"""Intent analysis: one query in, one tool name out.

What the patient asks decides *which* capability runs; the capabilities
themselves are tools. There are two:

* ``price``   — what something will cost. The body of this tool is
  ``HealthcarePricingPipeline``, the existing 7-step orchestration, unchanged.
* ``lookup``  — what a *specific* billing code means. The query named a code, so
  the descriptor is fetched exactly from the index and the answer is grounded in
  it. Never from memory: CPT is reissued every January and a remembered
  definition may be wrong.
* ``explain`` — a general question about a procedure, test or condition, with no
  code named. Answered straight from MedGemma, which is a clinical model and knows
  this material. No retrieval happens, so there is no query vector to get wrong.

Selection is deterministic first. Choosing the wrong tool produces a
confidently wrong-shaped answer, so this must not depend on sampling from a 4B
clinical fine-tune. The model contributes a hint only where the lexical cues run
out, which is the one place rules genuinely cannot decide.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional

from .parsing import strip_thought

PRICE = "price"
LOOKUP = "lookup"
EXPLAIN = "explain"

#: Every tool name a classifier may return.
TOOL_NAMES = (PRICE, LOOKUP, EXPLAIN)

#: A request about money, in the words patients use.
PRICE_CUES = (
    "cost",
    "costs",
    "price",
    "prices",
    "pricing",
    "how much",
    "charge",
    "charges",
    "charged",
    "billed",
    "billing",
    "bill",
    "pay",
    "pays",
    "paying",
    "payment",
    "out of pocket",
    "out-of-pocket",
    "deductible",
    "coinsurance",
    "copay",
    "co-pay",
    "coverage",
    "covered",
    "reimburse",
    "reimbursed",
    "reimbursement",
    "negotiated",
    "discount",
    "cash price",
    "afford",
    "affordable",
    "cheaper",
    "cheapest",
    "expense",
    "expenses",
    "expensive",
    "estimate",
    "quote",
    "fee",
    "fees",
    "money",
    "dollar",
    "dollars",
    "spend",
    "$",
)

# Word boundaries, because substring matching would fire on "rate" inside
# "accurate" and route a definition question down the price path.
_PRICE_RE = re.compile(
    r"\b(?:%s)\b" % "|".join(re.escape(cue) for cue in PRICE_CUES),
    re.IGNORECASE,
)

# CPT is 5 digits; Category II/III are 4 digits plus F or T; HCPCS Level II is a
# letter plus 4 digits. The bare-code case is the one the model must never decide.
_CODE_PATTERNS = (
    re.compile(r"\b\d{5}\b"),
    re.compile(r"\b\d{4}[FTft]\b"),
    re.compile(r"\b[A-Za-z]\d{4}\b"),
)


# Codes the user *stated*, strict enough to bypass retrieval. Patients copy them
# off a bill, so they come as lists: "CPT 45378, 45380, 88305",
# "CPT codes 45378 and 45380", "codes: 45378 / 88305", "45378-59" (a modifier).
_CODE = r"(?:[0-9]{4}[0-9A-Z]|[A-Z][0-9]{4})"
_MODIFIER = r"(?:-[0-9A-Z]{2})*"
_SEPARATOR = r"\s*(?:[,/;&+]|\band\b|\bor\b)?\s*"

# A keyword, then every code in the run that follows it.
STATED_LIST_RX = re.compile(
    rf"\b(?:(?:CPT|HCPCS)(?:\s+codes?)?|codes?)\s*#?:?\s*"
    rf"({_CODE}{_MODIFIER}(?:{_SEPARATOR}{_CODE}{_MODIFIER})*)\b",
    re.IGNORECASE,
)
_CODE_IN_LIST_RX = re.compile(rf"\b({_CODE})\b", re.IGNORECASE)

# A HCPCS Level II code needs no keyword: letter A-V plus four digits is
# distinctive ("J1815 insulin").
BARE_HCPCS_RX = re.compile(r"\b([A-V][0-9]{4})\b")

# A bare CPT-shaped number does need one, since it could be a zip code
# ("UPMC 15213")... unless two or more appear: a zip code does not come in a list
# of codes. Not after "$" or ".", so "$12345" and "1.50000" are not codes.
_BARE_CPT_RX = re.compile(r"(?<![$.])\b([0-9]{4}[0-9A-Z])\b", re.IGNORECASE)


@dataclass
class Intent:
    """Which tool should run, and why."""

    tool: str
    codes: List[str] = field(default_factory=list)
    reason: str = ""
    #: "rules" when the lexical pass decided, "model" when the hint did,
    #: "default" when nothing matched and we fell back.
    source: str = "rules"


def extract_codes(query: str) -> List[str]:
    """Bare CPT/HCPCS codes in the query, upper-cased, first-seen order."""
    found: List[str] = []

    for pattern in _CODE_PATTERNS:
        for match in pattern.findall(query or ""):
            code = match.upper()
            if code not in found:
                found.append(code)

    return found


def stated_codes(query: str) -> List[str]:
    """Codes the user typed as codes, upper-cased, first-seen order.

    Stricter than :func:`extract_codes`: the price path uses these in place of
    retrieval, so a lone zip code must not be read as a CPT code. Whatever this
    returns is still checked against the code index before it is priced.
    """
    text = query or ""
    hits: List[tuple] = []
    runs: List[tuple] = []

    for run in STATED_LIST_RX.finditer(text):
        runs.append(run.span(1))
        for code in _CODE_IN_LIST_RX.finditer(run.group(1)):
            hits.append((run.start(1) + code.start(), code.group(1)))

    for code in BARE_HCPCS_RX.finditer(text):
        hits.append((code.start(), code.group(1)))

    # Only numbers outside a keyword's list count towards "two or more", so
    # "CPT 45378 at UPMC 15213" does not turn the zip code into a list.
    bare = [
        code for code in _BARE_CPT_RX.finditer(text)
        if not any(start <= code.start() < end for start, end in runs)
    ]
    if len(bare) >= 2:
        hits.extend((code.start(), code.group(1)) for code in bare)

    found: List[str] = []

    for _, code in sorted(hits):
        code = code.upper()
        if code not in found:
            found.append(code)

    return found


def is_hcpcs(code: str) -> bool:
    """Letter first is HCPCS Level II; CPT Category II/III codes end in a letter."""
    return code[:1].isalpha()


def has_price_cue(query: str) -> bool:
    """True when the wording can only be a question about money."""
    return bool(_PRICE_RE.search(query or ""))


def lexical_intent(
    query: str,
    entities: Optional[Mapping[str, Any]] = None,
) -> Optional[Intent]:
    """Rule-based selection, or ``None`` when no cue matched at all.

    Precedence is deliberate:

    1. price wording — explicit, and it wins even when a code is present, so
       "how much does 45378 cost at UPMC" prices rather than defines;
    2. a named facility or payer — naming your hospital or plan is a price
       signal even without the word "cost", and it beats a code: "45378, 45380
       at UPMC Presby", copied off a bill, asks what those cost there;
    3. a bare code — "what is CPT 45378" is a lookup;
    4. nothing — the caller decides.
    """
    codes = extract_codes(query)

    if has_price_cue(query):
        return Intent(PRICE, codes, "price wording in the query")

    entities = entities or {}

    if any(entities.get(key) for key in ("hospital", "insurer")):
        return Intent(PRICE, codes, "names a facility or payer")

    if codes:
        return Intent(LOOKUP, codes, "bare code in the query")

    return None


def classify(
    query: str,
    engine: Optional[Any] = None,
    entities: Optional[Mapping[str, Any]] = None,
) -> Intent:
    """Pick the tool for ``query``.

    ``engine`` is optional and only consulted when the lexical pass finds no cue
    at all — the resident case, where rules have nothing to go on. A model that
    is missing, broken or nonsensical degrades to the ``explain`` default rather
    than raising: a routing failure must not take down the request.
    """
    lexical = lexical_intent(query, entities)

    if lexical is not None:
        return lexical

    hinted = model_intent(engine, query)

    if hinted is not None:
        return hinted

    return Intent(
        EXPLAIN,
        [],
        "no price, code or facility cue",
        source="default",
    )


def model_intent(engine: Optional[Any], query: str) -> Optional[Intent]:
    """Ask the model to break the tie, or ``None`` if it cannot.

    Returns ``None`` for a missing engine, an exception, or an answer that names
    no tool *or more than one*. That last case matters: MedGemma's reasoning trace
    routinely names every option it is weighing, so matching against the whole
    response finds the rejected ones too. Only the text after ``<unused95>``
    counts, matches must be whole words, and an ambiguous answer defers to the
    caller's default rather than guessing.
    """
    if engine is None:
        return None

    try:
        raw = engine.classify_intent(query)
    except Exception:
        return None

    answer = strip_thought(raw).lower()

    found = [
        name for name in TOOL_NAMES if re.search(rf"\b{re.escape(name)}\b", answer)
    ]

    if len(found) != 1:
        return None

    return Intent(
        found[0],
        extract_codes(query),
        "model hint",
        source="model",
    )
