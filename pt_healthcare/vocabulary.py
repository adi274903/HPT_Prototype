"""The closed sets of hospitals and payers present in the MRF.

The categorizer is open-ended NER over free text, which is why it invents things.
On the query "What hospital should i go to for my colonoscopy if I have my
Higmark BCBS plan?" it spent a paragraph deciding whether to emit the literal
string "hospital" as a placeholder, and it returned "Higmark BCBS plan" — the
user's typo, verbatim.

Handing it the values that actually exist in the file turns that job into
slot-filling against a known vocabulary. It also matters downstream: the price
filter is a case-insensitive *substring* match, so a value the model invented
matches no rows at all — or, worse, matches an arbitrary slice of the file and
presents the wrong payer's or facility's prices as the user's.

Two guards live here, both deterministic — they run *after* the model, not instead
of it:

* :func:`column_vocabulary` — read the real hospital and payer names out of the MRF.
* :func:`drop_placeholders` — refuse bare category words even when the model emits
  them anyway. The categorizer prompt used to *ask* for these ("include generic
  references such as 'my hospital'"), which is how ``{"hospital": ["hospital"]}``
  happened.
* :func:`resolve_to_vocabulary` — snap a near miss onto the real entry.

The names are deliberately no longer listed in the prompt. Carrying them inline
cost about 280 tokens and, worse, made the model fill the two categories that had
a list while returning ``medical: []`` for a query that plainly named a procedure.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Iterable, List, Optional, Sequence

#: Values we never want to offer as an entity.
_PLACEHOLDERS = {"nan", "none", "null", "n/a", "-", ""}

#: The reply when no hospital is known. Rates differ by hospital (one code is priced
#: at up to 30 of them), so a figure without one is somebody else's price; the v4
#: answer key expects a clarifying question here (B1 "clarify").
ASK_FOR_HOSPITAL = (
    "Negotiated rates are set hospital by hospital, so I need to know which "
    "hospital or facility you are going to before I can give a price. Which one "
    "is it? If you know your insurance plan, include that too."
)

#: Keep the prompt bounded; a real MRF has tens of these, not thousands.
DEFAULT_LIMIT = 300

#: Bare category words. None of these is a facility name, and the filter is a
#: substring match, so a generic term either matches nothing (leaving no evidence
#: for the answer) or matches a meaningless slice of the file.
GENERIC_HOSPITALS = {
    "hospital",
    "hospitals",
    "the hospital",
    "a hospital",
    "any hospital",
    "my hospital",
    "local hospital",
    "nearby hospital",
    "hospital or clinic",
    "clinic",
    "clinics",
    "doctor",
    "doctors",
    "physician",
    "physicians",
    "provider",
    "providers",
    "facility",
    "facilities",
    "medical center",
    "health system",
    "urgent care",
    "emergency room",
    "emergency department",
    "er",
    "pharmacy",
    "pharmacies",
    "laboratory",
    "lab",
    "imaging center",
    "care center",
}

#: Same idea for payers. "medicare" and "medicaid" are deliberately absent: they
#: are real named values that appear in an MRF, not category words.
GENERIC_INSURERS = {
    "insurance",
    "insurances",
    "the insurance",
    "my insurance",
    "my insurance plan",
    "insurance company",
    "insurance plan",
    "insurance coverage",
    "health insurance",
    "my plan",
    "my health plan",
    "health plan",
    "insurer",
    "insurers",
    "payer",
    "payers",
    "coverage",
    "my coverage",
    "benefits",
}

_GENERIC_BY_KIND = {
    "hospital": GENERIC_HOSPITALS,
    "insurer": GENERIC_INSURERS,
}


def column_vocabulary(
    frame: Any,
    column: str,
    limit: int = DEFAULT_LIMIT,
) -> List[str]:
    """Sorted, de-duplicated values of ``column`` in an MRF DataFrame.

    Returns ``[]`` for a missing column or an empty/absent frame, so callers can
    treat "no vocabulary" as "leave the prompt as it was".
    """
    columns = getattr(frame, "columns", None)
    if columns is None or column not in columns:
        return []

    try:
        series = frame[column].dropna().astype(str).str.strip()
    except Exception:
        return []

    # Case-insensitive: "Upmc Altoona" and "upmc altoona" are one hospital, and
    # the first spelling seen is the one kept.
    seen: dict = {}
    for value in series.tolist():
        key = value.casefold()
        if not value or key in _PLACEHOLDERS:
            continue
        seen.setdefault(key, value)

    return sorted(seen.values(), key=str.casefold)[:limit]


def drop_placeholders(values: Optional[Iterable[str]], kind: str) -> List[str]:
    """Remove bare category words from a categorizer entity list.

    ``kind`` is ``"hospital"`` or ``"insurer"``. An unrecognised ``kind`` passes
    values straight through, so this can only ever remove generic terms.
    """
    generic = _GENERIC_BY_KIND.get(kind)

    kept: List[str] = []
    for value in values or []:
        if not value:
            continue
        if generic is not None and str(value).strip().casefold() in generic:
            continue
        kept.append(value)

    return kept


def resolve_to_vocabulary(
    values: Optional[Iterable[str]],
    vocabulary: Sequence[str],
    cutoff: float = 0.6,
    margin: float = 0.05,
) -> List[str]:
    """Snap near-miss names onto the real values in the price file.

    The filter is a substring match, so a near miss is not a near miss — it is a
    total miss. ``"Highmark Plan"`` does not contain-match ``"Highmark BCBS of
    PA"``, and the query returns no rows at all. Asking the model to use the exact
    string helps but does not guarantee it, so this closes the gap in code.

    Resolution order, first hit wins:

    1. exact match, ignoring case — just take the file's spelling;
    2. the term is a substring of exactly one entry, or one entry is a substring
       of the term (``"highmark"`` -> ``"Highmark BCBS of PA"``,
       ``"UPMC Presbyterian"`` -> ``"Upmc Presbyterian Shadyside"``);
    3. one entry is a clear best fuzzy match (``"higmark bcbs plan"``).

    When several entries sit inside the term, the longest one that *starts* it
    wins: the model copies the plan along with the payer ("Aetna of PA Medicare"
    holds both "Aetna" and "Aetna of PA"), and the payer comes first. On the
    2026-12-04 v4 run that pattern left 13 answer cases with an unmatched payer and
    no rows.

    Anything else ambiguous is left untouched: guessing between two payers is worse
    than leaving the model's value, which the caller can report. An empty
    vocabulary passes everything through, so a pipeline with no MRF behaves
    exactly as before.
    """
    values = [value for value in (values or []) if value]

    if not vocabulary:
        return list(values)

    by_key = {entry.casefold(): entry for entry in vocabulary}
    folded = [entry.casefold() for entry in vocabulary]
    generic = _shared_tokens(folded)

    resolved: List[str] = []

    for value in values:
        term = str(value).strip()
        key = term.casefold()

        if key in by_key:
            resolved.append(by_key[key])
            continue

        # by_key maps casefolded -> original spelling, so iterate its keys.
        contained = [
            entry_key
            for entry_key in by_key
            if key in entry_key or entry_key in key
        ]

        if len(contained) == 1:
            resolved.append(by_key[contained[0]])
            continue

        leading = [entry_key for entry_key in contained if _starts_with_name(key, entry_key)]

        if len(contained) > 1 and leading:
            resolved.append(by_key[max(leading, key=len)])
            continue

        if len(contained) > 1:
            # An abbreviation shared by several entries — "UPMC Presby" against
            # "...Presbyterian Shadyside" and "...Presbyterian South" — is
            # genuinely ambiguous, and the fuzzy pass below must not be allowed to
            # decide it: SequenceMatcher's ratio penalises length, so it prefers
            # the *shorter* candidate and returned "South" for a term that names
            # neither. That is an arbitrary pick, and a wrong facility filter
            # silently reports another hospital's prices as the user's.
            #
            # Leaving the term intact is the honest option: the substring filter
            # downstream then matches every candidate, which is a superset rather
            # than a wrong single choice.
            resolved.append(term)
            continue

        # Score on the distinctive words only. Every hospital starts "Upmc", so with
        # the prefix in place "upmc emergent" (a payer's plan) scored 0.77 against
        # "upmc somerset" and was snapped onto it.
        distinctive = _without(key, generic)

        if not distinctive:
            resolved.append(term)
            continue

        scored = sorted(
            (
                (difflib.SequenceMatcher(None, distinctive, _without(entry_key, generic)).ratio(),
                 entry_key)
                for entry_key in folded
            ),
            reverse=True,
        )
        best_score, best_key = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        # With the shared word gone, what is left can be one short word, and short
        # words share letters by chance ("emergent" vs "somerset" is 0.625); real
        # typos of short names score above 0.9 ("altona" vs "altoona").
        stripped = distinctive != key
        needed = max(cutoff, 0.75) if stripped and len(distinctive) < 12 else cutoff

        if best_score >= needed and (best_score - runner_up) >= margin:
            resolved.append(by_key[best_key])
        else:
            resolved.append(term)

    return list(dict.fromkeys(resolved))


def fill_hospitals_from_question(
    hospitals: Sequence[str],
    question: str,
    hospital_vocabulary: Sequence[str],
    payer_vocabulary: Sequence[str] = (),
    insurers: Optional[Iterable[str]] = None,
) -> List[str]:
    """Resolved hospitals, or the ones the question names when none resolved.

    Only a list with no real entry is replaced: what resolved is the model's
    reading and stays. When the text names no hospital either, the list is
    returned as it was.
    """
    keys = {entry.casefold() for entry in hospital_vocabulary}
    if any(value.casefold() in keys for value in hospitals):
        return list(hospitals)

    named = hospitals_named_in(question, hospital_vocabulary, payer_vocabulary, insurers)
    return named or list(hospitals)


def payers_named_in(question: str, payer_vocabulary: Sequence[str]) -> List[str]:
    """Payers the question names, read from its text: the longest names first.

    The fallback for a payer the model mangled. "Coventry/First Health Commercial"
    came back as "First Health Commercial", which neither contains nor sits inside
    "Coventry/First Health", so the payer filter matched nothing (the one A0 miss on
    the 2026-12-17 v4 run). A shorter name inside a longer one already taken
    ("Aetna" inside "Aetna of PA") does not count twice.
    """
    if not question or not payer_vocabulary:
        return []

    taken: List[tuple] = []
    found: List[tuple] = []
    for entry in sorted({entry for entry in payer_vocabulary if entry.strip()}, key=len, reverse=True):
        pattern = rf"(?<!\w){re.escape(entry.strip())}(?!\w)"
        for hit in re.finditer(pattern, question, flags=re.IGNORECASE):
            span = hit.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            taken.append(span)
            found.append((span[0], entry))
            break

    return [entry for _, entry in sorted(found)]


def fill_insurers_from_question(
    insurers: Sequence[str], question: str, payer_vocabulary: Sequence[str],
) -> List[str]:
    """Resolved payers, or the ones the question names when none resolved."""
    keys = {entry.casefold() for entry in payer_vocabulary}
    if any(value.casefold() in keys for value in insurers):
        return list(insurers)

    return payers_named_in(question, payer_vocabulary) or list(insurers)


def move_payers_out_of_hospitals(
    hospitals: Optional[Iterable[str]],
    insurers: Optional[Iterable[str]],
    hospital_vocabulary: Sequence[str],
    payer_vocabulary: Sequence[str],
) -> tuple:
    """Move a payer the model filed as a hospital back to the insurers.

    A plan named after the health system ("UPMC Health Plan CHIP", "UPMC Work
    Partners Workers Comp") reads like a facility, and when the question names the
    hospital by a bare short name ("Cole quoted me...") the model files the plan as
    the hospital instead. As a facility filter it matches nothing. A value moves only
    when it resolves to a payer and not to a hospital. Returns (hospitals, insurers).
    """
    hospitals = [value for value in (hospitals or []) if value]
    insurers = [value for value in (insurers or []) if value]

    if not hospital_vocabulary or not payer_vocabulary:
        return hospitals, insurers

    hospital_keys = {entry.casefold() for entry in hospital_vocabulary}
    payer_keys = {entry.casefold() for entry in payer_vocabulary}
    kept: List[str] = []

    for value in hospitals:
        as_hospital = resolve_to_vocabulary([value], hospital_vocabulary)[0]
        as_payer = resolve_to_vocabulary([value], payer_vocabulary)[0]

        if as_hospital.casefold() not in hospital_keys and as_payer.casefold() in payer_keys:
            if value.casefold() not in {insurer.casefold() for insurer in insurers}:
                insurers.append(value)
        else:
            kept.append(value)

    return kept, insurers


def hospitals_named_in(
    question: str,
    hospital_vocabulary: Sequence[str],
    payer_vocabulary: Sequence[str] = (),
    insurers: Optional[Iterable[str]] = None,
) -> List[str]:
    """Hospitals the question names, read straight from its text.

    The fallback for a hospital the model did not extract. A question that opens on
    the bare facility name ("Cole quoted me a price ... under Humana Commercial")
    leaves the hospital empty, or files a plan there; on the 2026-12-17 v4 run that
    was all 12 hospital misses. Every entry is matched on its distinctive part, the
    words most entries share ("Upmc") left optional, and a bare name must be
    capitalised so that "east" in a sentence is not Upmc East. Payer names and the
    extracted insurers are blanked first: "Horizon Health Plan" is not Upmc Horizon.
    """
    if not question or not hospital_vocabulary:
        return []

    text = question
    blanks = [*payer_vocabulary, *(insurers or [])]
    for name in sorted({name for name in blanks if name}, key=len, reverse=True):
        text = re.sub(re.escape(name), lambda hit: " " * len(hit.group()), text, flags=re.IGNORECASE)

    generic = _shared_tokens([entry.casefold() for entry in hospital_vocabulary])
    found: List[str] = []

    for entry in hospital_vocabulary:
        words = entry.split()
        prefix = [word for word in words if word.casefold() in generic]
        name = [word for word in words if word.casefold() not in generic]
        if not name:
            continue

        name_pattern = r"\W+".join(re.escape(word.rstrip(".")) for word in name)
        prefix_pattern = r"\W+".join(re.escape(word) for word in prefix)
        pattern = (rf"(?<!\w)(?P<prefix>{prefix_pattern}\W+)?(?P<name>{name_pattern})(?!\w)"
                   if prefix else rf"(?<!\w)(?P<name>{name_pattern})(?!\w)")

        for hit in re.finditer(pattern, text, flags=re.IGNORECASE):
            if hit.groupdict().get("prefix") or hit.group("name")[0].isupper():
                found.append(entry)
                break

    return found


def _starts_with_name(term: str, name: str) -> bool:
    """``name`` opens ``term`` and ends on a word boundary ("aetna of pa medicare")."""
    return term.startswith(name) and (len(term) == len(name) or not term[len(name)].isalnum())


def _shared_tokens(entries: Sequence[str]) -> set:
    """Words in more than half the entries ("upmc" in every hospital name)."""
    if len(entries) < 4:
        return set()

    counts: dict = {}
    for entry in entries:
        for token in set(entry.split()):
            counts[token] = counts.get(token, 0) + 1

    return {token for token, count in counts.items() if count > len(entries) / 2}


def _without(text: str, tokens: set) -> str:
    return " ".join(token for token in text.split() if token not in tokens)
