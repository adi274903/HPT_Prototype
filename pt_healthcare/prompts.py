"""Prompt builders.

The prompt text is preserved verbatim from the prototype notebook so the
models see exactly the same instructions. Each builder is a pure function of
its inputs (returns a string) which makes it trivially unit-testable.

Cells: 15 (categorizer), 17 (decision), 18 (answer).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import config
from .parsing import compact_candidates


def build_categorizer_prompt(user_query: str) -> str:
    """Entity-extraction prompt: query -> JSON with medical/hospital/insurer/medication.

    Kept deliberately short. An earlier version carried the whole hospital and payer
    vocabulary inline — about 280 tokens of names — so that extraction became
    slot-filling rather than open-ended. That list was both redundant and harmful:
    redundant because ``vocabulary.resolve_to_vocabulary()`` already snaps a near
    miss onto the real entry ("UPMC Presby" -> "Upmc Presbyterian Shadyside",
    "Higmark BCBS plan" -> "Highmark BCBS of PA"), and harmful because with two
    categories holding an enumerated list and two not, the model filled the listed
    ones and returned ``medical: []`` for a query that plainly named a procedure.
    """
    return f"""You are a healthcare-query entity extractor.

    Extract entities from the user's query into four categories:

    - medical: the procedure, test, condition, symptom, treatment or service named
      in the query. This is the one that matters — if the query names a service, it
      belongs here.
    - hospital: a named facility, clinic, health system or provider.
    - insurer: a named health plan, payer or insurance company.
    - medication: a specific drug named in the query.

    Return ONLY valid JSON. Do not explain. Do not add Markdown fences.

    Use exactly this schema:
    {{
      "medical": [],
      "hospital": [],
      "insurer": [],
      "medication" : [],
    }}

    Rules:
    - Copy the query's own wording for each entity.
    - For medical, copy the whole phrase, not just the service name: keep what is
      done (biopsy, remove a growth, stop bleeding), the body part, contrast, views,
      sides, how it is reached (through the nose), what is used (a graft) and any
      stated code.
    - Use an empty list when a category has nothing in it.
    - Never emit a bare category word: "hospital", "clinic", "doctor", "provider",
      "insurance" or "my plan" are not entities. A query asking which hospital to
      use names no facility.
    - A service named by a short or clipped phrase still counts. "Cost of
      colonoscopy at UPMC Presby?" names a colonoscopy; "How much would an X-ray
      cost?" names an X-ray.
    - A plan named after a health system ("Kaiser Permanente Gold") is an insurer;
      a facility named by its short name alone ("Oakland") is still a hospital.

    Examples:

    Query: Does Blue Cross cover CPT 93306 (a heart ultrasound with Doppler) at Houston Methodist?
    Output: {{"medical": ["CPT 93306", "heart ultrasound with Doppler"], "hospital": ["Houston Methodist"], "insurer": ["Blue Cross"], "medication": []}}

    Query: Cost of colonoscopy at UPMC Presby?
    Output: {{"medical": ["colonoscopy"], "hospital": ["UPMC Presby"], "insurer": [], "medication": []}}

    Query: How much would an X-ray cost?
    Output: {{"medical": ["X-ray"], "hospital": [], "insurer": [], "medication": []}}

    Query: Which hospital should I go to for a colonoscopy?
    Output: {{"medical": ["colonoscopy"], "hospital": [], "insurer": [], "medication": []}}

    Query: Oakland quoted me a price for a knee MRI under Kaiser Permanente Gold. Is that right?
    Output: {{"medical": ["knee MRI"], "hospital": ["Oakland"], "insurer": ["Kaiser Permanente Gold"], "medication": []}}

    Now classify this query:

    Query: {user_query}

    JSON:
    """


def build_intent_prompt(user_query: str) -> str:
    """Route a patient question to one of the tools.

    Only used when the lexical cues find nothing — this is the tie-breaker, not
    the router.
    """
    return f"""Route a patient's question to one of three capabilities.

    price   - what something will cost, what a bill means, what an amount covers,
              for a named hospital, plan or procedure. A question that names a
              billing code together with a hospital, a plan or a rate is price:
              "Does St. Luke's have a negotiated rate for CPT 93306?" is price.
    lookup  - only the meaning of a specific billing code (CPT or HCPCS) that the
              question itself names, with no hospital, plan, rate or cost, such as
              "what is 45378".
    explain - what a procedure, test or condition is, in general terms, when no
              code is named and no cost is asked about.

    Answer with exactly one word: price, lookup or explain. Do not explain your
    choice.

    Question: {user_query}

    Answer:"""
def build_proposal_prompt(medical: Any, user_query: str) -> str:
    """Ask the model for the code(s) it would bill, before it sees any candidates.

    The search misses the right code for about 4 in 10 questions that name no
    code; the model often knows it. Whatever it names is checked against the code
    index and the price file before it can be chosen.

    An empty answer is a signal too: when the model names no code here, a later
    pick that does not describe the procedure is dropped (code_support), so this
    step must say "none" for a procedure that does not exist, not the code of the
    real procedure it resembles.
    """
    return f"""Name the billing codes for this procedure.

Procedure: {json.dumps(medical if isinstance(medical, list) else [medical])}
Query: {user_query}

Return ONLY one JSON object. No explanation.

Rules:
- Give the CPT or HCPCS code(s) a hospital would bill for exactly this procedure,
  most likely first. At most 3 codes in total.
- If you are not sure of a code, leave it out. Empty lists are a valid answer.
- Everyday wording for a real procedure is normal; give that procedure's code.
- Everyday names: an "upper scope" or "upper endoscopy" is an
  esophagogastroduodenoscopy (EGD), not an esophagoscopy, unless only the
  esophagus is named; a "knee scope" is a knee arthroscopy.
- Read the Query too: the Procedure line is a summary and can leave out a detail
  (how the procedure is done, what is used, where) that changes the code.
- If the procedure as asked does not exist, return empty lists: for example a real
  procedure with a technique, device or variant word attached that no billing code
  describes. Do not give the code of the plain procedure it resembles.
- Stop immediately after the final }}.

Required JSON:
{{
  "cpt_list": [],
  "hcpcs_list": []
}}"""


def build_decision_prompt(categorization: Mapping[str, Any], user_query: str) -> str:
    """Ask MedGemma to choose a small set of CPT/HCPCS code candidates.

    ``categorization`` is expected to carry ``medical``, ``cpt_candidates`` and
    ``hcpcs_candidates`` (the latter two as records). With ``consensus`` set, the
    candidates are the merged search + model list and the model chooses by meaning.
    """
    if categorization.get("consensus"):
        return _build_consensus_prompt(categorization, user_query)

    cpt_candidates = compact_candidates(
        categorization.get("cpt_candidates", []),
        max_candidates=config.max_candidates_per_family(),
    )

    hcpcs_candidates = compact_candidates(
        categorization.get("hcpcs_candidates", []),
        max_candidates=config.max_candidates_per_family(),
    )

    return f"""Select billing-code candidates.

Procedure: {json.dumps(categorization.get("medical", []))}

CPT candidates:
{json.dumps(cpt_candidates, ensure_ascii=False)}

HCPCS candidates:
{json.dumps(hcpcs_candidates, ensure_ascii=False)}

Query: {user_query}

Return ONLY one complete JSON object. No thought, explanation, Markdown, or text outside JSON.

Rules:
- If a suitable code is among the supplied candidates, choose it from the candidates.
- Only if no suitable code is among the candidates, return the correct code yourself.
- If the procedure as asked does not exist (no billing code describes it), use
  "none" with empty lists. Do not choose the code of the procedure it resembles.
- A code the query states is the suitable code.
- Candidates may show "hospitals" (how many hospitals price the code) and "billed_as"
  (how the hospitals describe it). When two candidates describe the same service, pick
  the one whose "billed_as" matches the procedure and that more hospitals price.
- Select at most 5 unique CPT codes.
- Select at most 5 unique HCPCS codes.
- Do not repeat codes.
- "use_codes" must be exactly one of: "cpt", "hcpcs", "both", "none".
- If no selected CPT codes, use an empty CPT list.
- If no selected HCPCS codes, use an empty HCPCS list.
- Stop immediately after the final }}.

Required JSON:
{{
  "use_codes": "cpt",
  "cpt_list": [],
  "hcpcs_list": []
}}"""


def _build_consensus_prompt(categorization: Mapping[str, Any], user_query: str) -> str:
    """The decision over a merged, code-ordered list: chosen on descriptions.

    MedGemma 2 broke ties by list order ("Both are identical in description. I'll
    use 45369."), so the list carries no order and no search score, and each code
    shows the evidence that separates lookalikes: the index descriptor, how the
    hospitals bill it, how many hospitals do, and who found it.
    """
    candidates = [
        {**item, "text": str(item.get("text", ""))[: config.candidate_text_limit()]}
        for item in [*(categorization.get("cpt_candidates") or []),
                     *(categorization.get("hcpcs_candidates") or [])]
    ]
    for item in candidates:
        item.pop("score", None)
        item.pop("rank", None)
        item.pop("description", None)

    return f"""Choose the billing code(s) for this procedure.

Procedure: {json.dumps(categorization.get("medical", []))}
Query: {user_query}

Candidates, in code order (the order means nothing):
{json.dumps(candidates, ensure_ascii=False)}

Each candidate has:
- "text": the official code description.
- "billed_as": how the hospitals describe it in their price file.
- "hospitals": how many hospitals publish a price for it (0 = none).
- "source": "search" (found by the search), "model" (named from memory before
  seeing the list), "search+model" (both agree) or "family" (a neighbouring code
  of the same kind, added so the exact variant can be compared).

Return ONLY one complete JSON object. No thought, explanation, Markdown, or text outside JSON.

Rules:
- Choose by meaning. Match the procedure against "text" and "billed_as": the same
  body part, the same action (repair is not removal; diagnostic is not with
  biopsy), the same approach. Never choose a code because it is first.
- "search+model" is strong evidence, but only if the description also matches.
- Variants differ in the details: the number of views, with or without contrast
  (or without and then with), one side or both, screening or diagnostic. Choose
  the candidate whose "text" states the same details as the query.
- If two codes describe the same service, choose the one whose "billed_as"
  matches the procedure and that more hospitals price.
- A code with "hospitals": 0 has no published price. Choose it only if it is
  clearly the right code; the answer will then say no price is published.
- A code the query states is the right code.
- Everyday names: an "upper scope" or "upper endoscopy" is an
  esophagogastroduodenoscopy (EGD), not an esophagoscopy, unless only the
  esophagus is named; a "knee scope" is a knee arthroscopy.
- Read the Query too: the Procedure line is a summary and can leave out a detail
  (how the procedure is done, what is used, where) that changes the code.
- Every word that says which kind of procedure was asked (technique, device,
  variant, approach, graft or implant type, body part, side) must be matched by
  the code's "text" or "billed_as", in plain or technical words. A code for the
  plain procedure does not match a variant of it that no candidate describes.
- Never substitute a related code: a code for a different approach, a different
  graft or implant, or a different action is not this procedure, even if more
  hospitals price it. Never add a second code to cover a part the first code
  lacks. Choose several codes only when the question asks about several
  procedures, or when each code by itself describes the whole procedure.
- If no candidate matches what was asked, or the procedure as asked does not
  exist, set "use_codes" to "none" and return empty lists. Do not choose the
  nearest code: empty lists are the correct answer then, and the reply will say
  no price was found.
- Select at most 3 codes in total. Do not repeat codes.
- "use_codes" must be exactly one of: "cpt", "hcpcs", "both", "none".
- Stop immediately after the final }}.

Required JSON:
{{
  "use_codes": "cpt",
  "cpt_list": [],
  "hcpcs_list": []
}}"""


_ANSWER_ROW_FIELDS = (
    ("row_id", "row"),
    ("CPT", "CPT"),
    ("HCPCS", "HCPCS"),
    ("hospital_name", "hospital"),
    ("payer_name", "payer"),
    ("plan_name", "plan"),
    ("standard_charge|negotiated_dollar", "negotiated"),
    ("standard_charge|discounted_cash", "cash"),
    ("standard_charge|gross", "gross"),
)


def _records(value: Any) -> List[Dict[str, Any]]:
    """Rows from a DataFrame or a list of dicts, without importing pandas here."""
    if value is None:
        return []
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if hasattr(value, "to_dict"):
        try:
            return list(value.to_dict(orient="records"))
        except TypeError:
            return []
    return []


def _money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"${number:,.2f}"


def build_answer_context(
    output: Any,
    code_plausible: Any,
    *,
    max_rows: int = 12,
    max_candidates: int = 8,
) -> str:
    """A compact, grounded context for the answer step.

    The step used to receive the entire pipeline dump — every candidate and every
    matched MRF row with all nineteen columns — which cost about 8,000 prompt tokens
    before the model generated anything. The answer only needs a handful of rows and
    the codes that were chosen, one line each.
    """
    lines: List[str] = []

    chosen: List[str] = []
    plausible = code_plausible if isinstance(code_plausible, Mapping) else {}
    for family in ("cpt_list", "hcpcs_list", "codes"):
        for code in plausible.get(family) or []:
            text = str(code).strip()
            if text and text not in chosen:
                chosen.append(text)
    if not chosen and isinstance(output, Mapping):
        for family in ("cpt_list", "hcpcs_list"):
            for code in output.get(family) or []:
                text = str(code).strip()
                if text and text not in chosen:
                    chosen.append(text)

    stated = isinstance(output, Mapping) and output.get("source") == "question"
    if chosen:
        # A bill can list more codes than the candidate cap; the user's own are all kept.
        shown = chosen if stated else chosen[:max_candidates]
        label = "Codes the user gave, found in the code index: " if stated \
            else "Codes under consideration: "
        lines.append(label + ", ".join(shown))

    if plausible and plausible.get("match_count") is not None:
        lines.append(f"Rows matched before the display cap: {plausible['match_count']}")

    rows = _records(plausible.get("price_summary") if plausible else None)
    if not rows:
        rows = _records(output.get("matches") if isinstance(output, Mapping) else None)

    def priced_first(group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return ([row for row in group if row.get("standard_charge|negotiated_dollar")]
                + [row for row in group if not row.get("standard_charge|negotiated_dollar")])

    not_in_index = []
    if isinstance(output, Mapping):
        not_in_index = [str(code) for code in output.get("not_in_index") or []]

    if len(chosen) >= 2:
        # Several codes, e.g. copied off a bill. The first code's rows would fill
        # every slot, so the others would never reach the answer: say how many
        # rows each code matched (none is an answer too), then share the slots.
        counts = plausible.get("code_counts") if plausible else None
        groups: Dict[str, List[Dict[str, Any]]] = {code: [] for code in chosen}
        for row in rows:
            for code in chosen:
                if code.upper() in {str(row.get("CPT") or "").strip().upper(),
                                    str(row.get("HCPCS") or "").strip().upper()}:
                    groups[code].append(row)
                    break

        lines.append("Rows per code:")
        for code in chosen:
            count = counts.get(code, len(groups[code])) if isinstance(counts, Mapping) \
                else len(groups[code])
            lines.append(f"- {code}: {count} rows" if count else
                         f"- {code}: no published price rows for the hospital and plan asked about")

        queues = [priced_first(groups[code]) for code in chosen]
        selected = []
        while len(selected) < max_rows and any(queues):
            for queue in queues:
                if queue and len(selected) < max_rows:
                    selected.append(queue.pop(0))
    else:
        selected = priced_first(rows)[:max_rows]

    if not_in_index:
        lines.append("Codes from the question that are not in the code index (no price was "
                     "looked up): " + ", ".join(not_in_index))

    if not selected:
        lines.append("No priced rows matched for this query.")
    else:
        lines.append(f"Published price rows ({len(selected)} of {len(rows)}):")
        for row in selected:
            parts = []
            for key, label in _ANSWER_ROW_FIELDS:
                value = row.get(key)
                if value is None or (isinstance(value, float) and value != value):
                    continue
                text = _money(value) if "|" in key or key == "median_amount" else str(value).strip()
                if text:
                    parts.append(f"{label} {text}")
            if parts:
                lines.append(" | ".join(parts))

    return "\n".join(lines)


def build_answer_prompt(user_query: str, output: Any, code_plausible: Any) -> str:
    """Patient-facing answer prompt grounded in the matched MRF rows.

    The context is compacted here rather than in the caller so every path — UI,
    CLI, eval — pays the same small prompt.
    """
    context = build_answer_context(output, code_plausible)

    if isinstance(output, Mapping) and output.get("source") == "question":
        # The user gave the codes (often copied off a bill): they are not ours to
        # doubt, and every one of them needs an answer. The hospital, payer and plan
        # in the question still pick the row: without that line, the 2026-12-04 A0
        # run quoted the first (cheapest) row in 12 cases the old prompt got right.
        framing = """Answer the user's question using the original question, the billing codes
    the user gave, and the published price rows below.

    The codes come from the user, not from a search. The prices are published
    standard charges, not coverage guarantees, price quotes, or medical advice.

    Rules:
    - Match each row to the question: use the row whose hospital, payer and plan are
      the ones the question names. Do not quote the first row just because it is
      first. If the question names no plan, give the range across the plans listed.
    - Answer for every code the user gave, one by one: its published price, or that
      no published price was found for it, or that it is not in the code index.
    - Only add codes together if every code has a price for the same hospital and
      plan; show which prices you added."""
    else:
        framing = """Answer the user's question using the original question, extracted entities, and
    entity-linked plausible code candidates below.

    The codes are candidates only. They are not confirmed billing codes, coverage
    guarantees, price quotes, or medical advice.

    Rules:
    - Mention each code only with its linked medical entity.
    - Never imply an unconfirmed code is final."""

    return f"""You are a helpful healthcare navigation assistant.

    {framing}
    - Do not estimate a specific cost unless one is explicitly provided.
    - Explain that final billing depends on documentation and services actually performed.
    - For price or coverage questions, recommend confirming with the provider's billing
      office and the user's insurer.
    - Try to use all costs mentioned i nthe data, negotiated dollar, cash discount,etc. Mostly a patient would like to know out of pocket charge, if asked.
    - Explain to the patient also what each costm ight mean, if asked.
    - Keep the answer clear and patient-friendly.

    User query:
    {user_query}

    {context}

    Answer:
    """
