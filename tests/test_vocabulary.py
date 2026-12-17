"""Tests for the closed vocabulary injected into the categorizer prompt."""

import pandas as pd

from pt_healthcare.vocabulary import (
    column_vocabulary,
    drop_placeholders,
    fill_hospitals_from_question,
    fill_insurers_from_question,
    hospitals_named_in,
    payers_named_in,
    move_payers_out_of_hospitals,
    resolve_to_vocabulary,
)

PAYERS = ["Aetna", "Highmark BCBS of PA", "Multiplan", "UPMC Health Plan"]


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hospital_name": [
                "Upmc Altoona",
                "upmc altoona",       # same hospital, different casing
                "Upmc Bedford",
                None,
                "",
                "nan",
            ],
            "payer_name": [
                "UPMC Health Plan",
                "Highmark BCBS of PA",
                None,
                None,
                None,
                None,
            ],
        }
    )


def test_column_vocabulary_dedupes_case_insensitively_and_sorts():
    assert column_vocabulary(make_frame(), "hospital_name") == [
        "Upmc Altoona",
        "Upmc Bedford",
    ]


def test_column_vocabulary_keeps_the_first_spelling_seen():
    frame = pd.DataFrame({"hospital_name": ["UPMC ALTOONA", "Upmc Altoona"]})

    assert column_vocabulary(frame, "hospital_name") == ["UPMC ALTOONA"]


def test_column_vocabulary_handles_a_missing_column_or_frame():
    assert column_vocabulary(make_frame(), "nope") == []
    assert column_vocabulary(None, "hospital_name") == []


def test_column_vocabulary_respects_the_limit():
    frame = pd.DataFrame({"hospital_name": [f"Hospital {i}" for i in range(10)]})

    assert len(column_vocabulary(frame, "hospital_name", limit=3)) == 3


def test_drop_placeholders_removes_bare_category_words():
    assert drop_placeholders(["hospital", "UPMC Presbyterian"], "hospital") == [
        "UPMC Presbyterian"
    ]
    assert drop_placeholders(["my insurance", "Aetna"], "insurer") == ["Aetna"]


def test_drop_placeholders_is_case_and_space_insensitive():
    assert drop_placeholders(["  HOSPITAL  "], "hospital") == []


def test_drop_placeholders_keeps_real_names_and_real_programs():
    assert drop_placeholders(["UPMC Presbyterian"], "hospital") == ["UPMC Presbyterian"]
    # Medicare is a payer that genuinely appears in an MRF, not a category word.
    assert drop_placeholders(["medicare"], "insurer") == ["medicare"]


def test_drop_placeholders_ignores_unknown_kinds():
    assert drop_placeholders(["hospital"], "medication") == ["hospital"]


def test_resolve_exact_match_adopts_the_file_spelling():
    assert resolve_to_vocabulary(["UPMC HEALTH PLAN"], PAYERS) == ["UPMC Health Plan"]


def test_resolve_snaps_a_partial_name_onto_the_full_entry():
    assert resolve_to_vocabulary(["Highmark"], PAYERS) == ["Highmark BCBS of PA"]
    assert resolve_to_vocabulary(
        ["UPMC Presbyterian"], ["Upmc Presbyterian Shadyside"]
    ) == ["Upmc Presbyterian Shadyside"]


def test_resolve_snaps_a_near_miss_onto_the_real_entry():
    """The reported failure: a near miss never substring-matches the real value."""
    assert resolve_to_vocabulary(["Highmark Plan"], PAYERS) == ["Highmark BCBS of PA"]


def test_resolve_leaves_a_term_shared_by_several_entries_alone():
    """An abbreviation matching two facilities is not the fuzzy pass's to decide.

    Regression, found by probing rather than by a test: "UPMC Presby" against
    "Upmc Presbyterian Shadyside" and "Upmc Presbyterian South" substring-matched
    both, fell through to the fuzzy pass, and that returned *South* — the shorter
    string, because SequenceMatcher's ratio penalises length. A wrong facility
    filter reports another hospital's prices as the user's.
    """
    two = ["Upmc Presbyterian Shadyside", "Upmc Presbyterian South"]

    assert resolve_to_vocabulary(["UPMC Presby"], two) == ["UPMC Presby"]


def test_resolve_leaves_genuinely_ambiguous_terms_alone():
    """Guessing between two UPMC payers is worse than reporting what we got.

    Note this used to pass by luck: "upmc" substring-matches both entries, the
    fuzzy pass scored 0.42 against the cutoff of 0.6, and the term survived for the
    wrong reason. It now survives because the ambiguity rule catches it first.
    """
    payers = ["UPMC Health Plan", "UPMC Work Partners"]

    assert resolve_to_vocabulary(["UPMC"], payers) == ["UPMC"]


def test_resolve_takes_the_payer_that_opens_a_name_with_the_plan_attached():
    """The model copies the plan with the payer; the payer comes first.

    "Aetna of PA Medicare" holds both "Aetna" and "Aetna of PA", which used to count
    as ambiguous and leave the string as it was: a payer filter that matched nothing.
    """
    payers = ["Aetna", "Aetna of PA", "United Healthcare",
              "United Healthcare Community Plan for Families", "Health Coalition Partners",
              "InterGroup"]

    assert resolve_to_vocabulary(["Aetna of PA Medicare"], payers) == ["Aetna of PA"]
    assert resolve_to_vocabulary(
        ["United Healthcare Community Plan for Families Unison Kids"], payers
    ) == ["United Healthcare Community Plan for Families"]
    assert resolve_to_vocabulary(
        ["Health Coalition Partners Intergroup"], payers
    ) == ["Health Coalition Partners"]


def test_resolve_ignores_the_prefix_every_hospital_shares_when_fuzzy_matching():
    """Every hospital starts "Upmc": with it in place, a payer's plan "UPMC Emergent"
    scored 0.77 against "Upmc Somerset" and was snapped onto it."""
    hospitals = ["Upmc Altoona", "Upmc Magee", "Upmc Mercy", "Upmc Somerset",
                 "Upmc St Margaret"]

    assert resolve_to_vocabulary(["UPMC Emergent"], hospitals) == ["UPMC Emergent"]
    assert resolve_to_vocabulary(["upmc altona"], hospitals) == ["Upmc Altoona"]
    assert resolve_to_vocabulary(["St Margret"], hospitals) == ["Upmc St Margaret"]


def test_a_payer_filed_as_the_hospital_moves_back_to_the_insurers():
    hospitals = ["Upmc Cole", "Upmc Lititz"]
    payers = ["Humana", "UPMC Health Plan", "UPMC Work Partners"]

    assert move_payers_out_of_hospitals(
        ["UPMC Health Plan CHIP"], ["UPMC Health Plan CHIP"], hospitals, payers
    ) == ([], ["UPMC Health Plan CHIP"])
    assert move_payers_out_of_hospitals(
        ["UPMC Work Partners Workers Comp"], [], hospitals, payers
    ) == ([], ["UPMC Work Partners Workers Comp"])
    # a real hospital stays, even a bare short name
    assert move_payers_out_of_hospitals(["Cole"], ["Humana"], hospitals, payers) == (
        ["Cole"], ["Humana"])


HOSPITALS = ["Upmc Cole", "Upmc East", "Upmc Horizon", "Upmc Magee", "Upmc Mckeesport",
             "Upmc St Margaret", "Upmc Washington"]


def test_a_hospital_named_only_by_its_short_name_is_read_from_the_question():
    """The 12 hospital misses on the 2026-12-17 v4 run: "Cole quoted me a price..."."""
    payers = ["Humana", "UPMC Health Plan"]

    assert hospitals_named_in(
        "Cole quoted me a price for a hip revision under Humana Commercial — is that the negotiated rate?",
        HOSPITALS, payers) == ["Upmc Cole"]
    assert hospitals_named_in("McKeesport quoted me a price", HOSPITALS) == ["Upmc Mckeesport"]
    assert hospitals_named_in("What does UPMC St. Margaret charge?", HOSPITALS) == ["Upmc St Margaret"]
    assert hospitals_named_in("Magee's price for an MRI", HOSPITALS) == ["Upmc Magee"]


def test_the_question_scan_skips_payer_names_and_lowercase_words():
    payers = ["Horizon Health Plan", "City of Washington"]

    assert hospitals_named_in("Is a knee MRI covered by Horizon Health Plan?", HOSPITALS, payers) == []
    assert hospitals_named_in("I work for the City of Washington", HOSPITALS, payers) == []
    assert hospitals_named_in("I live on the east side", HOSPITALS) == []
    assert hospitals_named_in("What does a knee MRI cost?", HOSPITALS) == []


def test_fill_keeps_a_resolved_hospital_and_replaces_an_unresolved_one():
    question = "Magee quoted me a price under Highmark BCBS of PA UPMC Emergent"

    assert fill_hospitals_from_question(["Upmc Cole"], question, HOSPITALS) == ["Upmc Cole"]
    assert fill_hospitals_from_question(["UPMC Emergent"], question, HOSPITALS) == ["Upmc Magee"]
    assert fill_hospitals_from_question([], question, HOSPITALS) == ["Upmc Magee"]
    assert fill_hospitals_from_question([], "What does an MRI cost?", HOSPITALS) == []


def test_a_mangled_payer_is_read_from_the_question():
    """The one A0 miss on 2026-12-17: "Coventry/First Health Commercial" came back as
    "First Health Commercial", which matched no payer."""
    payers = ["Aetna", "Aetna of PA", "Coventry/First Health", "First Health"]
    question = "CPT 70553 at Upmc St Margaret, Coventry/First Health Commercial: what price?"

    assert payers_named_in(question, payers) == ["Coventry/First Health"]
    assert fill_insurers_from_question(["First Health Commercial"], question, payers) == [
        "Coventry/First Health"]
    # a resolved payer stays; the longer name wins over one inside it
    assert fill_insurers_from_question(["Aetna"], "under Aetna of PA", payers) == ["Aetna"]
    assert payers_named_in("under Aetna of PA Medicare", payers) == ["Aetna of PA"]
    assert fill_insurers_from_question([], "What does an MRI cost?", payers) == []


def test_resolve_without_a_vocabulary_passes_values_through():
    assert resolve_to_vocabulary(["Highmark Plan"], []) == ["Highmark Plan"]


def test_resolve_dedupes_after_snapping():
    assert resolve_to_vocabulary(["Highmark", "Highmark BCBS of PA"], PAYERS) == [
        "Highmark BCBS of PA"
    ]


def test_vocabulary_block_is_gone():
    """The prompt no longer carries the hospital and payer list.

    Keeping it out is the point: it was ~280 tokens, the deterministic resolver
    already maps near misses onto real entries, and the two-listed/two-unlisted
    split is what made the model return an empty medical category.
    """
    from pt_healthcare import vocabulary

    assert not hasattr(vocabulary, "vocabulary_block")
    assert hasattr(vocabulary, "resolve_to_vocabulary")


def test_family_siblings_add_the_neighbouring_variants_of_a_code():
    """71048 (4+ views) stood in for 71045 (single view), and 71045 never reached
    the decision: all 13 code misses on 2026-12-17 were a missing variant."""
    from pt_healthcare import mrf_codes

    index = {"71045": "Radiologic examination, chest; single view",
             "71046": "Radiologic examination, chest; 2 views",
             "71048": "Radiologic examination, chest; 4 or more views",
             "71050": "Radiologic examination, chest, unrelated stem? no",
             "71250": "Computed tomography, thorax; without contrast material",
             "71060": "Bronchography, bilateral"}
    priced = {code: {"n_hospitals": 3} for code in ("71045", "71046", "71048", "71060", "71250")}
    describe = lambda codes: {code: index.get(code, "") for code in codes}

    siblings = mrf_codes.family_siblings(["71048"], describe, priced)
    assert set(siblings) == {"71045", "71046"}          # same stem, priced
    assert mrf_codes.family_siblings(["J1100"], describe, priced) == {}   # HCPCS: no numbering families

    merged = mrf_codes.merge_candidates(
        [{"code": "71048", "text": index["71048"]}], [], priced, {}, siblings)
    assert [(c["code"], c["source"]) for c in merged] == [
        ("71045", "family"), ("71046", "family"), ("71048", "search")]


def test_a_without_then_with_contrast_pair_becomes_the_combined_study():
    """70551 + 70552 for "without and then with contrast": 3 of the 13 code misses."""
    from pt_healthcare import mrf_codes

    index = {"70551": "Magnetic resonance imaging, brain, including brainstem; without contrast material(s)",
             "70552": "Magnetic resonance imaging, brain, including brainstem; with contrast material(s)",
             "70553": "Magnetic resonance imaging, brain, including brainstem; without contrast "
                      "material(s), followed by contrast material(s) and further sequences",
             "70540": "Magnetic resonance imaging, orbit, face, and/or neck; without contrast material(s)"}
    priced = {code: {"n_hospitals": 5} for code in index}
    describe = lambda codes: {code: index.get(code, "") for code in codes}
    both = "an MRI of my brain without contrast and then with contrast"

    assert mrf_codes.combined_contrast_codes(["70551", "70552"], both, describe, priced) == ["70553"]
    # one phase asked, or the combined code already chosen: unchanged
    assert mrf_codes.combined_contrast_codes(["70552"], "an MRI of my brain with contrast",
                                             describe, priced) == ["70552"]
    assert mrf_codes.combined_contrast_codes(["70553"], both, describe, priced) == ["70553"]
    # no priced combined study: unchanged
    assert mrf_codes.combined_contrast_codes(
        ["70551"], both, describe, {"70551": {"n_hospitals": 1}}) == ["70551"]
