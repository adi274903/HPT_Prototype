"""The no-code guard: drop a pick when the model said no code exists and the pick
does not describe the procedure (pt_healthcare.code_support)."""

from pt_healthcare.code_support import (
    content_words,
    no_matching_code,
    proposed_no_code,
    unsupported_words,
)


def test_content_words_drop_framing_and_map_number_words():
    assert content_words(["chest x-ray with four or more views"]) == ["chest", "ray", "4", "more", "views"]
    assert content_words("the procedure") == []


def test_a_stem_match_supports_everyday_and_technical_forms():
    texts = ["Arthroscopy, knee, surgical; meniscus repair, medial OR lateral"]
    assert unsupported_words("knee repairing one meniscus", texts) == []
    assert unsupported_words("holographic knee meniscus repair", texts) == ["holographic"]


def test_only_a_parsed_empty_proposal_counts_as_no_code():
    assert proposed_no_code({"cpt_list": [], "hcpcs_list": []})
    assert not proposed_no_code({"cpt_list": ["77065"], "hcpcs_list": []})
    assert not proposed_no_code({}), "a reply that never parsed is not a 'no'"
    assert not proposed_no_code({"use_codes": "none"}), "not a proposal at all"


def test_the_guard_needs_both_the_models_no_and_an_unexplained_word():
    empty = {"cpt_list": [], "hcpcs_list": []}
    mammo = ["Diagnostic mammography, unilateral, including CAD"]

    assert no_matching_code(empty, ["holographic mammogram"], mammo) == ["holographic"]
    assert no_matching_code(empty, ["diagnostic mammogram of one breast"], mammo) == ["breast"]
    assert no_matching_code(empty, ["diagnostic mammogram, unilateral"], mammo) == [], \
        "the pick describes every word: an obscure but real procedure keeps its code"
    assert no_matching_code({"cpt_list": ["77065"]}, ["holographic mammogram"], mammo) == [], \
        "the model named a code: the guard stays out of it"
    assert no_matching_code(empty, ["procedure"], mammo) == ["<none>"], \
        "nothing was named, so nothing can support the pick"


def test_a_word_no_billing_description_uses_marks_an_invented_procedure():
    """27 of the 60 invented procedures on 2026-12-17; none of the answerable ones."""
    from pt_healthcare.code_support import unknown_words, vocabulary

    known = vocabulary(["Colonoscopy, flexible; diagnostic",
                        "Therapeutic procedure, 1 or more areas, each 15 minutes",
                        "Arthroscopy, knee, surgical; meniscectomy"])

    assert unknown_words(["left-handed colonoscopy"], known) == ["left", "handed"]
    assert unknown_words(["therapeutic exercise, fifteen minutes"], known) == ["exercise"]
    assert unknown_words(["knee scope"], known) == ["scope"]
    assert unknown_words(["colonoscopy"], known) == []
    assert unknown_words(["15 minutes of therapy"], known) == []


def test_invented_compounds():
    from pt_healthcare.code_support import invented_compounds

    documents = [{"shock", "wave", "lithotripsy"}, {"standing", "radiologic", "examination"},
                 {"radiologic", "x", "ray"}, {"thermal", "heat", "treatment"}]
    assert invented_compounds(["standing-wave colonoscopy"], documents) == ["standing-wave"]
    assert invented_compounds("an upper scope where they heat-treat my reflux", documents) == []
    assert invented_compounds("chest x-ray", documents) == []
    assert invented_compounds("a hip revision of the thigh-side part", documents) == []
