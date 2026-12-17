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
