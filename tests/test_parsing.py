import pytest

from pt_healthcare.parsing import compact_candidates, parse_json_output, split_reasoning


def test_parse_plain_json():
    assert parse_json_output('{"medical": ["MRI"]}') == {"medical": ["MRI"]}


def test_parse_dict_passthrough():
    payload = {"medical": ["MRI"]}
    assert parse_json_output(payload) is payload


def test_parse_fenced_json():
    raw = '```json\n{"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}\n```'
    assert parse_json_output(raw)["cpt_list"] == ["77065"]


def test_parse_medgemma_thought_wrapper():
    raw = (
        "<unused94>thought\nThe procedure is a diagnostic mammogram.<unused95>"
        '```json\n{"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}\n```'
    )
    assert parse_json_output(raw)["use_codes"] == "cpt"


def test_parse_reasoning_then_bare_json():
    raw = 'Reasoning first...\n{"medical": ["colonoscopy"]}\ntrailing noise'
    assert parse_json_output(raw) == {"medical": ["colonoscopy"]}


def test_parse_rejects_none_empty_and_non_string():
    with pytest.raises(ValueError):
        parse_json_output(None)

    with pytest.raises(ValueError):
        parse_json_output("   ")

    with pytest.raises(TypeError):
        parse_json_output(123)


def test_parse_rejects_json_list():
    with pytest.raises(ValueError):
        parse_json_output("[1, 2, 3]")


def test_parse_raises_when_no_json_present():
    with pytest.raises(ValueError):
        parse_json_output("there is no json here")


def test_compact_candidates_dedupes_limits_and_truncates():
    candidates = [
        {"code": "77065", "text": "x" * 500, "score": 0.860501},
        {"code": "77065", "text": "duplicate", "score": 0.5},
        {"code": " 77066 ", "text": "diag bilateral", "score": 0.848398},
        {"code": "", "text": "no code", "score": 0.1},
    ]

    compact = compact_candidates(candidates, max_candidates=8, text_limit=10)

    assert [item["code"] for item in compact] == ["77065", "77066"]
    assert len(compact[0]["text"]) == 10
    assert compact[0]["score"] == 0.8605


def test_compact_candidates_respects_max():
    candidates = [{"code": str(i), "text": "t", "score": i} for i in range(20)]

    assert len(compact_candidates(candidates, max_candidates=3)) == 3


def test_compact_candidates_handles_none():
    assert compact_candidates(None) == []


# ── split_reasoning: the scratchpad must never reach the patient ────────────

def test_split_reasoning_takes_the_thought_out_of_the_answer():
    raw = (
        "<unused94>thought\n"
        "Identify the core request: a price for a colonoscopy.\n"
        "CPT candidates are 45378, 45380, 45385.\n"
        "<unused95>\n"
        "A colonoscopy at UPMC Altoona is $1,250 under Cigna Commercial."
    )

    reasoning, answer = split_reasoning(raw)

    assert reasoning.startswith("Identify the core request")
    assert "45378" in reasoning
    assert "<unused" not in reasoning and "<unused" not in answer
    assert answer == "A colonoscopy at UPMC Altoona is $1,250 under Cigna Commercial."


def test_split_reasoning_without_a_closer_produces_no_answer():
    reasoning, answer = split_reasoning("<unused94>thought\nStill weighing candidates 45378")

    assert "Still weighing candidates" in reasoning
    assert answer == ""


def test_split_reasoning_leaves_a_clean_answer_alone():
    reasoning, answer = split_reasoning("  A knee x-ray is $180 at UPMC Horizon.  ")

    assert reasoning == ""
    assert answer == "A knee x-ray is $180 at UPMC Horizon."


def test_split_reasoning_handles_a_bare_closer():
    reasoning, answer = split_reasoning("weighing options<unused95>The rate is $942.")

    assert reasoning == "weighing options"
    assert answer == "The rate is $942."


def test_split_reasoning_survives_missing_or_odd_input():
    assert split_reasoning(None) == ("", "")
    assert split_reasoning("") == ("", "")


def test_strip_thought_is_the_answer_half_of_split_reasoning():
    from pt_healthcare.parsing import split_reasoning, strip_thought

    raw = "<unused94>thought: weigh it up<unused95>It depends on your plan."
    assert strip_thought(raw) == "It depends on your plan."
    assert strip_thought(raw) == split_reasoning(raw)[1]


def test_parse_takes_the_last_fenced_block():
    """MedGemma copies the empty schema into its reasoning, then answers; the answer
    is the last block (A0 run: 29881 was lost to the echoed template)."""
    raw = ('<unused94>thought The required JSON format is:\n```json\n{"cpt_list": []}\n```\n'
           'CPT 29881 fits.<unused95>```json\n{"cpt_list": ["29881"]}\n```')
    assert parse_json_output(raw) == {"cpt_list": ["29881"]}


def test_gemma4_thought_channel_is_split_like_medgemma():
    """MedGemma 2 / Gemma 4 wrap thinking in <|channel>thought ... <channel|>."""
    from pt_healthcare.parsing import parse_json_output, split_reasoning, strip_thought

    raw = "<|channel>thought\nlooking at rows<channel|>The negotiated rate is $282.00."
    assert split_reasoning(raw) == ("looking at rows", "The negotiated rate is $282.00.")
    assert strip_thought(raw) == "The negotiated rate is $282.00."
    assert parse_json_output(
        '<|channel>thought\n{"cpt_list": []}<channel|>```json\n{"cpt_list": ["45378"]}\n```'
    ) == {"cpt_list": ["45378"]}


def test_plain_text_thinking_takes_the_last_json_object():
    """MedGemma 2 at decide: bare "thought" text with drafts, then the answer twice."""
    from pt_healthcare.parsing import parse_json_output

    raw = (
        'thought\nCandidates: {27403, 27347}. Schema is {"use_codes": "...", "cpt_list": []}.\n'
        'Final JSON structure:\n{\n  "use_codes": "cpt",\n  "cpt_list": ["27347"],\n'
        '  "hcpcs_list": []\n}{\n  "use_codes": "cpt",\n  "cpt_list": [\n    "27347"\n  ],\n'
        '  "hcpcs_list": []\n}'
    )

    assert parse_json_output(raw)["cpt_list"] == ["27347"]
