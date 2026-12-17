"""Tests for the prompt builders (pure functions)."""

from pt_healthcare.prompts import (
    build_answer_prompt,
    build_categorizer_prompt,
    build_decision_prompt,
)


def test_categorizer_prompt_embeds_query_and_schema():
    prompt = build_categorizer_prompt("What might a diagnostic mammogram cost?")

    assert "What might a diagnostic mammogram cost?" in prompt
    assert '"medical": []' in prompt
    assert '"hospital": []' in prompt
    assert '"insurer": []' in prompt
    assert '"medication" : []' in prompt
    assert "Return ONLY valid JSON" in prompt


def test_categorizer_prompt_no_longer_asks_for_generic_references():
    """It used to say: include generic references such as "my hospital"."""
    prompt = build_categorizer_prompt("q")

    assert "Include generic references" not in prompt
    assert "Never emit a bare category word" in prompt


def test_categorizer_prompt_shows_a_query_that_names_no_facility():
    """The failing case, taught as an example: hospital stays empty."""
    prompt = build_categorizer_prompt("q")

    assert "Which hospital should I go to for a colonoscopy?" in prompt
    assert "A query asking which hospital to" in prompt
    # The old example taught that "Houston Hospital" is a hospital entity.
    assert "Houston Hospital" not in prompt


def test_categorizer_prompt_stays_small():
    """A budget, so the size cannot creep back.

    The prompt carried the whole hospital and payer vocabulary inline — roughly 280
    tokens of names — and with two categories holding a list and two not, the model
    filled the listed ones and returned an empty medical category. The names are no
    longer needed there at all: ``resolve_to_vocabulary()`` maps a near miss onto
    the real entry ("UPMC Presby" -> "Upmc Presbyterian Shadyside").
    """
    prompt = build_categorizer_prompt("Cost of colonoscopy at UPMC Presby?")

    # 2600, not 2200: the fifth example (a short hospital name beside a plan named
    # after a health system) costs ~360 characters. The vocabulary this budget keeps
    # out was ~280 tokens, over 1000 characters.
    assert len(prompt) < 2600, f"categorizer prompt is {len(prompt)} chars"
    # Five worked examples plus the query under test.
    assert prompt.count("Query: ") == 6
    assert prompt.count("\n") < 60


def test_every_model_call_sets_an_explicit_token_budget():
    """The categorizer must not inherit the pipe's 256-token default.

    MedGemma spends that on its <unused94>thought block before reaching the JSON,
    so a verbose query gets truncated into a response with no JSON at all.
    """
    import inspect

    from pt_healthcare import config
    from pt_healthcare.llm import MedGemmaEngine

    source = inspect.getsource(MedGemmaEngine)

    for step in ("categorize", "decide", "answer"):
        assert f'max_new_tokens=config.max_new_tokens("{step}", prompt)' in source, (
            f"{step} must size its budget from its own prompt"
        )


def test_the_budget_scales_with_the_prompt_and_stays_capped():
    """Fixed budgets are the wrong shape for a thinking model.

    The <unused94>thought block restates the input — the decision step walks the
    candidate list one code at a time — so a longer prompt needs a longer budget.
    512 cut "colonoscopy" mid-candidate and 1536 cut it again with more
    candidates; neither could survive an arbitrarily long candidate list.
    """
    from pt_healthcare import config

    short = config.max_new_tokens("decide", "colonoscopy")
    long_prompt = config.max_new_tokens("decide", "colonoscopy " * 500)
    assert short < long_prompt, "budget must grow with the prompt"

    # Capped: no prompt can ask for more than the ceiling.
    assert long_prompt == config.max_new_tokens_cap()
    assert long_prompt <= config.max_new_tokens_cap() <= 4096

    # Floors: an empty prompt still gets room for a thought block plus the JSON.
    assert 256 < config.max_new_tokens("categorize") <= 1024
    assert 1024 <= config.max_new_tokens("decide") <= 2048
    assert 512 <= config.max_new_tokens("answer") <= 2048

    # The observed failure: 16 candidates truncated at 1536. A full candidate
    # list must clear that.
    from pt_healthcare.prompts import build_decision_prompt

    full = {"medical": ["colonoscopy"], "hospital": [], "insurer": [], "medication": [],
            "cpt_candidates": [{"code": f"453{i}", "text": "x" * 120, "score": 0.9}
                               for i in range(8)],
            "hcpcs_candidates": [{"code": f"G01{i}", "text": "y" * 120, "score": 0.8}
                                 for i in range(8)]}
    prompt = build_decision_prompt(full, "colonoscopy")
    assert config.max_new_tokens("decide", prompt) > 1536

    # An env pin is the escape hatch and beats the formula.
    import os

    os.environ["PT_MAX_NEW_TOKENS_DECIDE"] = "123"
    try:
        assert config.max_new_tokens("decide", "colonoscopy " * 500) == 123
    finally:
        del os.environ["PT_MAX_NEW_TOKENS_DECIDE"]


def test_categorizer_prompt_is_unchanged_without_known_values():
    """Kept as a guard: there is no second prompt shape any more.

    The vocabulary variant was removed, so this now asserts the signature takes no
    vocabulary at all — a caller passing one gets a TypeError rather than silently
    different output.
    """
    import pytest

    assert build_categorizer_prompt("q") == build_categorizer_prompt("q")

    with pytest.raises(TypeError):
        build_categorizer_prompt("q", ["Upmc Altoona"], ["Aetna"])


def test_categorizer_prompt_shows_a_fully_populated_price_query():
    """The multi-entity case, taught as a worked example."""
    prompt = build_categorizer_prompt("q")

    assert (
        '"medical": ["CPT 93306", "heart ultrasound with Doppler"], '
        '"hospital": ["Houston Methodist"], "insurer": ["Blue Cross"]' in prompt
    )


def test_every_model_call_is_deterministic():
    """All three calls must be greedy.

    The categorizer and the answer step both used to sample, so the same query
    produced different entities and different answers on consecutive runs.
    """
    import inspect

    from pt_healthcare.llm import MedGemmaEngine

    source = inspect.getsource(MedGemmaEngine)

    assert source.count("do_sample=False") == 4, (
        "categorize/propose/decide/answer must all be deterministic"
    )


def test_decision_prompt_compacts_and_serializes_candidates():
    categorization = {
        "medical": ["diagnostic mammogram"],
        "cpt_candidates": [
            {"code": "77065", "text": "Diagnostic mammography, unilateral", "score": 0.8605},
            {"code": "77065", "text": "duplicate", "score": 0.1},
        ],
        "hcpcs_candidates": [
            {"code": "G0204", "text": "Diagnostic mammography", "score": 0.7996},
        ],
    }

    prompt = build_decision_prompt(categorization, "query")

    assert 'Procedure: ["diagnostic mammogram"]' in prompt
    assert '"code": "77065"' in prompt
    assert '"code": "G0204"' in prompt
    # The duplicate was removed by compact_candidates.
    assert prompt.count('"code": "77065"') == 1
    assert '"use_codes": "cpt"' in prompt


def test_categorizer_prompt_keeps_the_whole_procedure_phrase():
    """v3 run 2026-12-03: 57 of 68 colonoscopy questions were extracted as the bare
    word "colonoscopy", dropping "to stop bleeding" / "with a balloon", and every one
    retrieved the same five codes. Phrases of 1-2 words retrieved the right code 20%
    of the time, full phrases 78%. Every example used to show a bare head noun."""
    prompt = build_categorizer_prompt("q")

    assert "copy the whole phrase, not just the service name" in prompt
    assert '"medical": ["CPT 93306", "heart ultrasound with Doppler"]' in prompt


def test_categorizer_prompt_covers_the_terse_cost_phrasing():
    """The two reported failures, neither of which resembled any other example.

    "Cost of colonoscopy at UPMC Presby?" and "How much would an X-ray cost?" both
    came back with an empty medical list, while the full-sentence examples — and a
    query matching one verbatim — extracted correctly. The prompt now shows the
    terse shape.
    """
    prompt = build_categorizer_prompt("q")

    assert '"medical": ["colonoscopy"]' in prompt
    assert '"medical": ["X-ray"]' in prompt
    assert "short or clipped phrase still counts" in prompt


def test_decision_prompt_caps_candidates_at_eight():
    categorization = {
        "medical": ["x"],
        "cpt_candidates": [
            {"code": str(i), "text": "t", "score": i} for i in range(20)
        ],
        "hcpcs_candidates": [],
    }

    prompt = build_decision_prompt(categorization, "query")

    # 8 CPT codes kept, the 9th (code "8") never appears.
    assert '"code": "7"' in prompt
    assert '"code": "8"' not in prompt.split("HCPCS candidates:")[0]


def test_answer_prompt_includes_query_output_and_candidates():
    prompt = build_answer_prompt(
        user_query="best hospital for a colonoscopy?",
        output={"cpt_list": ["45378"]},
        code_plausible={"match_count": 95},
    )

    assert "best hospital for a colonoscopy?" in prompt
    assert "45378" in prompt
    assert "95" in prompt
    assert "Answer:" in prompt


def test_the_answer_prompt_sends_a_few_rows_not_the_whole_dump():
    """The answer step used to receive the pipeline dump: ~8,000 prompt tokens."""
    import pandas as pd

    from pt_healthcare.prompts import build_answer_prompt

    rows = pd.DataFrame([
        {
            "row_id": f"r{index}",
            "hospital_name": "UPMC Presbyterian",
            "payer_name": "UPMC Health Plan",
            "plan_name": "PPO",
            "CPT": "77065",
            "standard_charge|negotiated_dollar": 100.0 + index,
            "standard_charge|discounted_cash": 200.0,
            "standard_charge|gross": 450.0,
        }
        for index in range(40)
    ])

    prompt = build_answer_prompt(
        "What does a diagnostic mammogram cost?",
        {"cpt_candidates": [{"code": "77065", "description": "x" * 200}] * 20},
        {"cpt_list": ["77065"], "price_summary": rows},
    )

    assert len(prompt) < 3000, len(prompt)
    assert "negotiated $100.00" in prompt
    assert prompt.count("row r") == 12


def test_several_codes_each_reach_the_answer_and_none_is_lost():
    """A bill lists several codes; the first must not fill every row slot."""
    import pandas as pd

    rows = pd.DataFrame(
        [{"row_id": f"a{i}", "CPT": "45378", "standard_charge|negotiated_dollar": 900.0}
         for i in range(30)]
        + [{"row_id": f"b{i}", "CPT": "88305", "standard_charge|negotiated_dollar": 80.0}
           for i in range(3)]
    )

    prompt = build_answer_prompt(
        "CPT 45378, 88305 and 45380 at UPMC Presby",
        {"cpt_list": ["45378", "88305", "45380"], "source": "question",
         "not_in_index": ["99999"]},
        {"price_summary": rows},
    )

    assert "- 45378: 30 rows" in prompt
    assert "- 88305: 3 rows" in prompt
    assert "- 45380: no published price rows" in prompt
    row_lines = [line for line in prompt.splitlines() if line.startswith("row ")]
    assert sum(line.startswith("row b") for line in row_lines) == 3, "the second code keeps its rows"
    assert len(row_lines) == 12
    assert "not in the code index (no price was looked up): 99999" in prompt
    assert "Answer for every code the user gave" in prompt
    assert "candidates only" not in prompt


def test_codes_from_retrieval_keep_the_candidate_framing():
    prompt = build_answer_prompt("colonoscopy cost?", {"cpt_list": ["45378"]}, {})

    assert "candidates only" in prompt


def test_user_codes_still_match_the_row_to_the_question_plan():
    """2026-12-04 A0: without this the answer quoted the first (cheapest) row."""
    prompt = build_answer_prompt(
        "CPT 70553 at Upmc Bedford, UPMC Health Plan Managed Medicare",
        {"cpt_list": ["70553"], "source": "question"},
        {},
    )

    assert "original question" in prompt
    assert "hospital, payer and plan" in prompt
    assert "Do not quote the first row just because it is" in prompt


def test_consensus_prompt_hides_order_and_score_and_says_choose_by_meaning():
    prompt = build_decision_prompt(
        {
            "medical": ["knee scope surgery repairing one meniscus"],
            "consensus": True,
            "cpt_candidates": [
                {"code": "27490", "text": "Arthroscopy, knee, for meniscus repair",
                 "score": 5.7, "rank": 1, "source": "search", "hospitals": 0},
                {"code": "29882", "text": "Arthroscopy, knee, surgical; meniscus repair",
                 "score": 4.4, "rank": 2, "source": "search+model", "hospitals": 15,
                 "billed_as": "ARTHROSCOPY, KNEE, SURGICAL; WITH MENISCUS REPAIR"},
            ],
            "hcpcs_candidates": [],
        },
        "knee scope repairing one meniscus at Upmc Williamsport",
    )

    assert prompt.startswith("Choose the billing code")
    assert '"score"' not in prompt and '"rank"' not in prompt
    assert "the order means nothing" in prompt
    assert "Never choose a code because it is first" in prompt
    assert '"source": "search+model"' in prompt


def test_propose_and_decide_prompts_have_a_no_code_path():
    """A procedure that does not exist gets empty lists, not the code of the real
    procedure it resembles."""
    from pt_healthcare.prompts import build_proposal_prompt

    proposal = build_proposal_prompt(["x"], "q")
    assert "does not exist, return empty lists" in proposal
    assert "Do not give the code of the plain procedure it resembles" in proposal

    consensus = build_decision_prompt(
        {"medical": ["x"], "consensus": True, "cpt_candidates": [], "hcpcs_candidates": []}, "q")
    assert 'set "use_codes" to "none" and return empty lists' in consensus
    assert "Do not choose the\n  nearest code" in consensus

    # a real code that is not priced here must not be swapped for a priced neighbour
    assert "Never substitute a related code" in consensus
    assert "Never add a second code to cover a part the first code" in consensus
    assert "Read the Query too" in consensus and "Read the Query too" in proposal

    search = build_decision_prompt({"medical": ["x"], "cpt_candidates": [], "hcpcs_candidates": []}, "q")
    assert '"none" with empty lists' in search
