"""End-to-end pipeline tests with fake retriever/engine (no models, no GPU)."""

import json

import pandas as pd
import pytest

from pt_healthcare.pipeline import HealthcarePricingPipeline, orchestration


def make_mrf() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": [1, 2],
            "description": ["MAMMO DIGITAL DX UNI WWO CAD", "MRI BRAIN"],
            "billing_class": ["facility", "facility"],
            "setting": ["outpatient", "outpatient"],
            "hospital_name": ["Upmc Presbyterian Shadyside", "Upmc Childrens"],
            "payer_name": ["UPMC Health Plan", "Aetna"],
            "plan_name": ["Commercial", "Commercial"],
            "modifiers": [None, None],
            "CPT": ["77065", None],
            "HCPCS": ["G0206", "A9579"],
            "standard_charge|gross": [905.0, 1200.0],
            "standard_charge|discounted_cash": [543.0, 800.0],
            "standard_charge|negotiated_dollar": [228.75, 400.0],
            "median_amount": [None, None],
            "10th_percentile": [None, None],
            "90th_percentile": [None, None],
            "standard_charge|min": [58.27, 100.0],
            "standard_charge|max": [769.25, 900.0],
            "standard_charge|methodology": ["fee schedule", "fee schedule"],
        }
    )


class FakeRetriever:
    def __init__(self, cpt, hcpcs):
        self._cpt = cpt
        self._hcpcs = hcpcs
        self.calls = []

    def retrieve_cpt(self, categorized, top_k=None):
        self.calls.append(("cpt", dict(categorized), top_k))
        return self._cpt

    def retrieve_hcpcs(self, categorized, top_k=None):
        self.calls.append(("hcpcs", dict(categorized), top_k))
        return self._hcpcs

    # Exact lookup: a row per requested code, empty text when the index lacks it.
    known = {"77065": "Diagnostic mammography, unilateral", "G0206": "Diagnostic mammography"}

    def _exact(self, codes):
        return pd.DataFrame(
            [{"rank": i, "score": 1.0 if code in self.known else 0.0, "code": code,
              "text": self.known.get(code, "")} for i, code in enumerate(codes, start=1)],
            columns=["rank", "score", "code", "text"],
        )

    def lookup_cpt(self, codes):
        self.calls.append(("lookup_cpt", list(codes)))
        return self._exact(codes)

    def lookup_hcpcs(self, codes):
        self.calls.append(("lookup_hcpcs", list(codes)))
        return self._exact(codes)


class FakeEngine:
    def __init__(self, categorization, decision):
        self.categorization = categorization
        self.decision = decision
        self.answer_args = None
        self.categorize_args = None

    def categorize(self, user_query, hospitals=(), insurers=()):
        self.categorize_args = (user_query, list(hospitals), list(insurers))
        return json.dumps(self.categorization)

    def decide(self, categorization, user_query):
        return "```json\n" + json.dumps(self.decision) + "\n```"

    def answer(self, user_query, output, code_plausible):
        self.answer_args = (user_query, output, code_plausible)
        return "FINAL ANSWER"


def cpt_candidates():
    return pd.DataFrame(
        [
            {"rank": 1, "score": 0.86, "code": "77065", "text": "Diagnostic mammography"},
            {"rank": 2, "score": 0.90, "code": "76090", "text": "Mammography; unilateral"},
        ]
    )


def hcpcs_candidates():
    return pd.DataFrame(
        [
            {"rank": 1, "score": 0.79, "code": "G0206", "text": "Diagnostic mammography"},
        ]
    )


def make_pipeline(decision, categorization=None, **kwargs):
    categorization = categorization or {
        "medical": ["diagnostic mammogram"],
        "hospital": ["UPMC Presbyterian"],
        "insurer": ["UPMC Health Plan"],
        "medication": [],
    }
    retriever = FakeRetriever(cpt_candidates(), hcpcs_candidates())
    engine = FakeEngine(categorization, decision)
    pipeline = HealthcarePricingPipeline(
        retriever=retriever,
        engine=engine,
        mrf_data=make_mrf(),
        **kwargs,
    )
    return pipeline, retriever, engine


def test_pipeline_returns_expected_keys_and_filters_prices():
    pipeline, retriever, engine = make_pipeline(
        {
            "use_codes": "both",
            "cpt_list": ["77065"],
            "hcpcs_list": ["G0206"],
        }
    )

    result = pipeline.run("diagnostic mammogram at UPMC Presbyterian", verbose=False)

    assert set(result) == {
        "categorized",
        "cpt_candidates",
        "hcpcs_candidates",
        "output",
        "code_plausible",
        "answer",
        "reasoning",
        "route",
        "total_seconds",
    }
    assert result["output"]["cpt_list"] == ["77065"]
    assert result["output"]["hcpcs_list"] == ["G0206"]
    assert result["code_plausible"]["match_count"] == 1
    assert result["answer"] == "FINAL ANSWER"
    assert result["total_seconds"] >= 0


def test_pipeline_rejects_hallucinated_codes():
    """A code the model selected but that was never retrieved must be dropped."""
    pipeline, _, _ = make_pipeline(
        {
            "use_codes": "cpt",
            "cpt_list": ["77065", "99999"],
            "hcpcs_list": ["ZZ999"],
        }
    )

    result = pipeline.run("query", verbose=False)

    assert result["output"]["cpt_list"] == ["77065"]
    assert result["output"]["hcpcs_list"] == []


def test_pipeline_with_no_surviving_codes_falls_back_to_payer_and_hospital():
    """Carried over from sql_answer, and deliberate: with no code left to filter
    on, the dataset is not constrained by code at all — only the payer and
    hospital filters apply. So an all-hallucinated decision still returns rows.
    """
    pipeline, _, _ = make_pipeline(
        {
            "use_codes": "none",
            "cpt_list": ["00000"],
            "hcpcs_list": [],
        }
    )

    result = pipeline.run("query", verbose=False)

    assert result["output"]["cpt_list"] == []
    assert result["code_plausible"]["filters_used"]["cpt_codes"] == []
    assert result["code_plausible"]["match_count"] == 1  # the UPMC Presbyterian row


def test_answer_receives_entity_linked_context():
    pipeline, _, engine = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}
    )

    pipeline.run("diagnostic mammogram", verbose=False)

    user_query, output, code_plausible = engine.answer_args
    assert user_query == "diagnostic mammogram"
    assert output["cpt_list"] == ["77065"]
    # The model said "UPMC Presbyterian"; the resolver adopted the file's spelling.
    assert code_plausible["filters_used"]["hospitals"] == ["upmc presbyterian shadyside"]


def test_vocabulary_is_computed_once():
    pipeline, _, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}
    )

    assert pipeline.hospital_names() is pipeline.hospital_names()
    assert pipeline.payer_names() is pipeline.payer_names()


def test_category_words_and_near_misses_are_fixed_before_filtering():
    """The reported failure: hospital ['hospital'], insurer a near miss.

    "hospital" is a category word, not a facility, and the filter is a substring
    match — left alone it silently selects an arbitrary slice of the file or
    nothing at all.
    """
    pipeline, _, engine = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
        categorization={
            "medical": ["colonoscopy"],
            "hospital": ["hospital"],
            "insurer": ["UPMC Plan"],
            "medication": [],
        },
    )

    result = pipeline.run("colonoscopy", verbose=False)

    filters = result["code_plausible"]["filters_used"]

    assert filters["hospitals"] == []
    assert [name.casefold() for name in filters["insurers"]] == ["upmc health plan"]
    # with the placeholder gone no hospital is left, so it asks for one
    assert result["stopped"] == "no_hospital"
    assert engine.answer_args is None


def test_a_code_without_a_hospital_asks_for_the_hospital():
    """Rates differ by hospital: a code priced across all of them is not the user's price."""
    from pt_healthcare.vocabulary import ASK_FOR_HOSPITAL

    pipeline, _, engine = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
        categorization={"medical": ["mammogram"], "hospital": [], "insurer": ["Aetna"],
                        "medication": []},
    )

    result = pipeline.run("How much is a diagnostic mammogram with Aetna?", verbose=False)

    assert result["stopped"] == "no_hospital"
    assert result["answer"] == ASK_FOR_HOSPITAL


def test_nothing_to_price_means_no_price_answer_and_no_step_seven():
    """An empty extraction must not be answered with the whole price file.

    sql_answer() with no codes and no filters narrows nothing, so it matches every
    row of the MRF — which the answer step would then present as the cost of
    whatever was asked.
    """
    pipeline, _, engine = make_pipeline(
        {"use_codes": "none", "cpt_list": [], "hcpcs_list": []},
        categorization={
            "medical": [],
            "hospital": [],
            "insurer": [],
            "medication": [],
        },
    )

    result = pipeline.run("How much woudl an X-ray cost?", verbose=False)

    assert result["stopped"] == "nothing_to_filter"
    assert result["code_plausible"]["match_count"] == 0
    assert len(result["code_plausible"]["price_summary"]) == 0
    assert engine.answer_args is None


def test_a_payer_filter_alone_still_prices():
    """The guard must not fire when a payer or hospital still constrains the query."""
    pipeline, _, _ = make_pipeline(
        {"use_codes": "none", "cpt_list": [], "hcpcs_list": []}
    )

    result = pipeline.run("query", verbose=False)

    assert "stopped" not in result
    assert result["code_plausible"]["match_count"] == 1


def test_top_k_is_forwarded_to_the_retriever():
    pipeline, retriever, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": [], "hcpcs_list": []},
        top_k=3,
    )

    pipeline.run("query", verbose=False)

    # priced mode (default) fetches deeper, then keeps the first 3 priced codes
    from pt_healthcare import config

    assert retriever.calls[0][2] == 3 * config.candidate_depth()
    assert retriever.calls[1][2] == 3 * config.candidate_depth()


def test_top_k_is_forwarded_unchanged_with_all_candidates():
    pipeline, retriever, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": [], "hcpcs_list": []},
        top_k=3,
        candidates="all",
    )

    pipeline.run("query", verbose=False)

    assert retriever.calls[0][2] == 3
    assert retriever.calls[1][2] == 3


def test_candidates_are_narrowed_to_codes_the_mrf_prices():
    """76090 is in the index but no MRF row lists it: the decision never sees it."""
    pipeline, _, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}
    )

    result = pipeline.run("diagnostic mammogram at UPMC Presbyterian", verbose=False)

    cpt = result["cpt_candidates"]
    assert cpt["code"].tolist() == ["77065"]
    assert cpt.iloc[0]["hospitals"] == 1
    assert cpt.iloc[0]["billed_as"] == "MAMMO DIGITAL DX UNI WWO CAD"
    assert result["output"]["cpt_list"] == ["77065"]


def test_verbose_uses_the_injected_printer():
    messages = []
    pipeline, _, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
        printer=messages.append,
    )

    pipeline.run("query", verbose=True)

    assert any("STEP 1/7" in message for message in messages)
    assert any("PIPELINE COMPLETE" in message for message in messages)


def test_quiet_pipeline_prints_nothing():
    messages = []
    pipeline, _, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
        printer=messages.append,
    )

    pipeline.run("query", verbose=False)

    assert messages == []


def test_orchestration_free_function_matches_notebook_api():
    retriever = FakeRetriever(cpt_candidates(), hcpcs_candidates())
    engine = FakeEngine(
        {
            "medical": ["diagnostic mammogram"],
            "hospital": ["UPMC Presbyterian"],
            "insurer": [],
            "medication": [],
        },
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
    )

    result = orchestration(
        "diagnostic mammogram",
        verbose=False,
        retriever=retriever,
        engine=engine,
        mrf_data=make_mrf(),
    )

    assert result["output"]["cpt_list"] == ["77065"]


class NoDecideEngine(FakeEngine):
    def decide(self, categorization, user_query):
        raise AssertionError("the decision model must not run for a valid stated code")


def test_stated_code_skips_retrieval_and_decision_and_reaches_sql():
    """"price of CPT 77065 at UPMC Presby": checked in the index, then priced directly."""
    retriever = FakeRetriever(cpt_candidates(), hcpcs_candidates())
    engine = NoDecideEngine(
        {"medical": ["cpt 77065"], "hospital": ["UPMC Presby"], "insurer": [], "medication": []},
        decision=None,
    )
    pipeline = HealthcarePricingPipeline(retriever=retriever, engine=engine, mrf_data=make_mrf())

    result = pipeline.run("give me the price of cpt 77065 at upmc presby?", verbose=False)

    assert result["route"] == "stated_code"
    assert [call[0] for call in retriever.calls] == ["lookup_cpt"]
    assert result["output"] == {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": [],
                                "source": "question", "not_in_index": []}
    assert result["code_plausible"]["filters_used"]["cpt_codes"] == ["77065"]
    assert result["code_plausible"]["match_count"] == 1


def test_stated_code_missing_from_the_index_falls_back_to_retrieval():
    pipeline, retriever, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}
    )

    result = pipeline.run("price of cpt 99999 at UPMC Presbyterian", verbose=False)

    assert result["route"] == "model"
    assert [call[0] for call in retriever.calls] == ["lookup_cpt", "cpt", "hcpcs"]
    assert result["output"]["cpt_list"] == ["77065"]


def test_valid_stated_codes_are_kept_and_unknown_ones_dropped():
    retriever = FakeRetriever(cpt_candidates(), hcpcs_candidates())
    engine = NoDecideEngine(
        {"medical": [], "hospital": [], "insurer": [], "medication": []}, decision=None
    )
    pipeline = HealthcarePricingPipeline(retriever=retriever, engine=engine, mrf_data=make_mrf())

    result = pipeline.run("cost of CPT 77065, CPT 12345 and G0206", verbose=False)

    assert result["route"] == "stated_code"
    assert result["output"]["cpt_list"] == ["77065"]
    assert result["output"]["hcpcs_list"] == ["G0206"]
    assert result["output"]["not_in_index"] == ["12345"], "an unknown code is reported, not lost"


def test_a_list_of_codes_copied_off_a_bill_is_priced_in_full():
    retriever = FakeRetriever(cpt_candidates(), hcpcs_candidates())
    engine = NoDecideEngine(
        {"medical": [], "hospital": ["UPMC Presbyterian"], "insurer": [], "medication": []},
        decision=None,
    )
    pipeline = HealthcarePricingPipeline(retriever=retriever, engine=engine, mrf_data=make_mrf())

    result = pipeline.run("CPT codes 77065 and 12345, G0206 at UPMC Presbyterian", verbose=False)

    assert result["route"] == "stated_code"
    assert result["code_plausible"]["filters_used"]["cpt_codes"] == ["77065"]
    assert result["code_plausible"]["filters_used"]["hcpcs_codes"] == ["G0206"]
    _, output, _ = engine.answer_args
    assert output["source"] == "question"
    assert output["not_in_index"] == ["12345"]


def test_a_bare_five_digit_number_is_not_a_stated_code():
    """A zip code must not bypass retrieval."""
    pipeline, retriever, _ = make_pipeline(
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}
    )

    result = pipeline.run("mammogram cost near 15213", verbose=False)

    assert result["route"] == "model"
    assert not any(call[0].startswith("lookup") for call in retriever.calls)


class ProposingEngine(FakeEngine):
    """Names G0206 itself; the search only found 77065."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decide_context = None

    def propose(self, medical, user_query):
        return '{"cpt_list": [], "hcpcs_list": ["G0206"]}'

    def decide(self, categorization, user_query):
        self.decide_context = categorization
        return super().decide(categorization, user_query)


def test_consensus_merges_the_models_code_into_the_candidates():
    retriever = FakeRetriever(cpt_candidates(), pd.DataFrame(columns=["rank", "score", "code", "text"]))
    engine = ProposingEngine(
        {"medical": ["diagnostic mammogram"], "hospital": ["UPMC Presbyterian"],
         "insurer": [], "medication": []},
        {"use_codes": "both", "cpt_list": ["77065"], "hcpcs_list": ["G0206"]},
    )
    pipeline = HealthcarePricingPipeline(retriever=retriever, engine=engine, mrf_data=make_mrf(),
                                         decide_mode="consensus")

    result = pipeline.run("diagnostic mammogram at UPMC Presbyterian", verbose=False)

    assert engine.decide_context["consensus"] is True
    hcpcs = engine.decide_context["hcpcs_candidates"]
    assert [(c["code"], c["source"]) for c in hcpcs] == [("G0206", "model")]
    assert result["output"]["hcpcs_list"] == ["G0206"], "validated: it is in the merged list"


class ProposesNothingEngine(FakeEngine):
    """Names no code for the procedure, then the decision picks 77065 anyway."""

    def propose(self, medical, user_query):
        return '{"cpt_list": [], "hcpcs_list": []}'


def _guard_pipeline(medical):
    engine = ProposesNothingEngine(
        {"medical": [medical], "hospital": ["UPMC Presbyterian"], "insurer": [], "medication": []},
        {"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []},
    )
    pipeline = HealthcarePricingPipeline(
        retriever=FakeRetriever(cpt_candidates(), hcpcs_candidates()), engine=engine,
        mrf_data=make_mrf(), decide_mode="consensus")
    return pipeline, engine


def test_no_code_from_the_model_stops_before_pricing_the_whole_hospital():
    """With the codes dropped, a hospital filter alone would price every row that
    hospital publishes; the run stops and says no code describes the procedure."""
    pipeline, engine = _guard_pipeline("holographic mammogram")

    result = pipeline.run("holographic mammogram at UPMC Presbyterian", verbose=False)

    assert result["stopped"] == "no_matching_code"
    assert result["output"]["cpt_list"] == [] and result["output"]["use_codes"] == "none"
    assert result["output"]["no_matching_code"] == ["holographic"]
    assert result["code_plausible"]["match_count"] == 0
    assert engine.answer_args is None
    assert "holographic mammogram" in result["answer"]


def test_a_pick_that_describes_the_procedure_is_priced_despite_an_empty_proposal():
    pipeline, _ = _guard_pipeline("diagnostic mammogram")

    result = pipeline.run("diagnostic mammogram at UPMC Presbyterian", verbose=False)

    assert "stopped" not in result
    assert result["output"]["cpt_list"] == ["77065"]



def test_a_quoted_descriptor_skips_retrieval_and_decision():
    # the question spells out 77065's index descriptor word for word
    pipeline, retriever, engine = make_pipeline({"use_codes": "none"})
    engine = NoDecideEngine(engine.categorization, engine.decision)
    pipeline.engine = engine
    pipeline._catalog = lambda: {"CPT": {"77065": "Diagnostic mammography, unilateral, including CAD"}}

    result = pipeline.run(
        "Diagnostic mammography, unilateral, including CAD at UPMC Presbyterian with UPMC Health Plan?",
        verbose=False)

    assert result["route"] == "stated_description"
    assert result["output"]["cpt_list"] == ["77065"]
    assert "source" not in result["output"], "the user typed no code"
    assert not [c for c in retriever.calls if c[0] in ("cpt", "hcpcs")]


def test_a_guidance_add_on_is_not_priced_as_the_procedure():
    pipeline, retriever, _ = make_pipeline({"use_codes": "cpt", "cpt_list": ["77065", "76942"],
                                            "hcpcs_list": []})
    retriever._cpt = pd.concat([cpt_candidates(), pd.DataFrame(
        [{"rank": 3, "score": 0.5, "code": "76942", "text": "Ultrasound guidance for biopsy"}])],
        ignore_index=True)
    retriever.known = {**FakeRetriever.known, "76942": "Ultrasound guidance for biopsy"}

    result = pipeline.run("mammogram with a needle biopsy at UPMC Presbyterian", verbose=False)

    assert result["output"]["cpt_list"] == ["77065"]
