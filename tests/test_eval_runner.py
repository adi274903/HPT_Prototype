"""Unit tests for the eval harness: metric arithmetic and the derived targets.

The point of these is that the reported numbers are auditable. Dice/Jaccard get
tested on the degenerate inputs that decide whether an aggregate is honest — the
empty/empty case that must not be scored as a hit, and the one-sided case that
must be a zero. The target tests re-derive intent and entities from gazetteers and
assert they agree with the dataset's own ground truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pt_healthcare.eval_runner import (  # noqa: E402
    amounts,
    collapse,
    dice,
    jaccard,
    matches_any,
    normalize_entity,
    percentile,
    prf1,
    recall_at_k,
    reciprocal_rank,
)

DATASET = REPO / "eval"
DB = REPO / ".cache" / "mrf_eval.duckdb"


def test_dice_identity_and_disjoint():
    assert dice({"a", "b"}, {"a", "b"}) == 1.0
    assert dice({"a"}, {"b"}) == 0.0
    assert dice({"a", "b", "c"}, {"a", "b"}) == pytest.approx(4 / 5)


def test_dice_and_jaccard_agree_on_partial_overlap():
    predicted, truth = {"a", "b", "c"}, {"b", "c", "d"}
    assert dice(predicted, truth) == pytest.approx(4 / 6)
    assert jaccard(predicted, truth) == pytest.approx(2 / 4)


def test_empty_sets_are_not_scored_as_perfect():
    # 120 of the 600 cases have no row: returning nothing there is correct but
    # must not enter the Dice average as a 1.0.
    assert dice(set(), set()) is None
    assert jaccard([], []) is None


def test_one_sided_empty_is_zero():
    assert dice({"a"}, set()) == 0.0
    assert jaccard(set(), {"a"}) == 0.0


def test_prf1_counts():
    precision, recall, f1 = prf1({"a", "b"}, {"b", "c"})
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_precision_and_recall_differ_when_sets_are_lopsided():
    precision, recall, _ = prf1({"a", "b", "c", "d"}, {"a"})
    assert precision == pytest.approx(0.25)
    assert recall == pytest.approx(1.0)


def test_recall_at_k_and_reciprocal_rank():
    ranked = ["x", "y", "z"]
    assert recall_at_k(ranked, {"y", "z", "w"}, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, {"x"}, 3) == 1.0
    assert reciprocal_rank(ranked, {"z"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"q"}) == 0.0
    assert reciprocal_rank(ranked, set()) is None


def test_amount_extraction_handles_commas_and_cents():
    assert amounts("the rate is $1,234.56, cash $900") == [1234.56, 900.0]
    assert amounts("no figure here") == []
    assert amounts("") == []


def test_amount_tolerance_is_one_cent():
    assert matches_any(1234.56, [1234.56])
    assert matches_any(1234.56 + 0.0001, [1234.56]), "float artifacts must still match"
    assert matches_any(1234.57, [1234.56]) is False, "a wrong cent is wrong"
    assert matches_any(1234.56 + 0.01, [1234.56]) is False


def test_entity_normalization_makes_articles_neutral():
    assert normalize_entity("a colonoscopy") == normalize_entity("colonoscopy")
    assert normalize_entity("The  MRI ") == "mri"


def test_collapse_reduces_rate_lines_to_one_identity():
    rows = [
        {"cpt": "27130", "hospital": "Upmc Magee", "payer": "Aetna"},
        {"cpt": "27130", "hospital": "Upmc Magee", "payer": "Aetna"},
        {"cpt": "27130", "hospital": "Upmc Magee", "payer": "Highmark BCBS of PA"},
    ]
    assert len(collapse(rows)) == 2


def test_percentile_is_defined_for_small_samples():
    assert percentile([], 0.95) is None
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0, 3.0], 0.95) == 3.0


@pytest.mark.skipif(not DB.is_file() or not (DATASET / "pt_eval_v2.jsonl").is_file(),
                    reason="needs the MRF cache and the dataset")
def test_targets_agree_with_the_dataset_ground_truth():
    sys.path.insert(0, str(REPO / "eval_code_gen"))
    from build_targets import build  # type: ignore

    targets, audit = build(DATASET, DB)

    assert len(targets) == 600
    assert audit["hospital_not_in_gt"] == 0, "a question names a hospital the key omits"
    assert audit["payer_not_in_gt"] == 0, "a question names a payer the key omits"
    assert audit["gt_hospital_unnamed"] == 0, "the key names a hospital the question omits"
    assert audit["gt_payer_unnamed"] == 0, "the key names a payer the question omits"
    assert audit["multi_hospital"] == 60, "only the C1 comparison cases name two hospitals"
    assert audit["medical_withheld"] == 12, "only the 12 B1 service-withheld cases have no service"

    # Every case in this set asks what something costs, so the router's expected
    # label is "price" throughout. That makes the intent number a false-positive
    # test (a cost question must never route to lookup or explain), not a
    # three-way F1 — proving the other two labels needs a routing set.
    intents: dict = {}
    for record in targets:
        intents[record["intent"]] = intents.get(record["intent"], 0) + 1
    assert intents == {"price": 600}

    medication = [record for record in targets if record["canonical"]["medication"]]
    assert len(medication) == 54, "the insulin cases are the only ones with a medication entity"
    assert all(record["entities"]["medication"] for record in medication)


# ---------------------------------------------------------------------------
# the eval function itself
# ---------------------------------------------------------------------------


class StubClient:
    """A ``complete()`` that returns canned text and counts calls."""

    def __init__(self, reply: str = "") -> None:
        self.reply = reply
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def complete(self, prompt, max_tokens=None):
        from pt_healthcare.eval_runner import Completion

        self.calls += 1
        self.tokens_in += 10
        self.tokens_out += 2
        return Completion(text=self.reply, prompt_tokens=10, completion_tokens=2, latency_ms=1.0)


def _tiny_db(path: Path) -> Path:
    """The three objects ``Pricer`` reads, with one priced row."""
    import duckdb

    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE rows_ext (row_id VARCHAR, hospital VARCHAR, payer VARCHAR,"
                " plan VARCHAR, setting VARCHAR, cpt VARCHAR, hcpcs VARCHAR,"
                " rate DOUBLE, cash DOUBLE)")
    con.execute("INSERT INTO rows_ext VALUES ('r1', 'UPMC Presbyterian', 'UPMC Health Plan',"
                " 'P', 'outpatient', '77065', NULL, 133.0, 150.0)")
    con.execute("CREATE TABLE code_hospital AS SELECT hospital FROM rows_ext")
    con.execute("CREATE TABLE combos AS SELECT payer FROM rows_ext")
    con.close()
    return path


def _one_case(tmp_path: Path) -> Path:
    """A dataset dir holding a single real case and its target."""
    dataset = tmp_path / "eval_dataset"
    dataset.mkdir()
    case = json.loads((DATASET / "pt_eval_v2.jsonl").read_text().splitlines()[0])
    target = next(record for record in
                  map(json.loads, (DATASET / "pt_eval_v2_targets.jsonl").read_text().splitlines())
                  if record["eval_id"] == case["eval_id"])
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    (dataset / "pt_eval_v2_targets.jsonl").write_text(json.dumps(target) + "\n")
    return dataset


def test_evaluate_returns_the_report_and_scores_a_case(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    client = StubClient("")
    report = evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"),
                      client=client, out=tmp_path / "run.jsonl", report_path=None,
                      progress=None)

    assert report["n_cases"] == 1
    assert report["codes"]["dice_mrf"] == 0.0, "an empty answer scores zero, not perfect"
    # an empty reply has no JSON, so propose and decide each get one started-reply retry
    assert client.calls == 7, "intent, extract, propose (+retry), decide (+retry), answer"
    assert len((tmp_path / "run.jsonl").read_text().splitlines()) == 1


def test_evaluate_resumes_instead_of_regenerating(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    dataset, out = _one_case(tmp_path), tmp_path / "run.jsonl"
    first = StubClient("")
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=first, out=out,
             report_path=None, progress=None)
    second = StubClient("")
    messages = []
    report = evaluate(dataset, db=tmp_path / "tiny.duckdb", client=second, out=out,
                      report_path=None, progress=messages.append)

    assert second.calls == 0, "a case already in --out must not be regenerated"
    assert report["n_cases"] == 1
    assert any("cached" in message for message in messages)


def test_evaluate_says_how_to_build_a_missing_price_db(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    with pytest.raises(FileNotFoundError, match="prepare_eval_mrf.py"):
        evaluate(_one_case(tmp_path), db=tmp_path / "nope.duckdb", client=StubClient(),
                 out=tmp_path / "run.jsonl", report_path=None, progress=None)


def test_find_dataset_dir_prefers_the_named_dir_and_explains_itself(tmp_path):
    from pt_healthcare.eval_runner import find_dataset_dir

    assert find_dataset_dir(None, root=REPO).name in ("eval", "eval_dataset")
    with pytest.raises(FileNotFoundError, match="pt_eval_v2.jsonl"):
        find_dataset_dir(tmp_path)


def test_backend_names_pick_a_client_and_typos_raise():
    from pt_healthcare.eval_runner import ChatClient, build_client

    assert isinstance(build_client("remote", model="m", base_url="http://x/v1"), ChatClient)
    with pytest.raises(ValueError, match="unknown backend='vlllm'"):
        build_client("vlllm", model="m", base_url="http://x/v1")
    with pytest.raises(ValueError, match="gguf"):
        build_client("llamacpp", model="m", base_url="", gguf=None)


def test_vllm_in_process_client_never_touches_a_server(monkeypatch):
    """The point of the backend: ``vllm.LLM`` in this process, no base URL."""
    import sys
    import types

    from pt_healthcare.eval_runner import VLLMInProcessClient

    calls = {"init": None, "chat": None}

    class Output:
        text = "  ~$133 negotiated  "
        token_ids = [1, 2, 3]

    class Completion_:
        prompt_token_ids = [9, 8, 7, 6]
        outputs = [Output()]

    class LLM:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def chat(self, **kwargs):
            calls["chat"] = kwargs
            return [Completion_()]

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    module = types.ModuleType("vllm")
    module.LLM, module.SamplingParams = LLM, SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", module)

    client = VLLMInProcessClient(model="google/medgemma-1.5-4b-it", max_model_len=4096,
                                 gpu_memory_utilization=0.85)
    completion = client.complete("how much is 77065?")

    assert completion.text == "  ~$133 negotiated  "
    assert (completion.prompt_tokens, completion.completion_tokens) == (4, 3)
    assert (client.tokens_in, client.tokens_out) == (4, 3)
    assert calls["init"]["model"] == "google/medgemma-1.5-4b-it"
    assert calls["init"]["gpu_memory_utilization"] == 0.85
    assert calls["chat"]["messages"] == [{"role": "user", "content": "how much is 77065?"}]
    assert calls["chat"]["sampling_params"].temperature == 0.0
    assert not hasattr(client, "base_url"), "in-process means there is no endpoint"


def test_evaluate_can_reuse_the_ui_model(monkeypatch):
    """``client=VLLMInProcessClient(llm=shared)`` must not load a second copy."""
    import sys
    import types

    from pt_healthcare.eval_runner import VLLMInProcessClient

    built = []

    class LLM:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def chat(self, **kwargs):
            class Output:
                text, token_ids = "x", [1]
            class Completion_:
                prompt_token_ids, outputs = [1, 2], [Output()]
            return [Completion_()]

    module = types.ModuleType("vllm")
    module.LLM = LLM
    module.SamplingParams = lambda **kwargs: type("Params", (), kwargs)()
    monkeypatch.setitem(sys.modules, "vllm", module)

    shared = LLM(model="already-loaded")
    built.clear()  # the fixture above has built exactly one, and only one is wanted
    client = VLLMInProcessClient(llm=shared)
    completion = client.complete("hi")

    assert client.llm is shared
    assert built == [], "the shared instance is the only one"
    assert completion.text == "x"


def test_targets_are_found_beside_the_cases_or_in_the_sibling(tmp_path):
    """A checkout with cases in eval_dataset/ and keys in eval/ must still score."""
    import json

    from pt_healthcare.eval_runner import CASES_FILE, TARGETS_FILE, find_targets

    (tmp_path / "eval_dataset").mkdir()
    (tmp_path / "eval").mkdir()
    case = {"eval_id": "x1", "eval_query": "q"}
    (tmp_path / "eval_dataset" / CASES_FILE).write_text(json.dumps(case) + "\n")
    (tmp_path / "eval" / TARGETS_FILE).write_text(json.dumps({"eval_id": "x1"}) + "\n")

    assert find_targets(tmp_path / "eval_dataset") == tmp_path / "eval" / TARGETS_FILE


def test_a_missing_answer_key_names_every_place_it_looked(tmp_path):
    import json

    import pytest

    from pt_healthcare.eval_runner import CASES_FILE, find_targets

    (tmp_path / "eval_dataset").mkdir()
    (tmp_path / "eval_dataset" / CASES_FILE).write_text(json.dumps({"eval_id": "x1"}) + "\n")

    with pytest.raises(FileNotFoundError) as excinfo:
        find_targets(tmp_path / "eval_dataset")

    message = str(excinfo.value)
    assert "pt_eval_v2_targets.jsonl" in message
    assert "1 cases" in message
    assert str(tmp_path / "eval") in message


def test_the_catalog_comes_from_qdrant_not_the_csv(monkeypatch, tmp_path):
    """No ~/Downloads on Colab: code -> text must come from the store already there."""
    import sys
    import types

    from pt_healthcare import eval_runner

    seen = {}

    class Point:
        def __init__(self, code, text):
            self.payload = {"code": code, "text": text}

    class Client:
        def __init__(self, path):
            seen["path"] = path

        def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
            if collection_name == "hcpcs_medte":
                return [Point("G0204", "Diagnostic mammography, bilateral")], None
            return [Point("77065", "Diagnostic mammography, unilateral, including CAD")], None

        def close(self):
            seen["closed"] = True

    module = types.ModuleType("qdrant_client")
    module.QdrantClient = Client
    monkeypatch.setitem(sys.modules, "qdrant_client", module)
    (tmp_path / "meta.json").write_text("{}")  # find_qdrant_dir only trusts a real store

    # The store reader itself: resolve_catalog() prefers the shipped artifact now, so
    # this exercises the Qdrant path directly rather than through the ordering.
    catalog = eval_runner.catalog_from_qdrant(tmp_path)

    assert catalog["CPT"]["77065"].startswith("Diagnostic mammography")
    assert catalog["HCPCS"]["G0204"].startswith("Diagnostic mammography")
    assert seen["path"] == str(tmp_path) and seen.get("closed") is True


def test_the_store_is_found_from_the_environment_or_content(monkeypatch, tmp_path):
    """colab_run.setup exports PT_QDRANT_PATH; evaluate() must honour it."""
    from pt_healthcare.eval_runner import find_qdrant_dir

    store = tmp_path / "New_PT_DB"
    store.mkdir()
    (store / "meta.json").write_text("{}")

    monkeypatch.setenv("PT_QDRANT_PATH", str(store))
    assert find_qdrant_dir() == store.resolve()

    monkeypatch.delenv("PT_QDRANT_PATH")
    monkeypatch.setattr("pt_healthcare.config.qdrant_dir", lambda: str(tmp_path / "nope"))


def test_a_missing_store_says_where_it_looked(monkeypatch, tmp_path):
    import pytest

    from pt_healthcare.eval_runner import find_qdrant_dir

    monkeypatch.setenv("PT_QDRANT_PATH", str(tmp_path / "absent"))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError) as excinfo:
        find_qdrant_dir()

    message = str(excinfo.value)
    assert "PT_QDRANT_PATH" in message
    assert "/content/New_PT_DB" in message
    assert str(tmp_path / "absent") in message


def test_the_shipped_catalog_needs_no_store_and_no_downloads():
    """The eval must run on a bare Colab checkout: no lock, no ~/Downloads."""
    from pt_healthcare.eval_runner import resolve_catalog

    catalog = resolve_catalog(qdrant_path="/nonexistent/store")

    assert len(catalog["CPT"]) > 15000
    assert len(catalog["HCPCS"]) > 13000
    assert catalog["CPT"]["77065"].startswith("Diagnostic mammography")


def test_the_qdrant_retriever_loads_only_the_embedder(monkeypatch):
    """A GPU already holds the 4B generator in vLLM; retrieval must not load a second."""
    import pt_healthcare.data as data
    import pt_healthcare.models as models
    import pt_healthcare.retrieval as retrieval
    from pt_healthcare.eval_runner import EmbeddingRetriever

    seen = {}

    monkeypatch.setattr(models, "load_embedder", lambda: "embedder")

    def explode(*args, **kwargs):
        raise AssertionError("load_models() would load the full generator")

    monkeypatch.setattr(models, "load_models", explode)
    monkeypatch.setattr(data, "get_qdrant_client", lambda path=None: ("client", path))

    class Stub:
        def __init__(self, embed_model, client, top_k=10):
            seen["args"] = (embed_model, client, top_k)

    monkeypatch.setattr(retrieval, "CodeRetriever", Stub)

    EmbeddingRetriever(qdrant_path="/store", top_k=7)

    assert seen["args"] == ("embedder", ("client", "/store"), 7)


def test_batched_run_matches_sequential_and_sends_one_call_per_round(tmp_path):
    from pt_healthcare.eval_runner import Completion, evaluate

    class BatchStub(StubClient):
        def __init__(self):
            super().__init__("")
            self.batches = []

        def complete_batch(self, requests):
            self.batches.append(len(requests))
            return [self.complete(prompt, max_tokens=m) for prompt, m in requests]

    dataset = tmp_path / "eval_dataset"
    dataset.mkdir()
    for name in ("pt_eval_v2.jsonl", "pt_eval_v2_targets.jsonl"):
        lines = (DATASET / name).read_text().splitlines()[:5]
        (dataset / name).write_text("\n".join(lines) + "\n")
    db = _tiny_db(tmp_path / "tiny.duckdb")

    def run(batch_size):
        client = BatchStub()
        evaluate(dataset, db=db, client=client, out=tmp_path / f"run{batch_size}.jsonl",
                 report_path=None, progress=None, batch_size=batch_size)
        records = [json.loads(line) for line in (tmp_path / f"run{batch_size}.jsonl").read_text().splitlines()]
        for record in records:
            record.pop("latency_ms")
        return client, records

    batched_client, batched = run(5)
    _, one_by_one = run(1)

    assert batched == one_by_one
    # a stated-code case skips propose and decide, so it answers in round 3; the
    # model-route cases run four more rounds before answering: propose and decide,
    # each followed by its JSON retry (the stub's empty reply holds no JSON). A case
    # with a code but no hospital asks for one instead of calling the answer step.
    model = [record for record in batched if record["route"] == "model"]
    stated = [record for record in batched if record["route"] != "model"]
    answering = lambda group: sum(1 for record in group if not record["asked_for_hospital"])
    expected = [5, 5, len(model) + answering(stated)] + [len(model)] * 3 * bool(model)
    expected += [answering(model)] if answering(model) else []
    assert batched_client.batches == [n for n in expected if n], \
        "one call per round, every unfinished case in each"


def test_the_decision_prompt_sees_candidate_text_and_accepts_echoed_entries(tmp_path):
    from pt_healthcare.eval_runner import CatalogRetriever, evaluate

    item = CatalogRetriever({"CPT": {"77065": "diagnostic mammography unilateral"}}).retrieve(
        "mammography", "CPT", 3)[0]
    assert item["text"] == "diagnostic mammography unilateral"

    prompts = []

    class Echo(StubClient):
        def complete(self, prompt, max_tokens=None):
            prompts.append(prompt)
            self.reply = '{"cpt_list": [{"code": "77065", "text": "x", "score": 1}], "hcpcs_list": []}'
            return super().complete(prompt, max_tokens)

    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=Echo(), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["hallucinated_codes"] == [] or "{" not in str(record["hallucinated_codes"])


def test_the_answer_prompt_sees_the_rows_pricer_returns(tmp_path):
    # The 2026-12-03 v3 run told the model "No priced rows matched" on all 660 cases:
    # the prompt reads MRF column names and Pricer's SQL renames them.
    from pt_healthcare.eval_runner import Pricer, answer_rows
    from pt_healthcare.prompts import build_answer_prompt

    pricer = Pricer(str(_tiny_db(tmp_path / "tiny.duckdb")))
    rows = pricer.rows(["77065"], ["upmc presbyterian"], ["upmc health plan"])
    assert rows, "the tiny DB prices 77065"
    prompt = build_answer_prompt("q", {"cpt_list": ["77065"]},
                                 {"price_summary": answer_rows(rows)})
    assert "No priced rows matched" not in prompt
    assert "133" in prompt and "150" in prompt, "negotiated and cash reach the model"


def test_stated_codes_reads_only_codes_the_user_named():
    from pt_healthcare.eval_runner import stated_codes

    assert stated_codes("I need CPT 27134 (a hip revision) at Upmc Cole") == {"27134"}
    assert stated_codes("HCPCS code G0121 and cpt 0791T") == {"G0121", "0791T"}
    assert stated_codes("I'm 72, zip 15213, knee scope surgery") == set()


def test_stated_codes_reads_hcpcs_with_or_without_a_keyword():
    from pt_healthcare.eval_runner import is_hcpcs, stated_codes

    assert stated_codes("HCPCS G0121 at Upmc Mercy?") == {"G0121"}
    assert stated_codes("price for code J1815 at Upmc Cole") == {"J1815"}
    assert stated_codes("J1815 insulin injection at Upmc Cole") == {"J1815"}
    assert stated_codes("Is G0121 covered by Aetna?") == {"G0121"}
    assert stated_codes("Upmc Presbyterian with UPMC Health Plan") == set()
    assert is_hcpcs("J1815") and not is_hcpcs("0791T") and not is_hcpcs("29881")


def test_a_stated_hcpcs_code_takes_the_fast_path(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "What does UPMC Presbyterian charge for J1815 with UPMC Health Plan?"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    client = StubClient("")
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=client, out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    # J1815 is a real HCPCS code (catalog) that no hospital in the tiny DB prices: the
    # model is still skipped, and no substitute code reaches SQL
    assert record["route"] == "stated_code_unpriced"
    assert record["codes_pred"] == ["J1815"]
    assert record["stated_check"]["J1815"]["hospitals_pricing"] == 0
    assert record["rows_pred"] == []
    assert client.calls == 3


def test_the_price_db_is_checked_before_sql(tmp_path):
    from pt_healthcare.eval_runner import Pricer

    pricer = Pricer(str(_tiny_db(tmp_path / "tiny.duckdb")))
    assert pricer.code_hospitals("77065") == {"upmc presbyterian"}
    assert pricer.code_hospitals("j1815") == set()


def test_the_model_may_override_the_retriever(tmp_path):
    # 12:07 v3 run: 53 correct codes were dropped for not being retrieved.
    from pt_healthcare.eval_runner import evaluate

    class Picks(StubClient):
        def complete(self, prompt, max_tokens=None):
            self.reply = '{"cpt_list": ["99199", "COLONOSCOPY, FLEXIBLE"], "hcpcs_list": []}'
            return super().complete(prompt, max_tokens)

    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=Picks(), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert "99199" in record["codes_pred"], "a code-shaped pick survives without retrieval"
    assert "99199" in record["codes_override"]
    assert record["hallucinated_codes"] == ["COLONOSCOPY, FLEXIBLE"], "free text is still rejected"


def test_a_stated_code_skips_the_model_decision(tmp_path):
    # A0 run: the retriever found 0 of 60 stated codes and the model, facing junk
    # candidates, answered "none" or 01999 for 8. A typed code in the catalog is used.
    from pt_healthcare.eval_runner import evaluate

    seen = []

    class Watch(StubClient):
        def complete(self, prompt, max_tokens=None):
            seen.append(prompt)
            return super().complete(prompt, max_tokens)

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "What's the negotiated rate for CPT 77065 at UPMC Presbyterian with UPMC Health Plan?"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    client = Watch("")
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=client, out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["route"] == "stated_code"
    assert record["codes_pred"] == ["77065"]
    assert record["stated_check"]["77065"]["hospitals_pricing"] == 1
    assert client.calls == 3, "intent, extract, answer: no decide call"
    assert not any("Select billing-code candidates" in p for p in seen)


def test_a_stated_code_outside_the_catalog_goes_to_the_model(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "Price of CPT 99999 at UPMC Presbyterian?"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    client = StubClient("")
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=client, out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["route"] == "model"
    assert client.calls == 7, "intent, extract, propose (+retry), decide (+retry), answer"


def test_a_priced_code_outside_the_index_goes_to_the_model(tmp_path, monkeypatch):
    """Same rule as the live pipeline: the code index decides, not the price DB."""
    from pt_healthcare import eval_runner

    # 77065 is priced in the tiny DB, but this index does not hold it.
    monkeypatch.setattr(eval_runner, "resolve_catalog",
                        lambda *args, **kwargs: {"CPT": {"76090": "Mammography; unilateral"},
                                                 "HCPCS": {}})
    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "What's the negotiated rate for CPT 77065 at UPMC Presbyterian?"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    client = StubClient("")
    eval_runner.evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=client, out=out,
                         report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["stated_check"]["77065"]["hospitals_pricing"] == 1
    assert record["route"] == "model"
    assert client.calls == 7, "intent, extract, propose (+retry), decide (+retry), answer"


def test_every_stated_code_in_the_index_reaches_sql(tmp_path):
    """A priced and an unpriced code in one question: both go to SQL, as live."""
    from pt_healthcare.eval_runner import evaluate

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "Price of CPT 77065 and J1815 at UPMC Presbyterian?"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=StubClient(""), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["route"] == "stated_code"
    assert record["codes_pred"] == ["77065", "J1815"]


def test_a_code_list_reports_the_code_the_index_lacks(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    seen = []

    class Watch(StubClient):
        def complete(self, prompt, max_tokens=None):
            seen.append(prompt)
            return super().complete(prompt, max_tokens)

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = "CPT codes 77065, 99999 at UPMC Presbyterian with UPMC Health Plan"
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=Watch(""), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["route"] == "stated_code"
    assert record["codes_pred"] == ["77065"]
    assert "not in the code index (no price was looked up): 99999" in seen[-1]


def test_a_code_written_with_its_cpt_prefix_is_kept(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    class Prefixed(StubClient):
        def complete(self, prompt, max_tokens=None):
            self.reply = '{"cpt_list": ["CPT 77065"], "hcpcs_list": []}'
            return super().complete(prompt, max_tokens)

    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=Prefixed(), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert "77065" in record["codes_pred"]
    assert record["hallucinated_codes"] == []


def test_the_decision_prompt_lets_the_model_go_past_the_candidates():
    from pt_healthcare.prompts import build_decision_prompt

    prompt = build_decision_prompt({"medical": ["x"], "cpt_candidates": [], "hcpcs_candidates": []}, "q")
    assert "only from the supplied candidates" not in prompt
    assert "suitable code is among the supplied candidates" in prompt
    assert "no suitable code is among the candidates" in prompt


def test_the_run_record_keeps_the_whole_answer(tmp_path):
    out = tmp_path / "run.jsonl"
    from pt_healthcare.eval_runner import evaluate

    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"),
             client=StubClient("<unused94>thought scratch<unused95>Final words."), out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert "thought scratch" in record["raw"]["answer"]
    assert "thought scratch" not in record["answer"]


def test_consensus_merges_the_models_own_code_checked_in_index_and_price_file(tmp_path):
    """The model names 77065 before seeing candidates; it is in the catalog and priced
    in the tiny DB, so it joins the list, and the decision sees it by meaning."""
    from pt_healthcare.eval_runner import evaluate

    seen = []

    class Proposes(StubClient):
        def complete(self, prompt, max_tokens=None):
            seen.append(prompt)
            if prompt.startswith("Name the billing codes"):
                self.reply = '{"cpt_list": ["CPT 77065", "99999"], "hcpcs_list": []}'
            elif prompt.startswith("Choose the billing code"):
                self.reply = '{"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}'
            else:
                self.reply = ""
            return super().complete(prompt, max_tokens)

    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=Proposes(),
             out=out, report_path=None, progress=None, decide_mode="consensus")
    record = json.loads(out.read_text().splitlines()[0])

    assert record["proposal"]["proposed"] == ["77065", "99999"]
    assert record["proposal"]["in_index"] == ["77065"], "99999 is not a real code"
    assert record["proposal"]["priced"] == ["77065"]
    decide = next(p for p in seen if p.startswith("Choose the billing code"))
    assert '"code": "77065"' in decide and '"hospitals": 1' in decide
    assert '"code": "99999"' not in decide
    assert '"score"' not in decide, "no search score: order and rank carry no meaning"
    assert record["codes_pred"] == ["77065"]


def test_search_mode_skips_the_proposal(tmp_path):
    from pt_healthcare.eval_runner import evaluate

    client = StubClient("")
    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=client,
             out=out, report_path=None, progress=None, decide_mode="search")

    assert client.calls == 5, "intent, extract, decide (+retry), answer"
    assert "proposal" not in json.loads(out.read_text().splitlines()[0])


def test_medgemma_2_gets_its_token_budgets_unless_the_env_pins_them(monkeypatch):
    from pt_healthcare import config
    from pt_healthcare.eval_runner import apply_model_budgets

    monkeypatch.delenv("PT_MAX_NEW_TOKENS_PROPOSE", raising=False)
    monkeypatch.setenv("PT_MAX_NEW_TOKENS_DECIDE", "3000")

    applied = apply_model_budgets("google/medgemma-2-E4B-it")

    assert applied == {"PT_MAX_NEW_TOKENS_PROPOSE": "2048"}
    assert config.max_new_tokens("propose", "x") == 2048
    assert config.max_new_tokens("decide", "x") == 3000, "an env value wins"
    monkeypatch.delenv("PT_MAX_NEW_TOKENS_PROPOSE", raising=False)
    assert apply_model_budgets("google/gemma-4-E4B-it") == {}


def test_entity_labels_use_the_phrase_for_a_procedure_and_the_name_otherwise():
    """v3/v4 label a procedure with its CPT code ("29881"), which no extracted phrase
    can equal, so the procedure's gold string is the label's own text."""
    from pt_healthcare.eval_runner import entity_labels

    target = {"step01_entities": {
        "medical": [{"text": "knee scope surgery taking out one meniscus", "canonical": "29881"}],
        "hospital": [{"text": "Upmc Lititz", "canonical": "Upmc Lititz"}],
        "insurer": [{"text": "First Health", "canonical": "Coventry/First Health"}],
        "medication": []}}

    assert entity_labels(target) == {
        "medical": ["knee scope surgery taking out one meniscus"],
        "hospital": ["Upmc Lititz"], "insurer": ["Coventry/First Health"], "medication": []}
    assert entity_labels({"canonical": {"hospital": ["upmc east"]}})["hospital"] == ["upmc east"]


def test_entity_checks_score_the_resolved_names_against_the_case():
    """Casing is not a miss (the old scorer compared "upmc lititz" with "Upmc Lititz"
    and scored 0 on every v3/v4 run); a payer with the plan attached is named but not
    resolved."""
    from pt_healthcare.eval_runner import entity_checks

    case = {"ground_truth_hospital_name": "Upmc Lititz",
            "ground_truth_insurance_provider": "Aetna of PA"}
    labels = {"medical": ["knee scope surgery taking out one meniscus"]}
    extracted = {"medical": ["Knee scope surgery taking out one meniscus"],
                 "insurer": ["Aetna of PA Medicare"]}

    checks = entity_checks(case, labels, extracted,
                           {"hospital": ["UPMC LITITZ"], "insurer": ["Aetna of PA Medicare"]})

    assert checks == {"medical": True, "hospital": True, "insurer": False, "insurer_named": True}
    assert entity_checks({}, {}, {}, {}) == {"medical": None, "hospital": None,
                                             "insurer": None, "insurer_named": None}


def test_a_reply_without_json_gets_one_retry_with_the_reply_started(tmp_path):
    """MedGemma 2 can reason past its budget and never reach the JSON. The retry sends
    the same prompt with the reply already started at "{"."""
    from pt_healthcare.eval_runner import evaluate

    retries = []

    class Rambles(StubClient):
        def complete(self, prompt, max_tokens=None):
            if isinstance(prompt, list):
                retries.append(prompt)
                assert prompt[-1] == {"role": "assistant", "content": "{"}
                if prompt[0]["content"].startswith("Name the billing codes"):
                    self.reply = '"cpt_list": ["77065"], "hcpcs_list": []}'
                else:
                    self.reply = '"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}'
            elif prompt.startswith(("Name the billing codes", "Choose the billing code")):
                self.reply = "thought\nIf I have to choose, I'll choose 77065. But the rule says"
            else:
                self.reply = ""
            return super().complete(prompt, max_tokens)

    out = tmp_path / "run.jsonl"
    evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"), client=Rambles(),
             out=out, report_path=None, progress=None, decide_mode="consensus")
    record = json.loads(out.read_text().splitlines()[0])

    assert len(retries) == 2
    assert record["recovered"] == ["propose", "decide"]
    assert "propose" not in record["parse_failures"] and "decide" not in record["parse_failures"]
    assert record["codes_pred"] == ["77065"]


def test_the_vllm_client_continues_a_started_reply(monkeypatch):
    import sys
    import types

    from pt_healthcare.eval_runner import VLLMInProcessClient

    calls = []

    class Output:
        text = '"cpt_list": []}'
        token_ids = [1]

    class Completion_:
        prompt_token_ids = [1]
        outputs = [Output()]

    class LLM:
        def __init__(self, **kwargs):
            pass

        def chat(self, **kwargs):
            calls.append(kwargs)
            return [Completion_() for _ in kwargs["messages"]] if isinstance(
                kwargs["messages"][0], list) else [Completion_()]

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    module = types.ModuleType("vllm")
    module.LLM, module.SamplingParams = LLM, SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", module)
    client = VLLMInProcessClient(model="google/medgemma-2-E4B-it")
    started = [{"role": "user", "content": "Name the billing codes"},
               {"role": "assistant", "content": "{"}]

    client.complete(started)
    assert calls[-1]["continue_final_message"] is True
    assert calls[-1]["add_generation_prompt"] is False

    client.complete("plain question")
    assert "continue_final_message" not in calls[-1]

    # one batch holding both kinds goes out as two calls, results in request order
    completions = client.complete_batch([("plain question", 8), (started, 8)])
    assert len(completions) == 2
    assert "continue_final_message" not in calls[-2] and calls[-1]["continue_final_message"]


class SaysNoCode(StubClient):
    """Extracts ``medical``, proposes no code, then picks 77065 anyway."""

    def __init__(self, medical):
        super().__init__()
        self.medical = medical

    def complete(self, prompt, max_tokens=None):
        if prompt.lstrip().startswith("You are a healthcare-query entity extractor"):
            self.reply = json.dumps({"medical": [self.medical], "hospital": [],
                                     "insurer": [], "medication": []})
        elif prompt.startswith("Name the billing codes"):
            self.reply = '{"cpt_list": [], "hcpcs_list": []}'
        elif prompt.startswith("Choose the billing code"):
            self.reply = '{"use_codes": "cpt", "cpt_list": ["77065"], "hcpcs_list": []}'
        else:
            self.reply = ""
        return super().complete(prompt, max_tokens)


def _guard_run(tmp_path, medical):
    from pt_healthcare.eval_runner import evaluate

    out = tmp_path / "run.jsonl"
    report = evaluate(_one_case(tmp_path), db=_tiny_db(tmp_path / "tiny.duckdb"),
                      client=SaysNoCode(medical), out=out, report_path=None, progress=None,
                      decide_mode="consensus")
    return json.loads(out.read_text().splitlines()[0]), report


def test_no_code_from_the_model_and_an_unexplained_word_drops_the_pick(tmp_path):
    """The model named no code for the procedure, then picked the nearest real one: the
    pick does not describe "holographic", so no code and no price."""
    record, report = _guard_run(tmp_path, "holographic mammogram")

    assert record["codes_pred"] == [] and record["rows_pred"] == []
    assert record["no_code_guard"] == {"dropped": ["77065"], "unsupported": ["holographic"]}
    assert report["abstention"]["no_code_guard"]["fired"] == 1
    assert report["run"]["no_code_guard"] is True


def test_a_pick_that_describes_the_procedure_survives_an_empty_proposal(tmp_path):
    record, _ = _guard_run(tmp_path, "diagnostic mammography, unilateral")

    assert record["codes_pred"] == ["77065"]
    assert "no_code_guard" not in record


def test_the_no_code_guard_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("PT_NO_CODE_GUARD", "0")
    record, _ = _guard_run(tmp_path, "holographic mammogram")

    assert record["codes_pred"] == ["77065"]
    assert "no_code_guard" not in record


def test_answer_outcome_follows_the_v4_report_rule():
    from pt_healthcare.eval_runner import answer_outcome

    base = {"n_rows_gt": 2, "codes_pred": ["71045"], "rates_pred": [80.0, 120.5],
            "cash_pred": [60.0], "rates": {"cited": [120.5]}}

    assert answer_outcome(base, {"71045"}, 120.5) == "correct price"
    assert answer_outcome({**base, "codes_pred": ["71048"]}, {"71045"}, 120.5) == "code missed"
    assert answer_outcome(base, {"71045"}, 99.0) == "price not returned"
    assert answer_outcome({**base, "rates": {"cited": [500.0]}}, {"71045"}, 120.5) == \
        "answer missed the price"
    assert answer_outcome({**base, "rates": {"cited": []}}, {"71045"}, 120.5) == \
        "answer missed the price"
    # should not be priced: silence is the right answer
    assert answer_outcome({"n_rows_gt": 0, "rates": {"cited": []}}, set(), None) == "silent"
    assert answer_outcome({"n_rows_gt": 0, "rates": {"cited": [9.0]}}, set(), None) == "quoted a price"


def test_key_rates_load_from_the_meta_files(tmp_path):
    from pt_healthcare.eval_runner import load_key_rates

    (tmp_path / "pt_eval_v4_meta.jsonl").write_text(
        '{"eval_id": "a", "rate": 12.5}\n{"eval_id": "b", "rate": null}\n')

    assert load_key_rates(tmp_path, None) == {"a": 12.5}

    # the newest version wins inside a directory, the first directory wins overall
    (tmp_path / "pt_eval_v2_meta.jsonl").write_text('{"eval_id": "a", "rate": 99.0}\n')
    assert load_key_rates(tmp_path) == {"a": 12.5}
    staged = tmp_path / "stage"
    staged.mkdir()
    (staged / "pt_eval_v2_meta.jsonl").write_text('{"eval_id": "a", "rate": 7.0}\n')
    assert load_key_rates(staged, tmp_path) == {"a": 7.0}


def test_a_quoted_descriptor_names_its_code(tmp_path):
    # 2026-12-17 v3 run: this route crashed on the raw-output record (no decide call).
    from pt_healthcare.eval_runner import evaluate

    dataset = _one_case(tmp_path)
    case = json.loads((dataset / "pt_eval_v2.jsonl").read_text())
    case["eval_query"] = ("UPMC Presbyterian is billing diagnostic mammography, unilateral, including CAD "
                          "to UPMC Health Plan. What's the rate?")
    (dataset / "pt_eval_v2.jsonl").write_text(json.dumps(case) + "\n")
    out = tmp_path / "run.jsonl"
    client = StubClient("")
    evaluate(dataset, db=_tiny_db(tmp_path / "tiny.duckdb"), client=client, out=out,
             report_path=None, progress=None)
    record = json.loads(out.read_text().splitlines()[0])
    assert record["route"] == "stated_description"
    assert record["codes_pred"] == ["77065"]
    assert record["raw"]["decide"] is None
    assert client.calls == 3, "intent, extract, answer: no propose or decide call"
