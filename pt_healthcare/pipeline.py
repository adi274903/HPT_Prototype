"""End-to-end orchestration (notebook cell 21).

The 7-step workflow:

    1. Categorize / extract entities
    2. Retrieve CPT candidates
    3. Retrieve HCPCS candidates
    4. Let the decision model choose candidate codes
    5. Validate selected codes against the retrieved candidates
    6. Filter the UPMC MRF data
    7. Generate the final response

The notebook used IPython's ``display``; here that is a pluggable hook so the
same pipeline works in a notebook, a CLI or a test.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd

from . import code_support, config, mrf_codes, router
from .parsing import parse_json_output, split_reasoning
from .pricing import sql_answer
from .utils import clean_list
from .vocabulary import (
    ASK_FOR_HOSPITAL,
    column_vocabulary,
    drop_placeholders,
    fill_hospitals_from_question,
    fill_insurers_from_question,
    move_payers_out_of_hospitals,
    resolve_to_vocabulary,
)

# A display hook receives a DataFrame and returns nothing.
DisplayHook = Callable[[pd.DataFrame], None]


def _default_display(df: pd.DataFrame) -> None:
    print(df.head(10).to_string())


def _no_candidates() -> pd.DataFrame:
    return pd.DataFrame(columns=["rank", "score", "code", "text"])


class HealthcarePricingPipeline:
    """Wire a retriever, an LLM engine and an MRF DataFrame into one pipeline."""

    def __init__(
        self,
        retriever: Any,
        engine: Any,
        mrf_data: pd.DataFrame,
        top_k: Optional[int] = None,
        printer: Callable[[str], None] = print,
        display_fn: Optional[DisplayHook] = None,
        candidates: Optional[str] = None,
        decide_mode: Optional[str] = None,
    ) -> None:
        self.retriever = retriever
        self.engine = engine
        self.mrf_data = mrf_data
        self.top_k = config.top_k() if top_k is None else top_k
        self.printer = printer
        self.display_fn = display_fn or _default_display
        # "priced": code candidates are narrowed to codes the MRF prices, so the
        # decision model never sees a lookalike no hospital bills (config.candidates_mode).
        self.candidates = candidates or config.candidates_mode()
        self._priced: Optional[Dict[str, Dict[str, Any]]] = None
        # "consensus": the model names its own codes before seeing the candidates;
        # they are checked in the index and the MRF and merged in (config.decide_mode).
        self.decide_mode = decide_mode or config.decide_mode()

        # Distinct hospitals/payers from the MRF, computed on first use and then
        # reused: they are injected into the categorizer prompt as a closed
        # vocabulary.
        self._hospitals: Optional[List[str]] = None
        self._payers: Optional[List[str]] = None

    # ------------------------------------------------------------------
    def hospital_names(self) -> List[str]:
        """Distinct hospital names in the MRF (cached)."""
        if self._hospitals is None:
            self._hospitals = column_vocabulary(self.mrf_data, "hospital_name")
        return self._hospitals

    def payer_names(self) -> List[str]:
        """Distinct payer names in the MRF (cached)."""
        if self._payers is None:
            self._payers = column_vocabulary(self.mrf_data, "payer_name")
        return self._payers

    # ------------------------------------------------------------------
    def priced_codes(self) -> Dict[str, Dict[str, Any]]:
        """``{code: {n_hospitals, mrf_description, has_professional}}`` (cached)."""
        if self._priced is None:
            self._priced = mrf_codes.from_frame(self.mrf_data)
        return self._priced

    def _retrieval_k(self) -> int:
        return self.top_k * config.candidate_depth() if self.candidates == "priced" else self.top_k

    def _narrow(self, frame: pd.DataFrame) -> tuple:
        """Keep the first ``top_k`` candidates the MRF prices; returns (frame, dropped).

        Each kept candidate carries how many hospitals price it and how the hospitals
        describe it (mrf_codes.candidate_fields), so a code billed at 2 hospitals as "IOMPONENT CANNOT
        INACTIVATE" does not read like one billed at 28 as "COMPREHENSIVE METABOLIC
        PANEL" (80054 vs 80053, identical in the index).
        """
        if self.candidates != "priced" or frame is None or frame.empty or "code" not in frame:
            return frame, 0

        priced = self.priced_codes()
        codes = frame["code"].astype(str).str.strip().str.upper()
        keep = frame[codes.isin(priced)].head(self.top_k).copy()
        dropped = int((~codes.isin(priced)).sum())

        if not keep.empty:
            fields = [mrf_codes.candidate_fields(priced[str(code).strip().upper()])
                      for code in keep["code"]]
            for name in ("hospitals", "billed_as", "professional_fee"):
                keep[name] = [f.get(name) for f in fields]
            keep["rank"] = range(1, len(keep) + 1)

        return keep.reset_index(drop=True), dropped

    # ------------------------------------------------------------------
    def _billing_vocabulary(self):
        """Every word of the code index and the price file's billing descriptions,
        or None without the shipped index export (eval_dataset/code_catalog.json.gz)."""
        if getattr(self, "_vocabulary", None) is None:
            from .eval_runner import catalog_from_dataset

            catalog = catalog_from_dataset()
            if not catalog:
                return None
            texts = [text for family_codes in catalog.values() for text in family_codes.values()]
            texts += [info.get("mrf_description") or "" for info in self.priced_codes().values()]
            self._vocabulary = code_support.vocabulary(texts)
        return self._vocabulary

    def _catalog(self):
        """The shipped index export (eval_dataset/code_catalog.json.gz), or None."""
        if getattr(self, "_catalog_cache", None) is None:
            from .eval_runner import catalog_from_dataset

            self._catalog_cache = catalog_from_dataset() or {}
        return self._catalog_cache or None

    def _billing_documents(self):
        """The word set of each index descriptor and billing description, or None."""
        if getattr(self, "_documents", None) is None:
            catalog = self._catalog()
            if not catalog:
                return None
            texts = [text for family_codes in catalog.values() for text in family_codes.values()]
            texts += [info.get("mrf_description") or "" for info in self.priced_codes().values()]
            self._documents = [set(re.findall(r"[a-z0-9]+", str(text).lower())) for text in texts if text]
        return self._documents

    def _quoted_descriptor_codes(self, user_query: str) -> Dict[str, str]:
        """Priced codes whose index descriptor the question quotes (mrf_codes)."""
        catalog = self._catalog()
        if not catalog:
            return {}
        if getattr(self, "_descriptors", None) is None:
            self._descriptors = mrf_codes.descriptor_index(catalog)
        return mrf_codes.quoted_descriptor_codes(user_query, self._descriptors, self.priced_codes())

    # ------------------------------------------------------------------
    def _index_texts(self, codes, known=None):
        """``{code: index descriptor}``, from ``known`` first, then the index."""
        known = known or {}
        text = {code: known[code] for code in codes if code in known}
        missing = [code for code in codes if code not in text]
        if not missing:
            return text
        cpt_found, hcpcs_found, _, _ = self._lookup_stated(missing)
        for frame in (cpt_found, hcpcs_found):
            for record in frame.to_dict(orient="records"):
                text[str(record["code"]).upper()] = str(record.get("text") or "")
        return text

    # ------------------------------------------------------------------
    def _consensus(self, categorized, user_query, cpt_candidates, hcpcs_candidates, log):
        """Merge the model's own codes into the candidates (see mrf_codes.merge_candidates).

        Returns the merged (cpt, hcpcs) frames, whether they were merged, and the parsed
        proposal; the inputs unchanged when the engine or retriever cannot do it (a test
        double, an engine without ``propose``).
        """
        if not hasattr(self.engine, "propose"):
            return cpt_candidates, hcpcs_candidates, False, {}

        raw = self.engine.propose(categorized.get("medical") or [user_query], user_query)
        try:
            named = parse_json_output(raw)
        except (ValueError, TypeError):
            named = {}
        proposed = [mrf_codes.normalize(str(value).upper().replace("CPT", "").replace("HCPCS", ""))
                    for value in [*(named.get("cpt_list") or []), *(named.get("hcpcs_list") or [])]]
        proposed = [code for code in dict.fromkeys(proposed) if code]

        searched = [*cpt_candidates.to_dict(orient="records"),
                    *hcpcs_candidates.to_dict(orient="records")]
        known = {str(item.get("code", "")).upper(): str(item.get("text", "")) for item in searched}
        index_text = {code: known[code] for code in proposed if code in known}
        missing = [code for code in proposed if code not in index_text]
        if missing:
            cpt_found, hcpcs_found, _, _ = self._lookup_stated(missing)
            for frame in (cpt_found, hcpcs_found):
                for record in frame.to_dict(orient="records"):
                    index_text[str(record["code"]).upper()] = str(record.get("text") or "")

        anchors = [*proposed, *[str(item.get("code", "")).upper() for item in searched[:5]]]
        siblings = mrf_codes.family_siblings(
            anchors, lambda codes: self._index_texts(codes, known), self.priced_codes())
        merged = mrf_codes.merge_candidates(searched, proposed, self.priced_codes(), index_text,
                                            siblings)
        log(f"Model proposed: {proposed}; in the index: "
            f"{[code for code in proposed if index_text.get(code)]}; agrees with the search: "
            f"{[code for code in proposed if code in known]}")

        columns = ["rank", "score", "code", "text", "source", "hospitals", "billed_as",
                   "professional_fee"]
        cpt, hcpcs = mrf_codes.split_families(merged)
        frames = []
        for items in (cpt, hcpcs):
            frame = pd.DataFrame(items, columns=[c for c in columns if c not in ("rank", "score")])
            frame.insert(0, "score", 0.0)
            frame.insert(0, "rank", range(1, len(frame) + 1))
            frames.append(frame)
        return frames[0], frames[1], True, named

    # ------------------------------------------------------------------
    def _lookup_stated(self, codes: List[str]):
        """Exact-match stated codes in the index, split by family.

        Returns (cpt_found, hcpcs_found, unknown, (cpt_seconds, hcpcs_seconds)).
        The shape of a code decides its family: a letter first is HCPCS Level II,
        anything else (including Category II/III, e.g. 0791T) is CPT.
        """
        found = []
        seconds = []

        for family_codes, lookup in (
            ([c for c in codes if not router.is_hcpcs(c)], self.retriever.lookup_cpt),
            ([c for c in codes if router.is_hcpcs(c)], self.retriever.lookup_hcpcs),
        ):
            t0 = time.perf_counter()
            frame = lookup(family_codes) if family_codes else _no_candidates()
            seconds.append(time.perf_counter() - t0)

            valid = frame[frame["text"].astype(str).str.strip() != ""]
            found.append(valid.reset_index(drop=True))

        known = set(found[0]["code"]) | set(found[1]["code"])
        unknown = [code for code in codes if code not in known]

        return found[0], found[1], unknown, (seconds[0], seconds[1])

    # ------------------------------------------------------------------
    def _speed(self) -> str:
        """Tokens generated and decode rate, for the step that just ran.

        Latency alone cannot tell a slow model from a model that rambled: this says
        which. Empty when the pipe does not report usage (the transformers path).
        """
        pipe = getattr(getattr(self, "engine", None), "pipe", None)
        usage = getattr(pipe, "last_usage", None) or {}
        completion = int(usage.get("completion_tokens") or 0)
        prompt = int(usage.get("prompt_tokens") or 0)
        rate = getattr(pipe, "last_tokens_per_second", None)
        if not completion and not prompt:
            return ""
        parts = [f" | {completion} generated", f"{prompt} prompt"]
        if rate:
            parts.append(f"{rate:.1f} tok/s")
        return " (" + ", ".join(parts) + ")"

    def run(self, user_query: str, verbose: bool = True) -> Dict[str, Any]:
        """Run the full workflow and return a result dictionary."""
        pipeline_start = time.perf_counter()

        def log(message: str) -> None:
            if verbose:
                self.printer(message)

        def show_df(df: pd.DataFrame, label: str, max_rows: int = 5) -> None:
            if not verbose:
                return

            print(f"\n{label}")
            print(f"Rows: {len(df):,}")

            if df is None or df.empty:
                print("No rows returned.")
                return

            columns_to_show = [
                column
                for column in ["rank", "score", "code", "text"]
                if column in df.columns
            ]

            if columns_to_show:
                self.display_fn(df[columns_to_show].head(max_rows))
            else:
                self.display_fn(df.head(max_rows))

        # ---------------------------------------------------------
        # 1. Categorize
        # ---------------------------------------------------------
        log("=" * 80)
        log("STEP 1/7 — Extracting medical, hospital, insurer, and medication entities")
        log(f"User query: {user_query}")

        t0 = time.perf_counter()

        raw_categorization = self.engine.categorize(user_query)

        log("\nRaw categorizer output:")
        log(repr(raw_categorization))

        from .parsing import parse_json_output

        categorized = parse_json_output(raw_categorization)

        categorized.setdefault("medical", [])
        categorized.setdefault("hospital", [])
        categorized.setdefault("insurer", [])
        categorized.setdefault("medication", [])

        log(f"\nCategorization completed in {time.perf_counter() - t0:.2f}s{self._speed()}")
        log(f"Medical terms: {categorized['medical']}")
        log(f"Hospitals: {categorized['hospital']}")
        log(f"Insurers: {categorized['insurer']}")
        log(f"Medications: {categorized['medication']}")

        # ---------------------------------------------------------
        # Stated-code fast path
        # ---------------------------------------------------------
        # A code the user typed ("price of CPT 45378 at UPMC Presby") is checked
        # against the CPT/HCPCS index by exact match. Valid codes go straight to
        # the price lookup: steps 2-4 would only embed "cpt 45378", which carries
        # no meaning for MedTE, and then reject the user's own code when the
        # search missed it. A code the index does not hold (a typo, a retired
        # code) is dropped; if none is valid, the normal path runs.
        typed = router.stated_codes(user_query)
        stated_cpt = stated_hcpcs = _no_candidates()
        unknown: List[str] = []
        lookup_seconds = (0.0, 0.0)

        if typed:
            stated_cpt, stated_hcpcs, unknown, lookup_seconds = self._lookup_stated(typed)

        route = "model" if stated_cpt.empty and stated_hcpcs.empty else "stated_code"

        # No typed code, but the question quotes a code's index descriptor word for
        # word ("revision or replacement, knee joint"): that names the code as surely.
        if route == "model" and not typed:
            quoted = self._quoted_descriptor_codes(user_query)
            if quoted:
                stated_cpt, stated_hcpcs, _, lookup_seconds = self._lookup_stated(sorted(quoted))
                if not (stated_cpt.empty and stated_hcpcs.empty):
                    route = "stated_description"
                    log(f"\nThe question quotes the descriptor of {sorted(quoted)}")

        if typed and route == "model":
            log(f"\nStated codes not in the code index: {unknown} — selecting codes by retrieval")

        if route in ("stated_code", "stated_description"):
            # Same STEP and timing lines as the normal path: the UI parses them.
            log("\n" + "=" * 80)
            log("STEP 2/7 — Checking stated CPT codes in the code index (retrieval skipped)")

            cpt_candidates = stated_cpt

            log(f"CPT retrieval completed in {lookup_seconds[0]:.2f}s")
            show_df(cpt_candidates, "Stated CPT codes found in the index:")

            log("\n" + "=" * 80)
            log("STEP 3/7 — Checking stated HCPCS codes in the code index (retrieval skipped)")

            hcpcs_candidates = stated_hcpcs

            log(f"HCPCS retrieval completed in {lookup_seconds[1]:.2f}s")
            show_df(hcpcs_candidates, "Stated HCPCS codes found in the index:")

            if unknown:
                log(f"Stated codes not in the code index, dropped: {unknown}")

            log("\n" + "=" * 80)
            log("STEP 4/7 — Using the codes stated in the question (decision model skipped)")

            cpt_list = cpt_candidates["code"].tolist()
            hcpcs_list = hcpcs_candidates["code"].tolist()
            output = {
                "use_codes": (
                    "both" if cpt_list and hcpcs_list else "cpt" if cpt_list else "hcpcs"
                ),
                "cpt_list": cpt_list,
                "hcpcs_list": hcpcs_list,
                # The answer step reports every code the user gave, including
                # the ones it could not look up, instead of silently pricing a subset.
                "source": "question",
                "not_in_index": unknown,
            }
            if route == "stated_description":  # named by the descriptor, not typed
                output.pop("source")
                output.pop("not_in_index")

            log("\nDecision completed in 0.00s")
            log("Unvalidated decision:")
            log(str(output))

        else:
            # ---------------------------------------------------------
            # 2. Retrieve CPT
            # ---------------------------------------------------------
            log("\n" + "=" * 80)
            log("STEP 2/7 — Retrieving CPT candidates from Qdrant")

            t0 = time.perf_counter()

            cpt_candidates, dropped = self._narrow(
                self.retriever.retrieve_cpt(categorized, top_k=self._retrieval_k()))

            log(f"CPT retrieval completed in {time.perf_counter() - t0:.2f}s")
            if dropped:
                log(f"Dropped {dropped} CPT candidates the price file does not price")
            show_df(cpt_candidates, "Top CPT candidates:")

            # ---------------------------------------------------------
            # 3. Retrieve HCPCS
            # ---------------------------------------------------------
            log("\n" + "=" * 80)
            log("STEP 3/7 — Retrieving HCPCS candidates from Qdrant")

            t0 = time.perf_counter()

            hcpcs_candidates, dropped = self._narrow(
                self.retriever.retrieve_hcpcs(categorized, top_k=self._retrieval_k()))

            log(f"HCPCS retrieval completed in {time.perf_counter() - t0:.2f}s")
            if dropped:
                log(f"Dropped {dropped} HCPCS candidates the price file does not price")
            show_df(hcpcs_candidates, "Top HCPCS candidates:")

            # ---------------------------------------------------------
            # 4. Code decision
            # ---------------------------------------------------------
            log("\n" + "=" * 80)
            log("STEP 4/7 — Asking decision model to select relevant candidate codes")

            consensus = False
            named: Dict[str, Any] = {}
            if self.decide_mode == "consensus":
                cpt_candidates, hcpcs_candidates, consensus, named = self._consensus(
                    categorized, user_query, cpt_candidates, hcpcs_candidates, log)

            decision_context: Mapping[str, Any] = {
                **categorized,
                "cpt_candidates": cpt_candidates.to_dict(orient="records"),
                "hcpcs_candidates": hcpcs_candidates.to_dict(orient="records"),
                "consensus": consensus,
            }

            t0 = time.perf_counter()

            raw_output = self.engine.decide(
                categorization=decision_context,
                user_query=user_query,
            )

            log("\nRaw decision-model output:")
            log(repr(raw_output))

            output = parse_json_output(raw_output)

            log(f"\nDecision completed in {time.perf_counter() - t0:.2f}s{self._speed()}")
            log("Unvalidated decision:")
            log(str(output))

            # The model said, before seeing any candidates, that no code exists; a pick
            # whose description leaves the procedure's words unexplained is then the
            # nearest real code, not this procedure (code_support).
            chosen = [str(code).strip().upper() for code in
                      [*clean_list(output.get("cpt_list", [])),
                       *clean_list(output.get("hcpcs_list", []))]]
            if chosen and consensus and config.no_code_guard():
                described = {
                    str(item.get("code", "")).strip().upper(): [item.get("text"), item.get("billed_as")]
                    for frame in (cpt_candidates, hcpcs_candidates)
                    for item in frame.to_dict(orient="records")}
                unsupported = code_support.no_matching_code(
                    named, categorized.get("medical") or [user_query],
                    [str(text) for code in chosen for text in described.get(code, [])
                     if isinstance(text, str) and text])
                if unsupported:
                    log(f"No code describes this procedure: the model named none, and "
                        f"{chosen} do not cover {unsupported}. Codes dropped.")
                    output.update(use_codes="none", cpt_list=[], hcpcs_list=[],
                                  no_matching_code=unsupported)

            # A procedure word no billing description anywhere uses is not a real
            # procedure's: the chosen code is a stand-in (code_support.unknown_words).
            vocabulary = self._billing_vocabulary() if chosen and config.no_code_guard() else None
            if vocabulary and output.get("cpt_list") is not None and categorized.get("medical"):
                unknown = code_support.unknown_words(categorized["medical"], vocabulary)
                if unknown and (output.get("cpt_list") or output.get("hcpcs_list")):
                    log(f"No billing code uses {unknown}: no such procedure. Codes dropped.")
                    output.update(use_codes="none", cpt_list=[], hcpcs_list=[],
                                  no_matching_code=unknown)

            # A hyphenated technique word whose halves no billing description uses
            # together ("standing-wave") is invented (code_support.invented_compounds).
            documents = self._billing_documents() if chosen and config.no_code_guard() else None
            if documents and categorized.get("medical") and (output.get("cpt_list") or output.get("hcpcs_list")):
                invented = code_support.invented_compounds(categorized["medical"], documents)
                if invented:
                    log(f"No billing description puts {invented} together: no such procedure. Codes dropped.")
                    output.update(use_codes="none", cpt_list=[], hcpcs_list=[],
                                  no_matching_code=invented)

        # ---------------------------------------------------------
        # 5. Validate codes
        # ---------------------------------------------------------
        log("\n" + "=" * 80)
        log("STEP 5/7 — Validating selected codes against Qdrant candidates")

        t0 = time.perf_counter()

        retrieved_cpt_codes = set(
            cpt_candidates.get("code", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .tolist()
        )

        retrieved_hcpcs_codes = set(
            hcpcs_candidates.get("code", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .tolist()
        )

        requested_cpt = clean_list(output.get("cpt_list", []))
        requested_hcpcs = clean_list(output.get("hcpcs_list", []))

        selected_cpt = [
            code.upper() for code in requested_cpt if code.upper() in retrieved_cpt_codes
        ]

        selected_hcpcs = [
            code.upper()
            for code in requested_hcpcs
            if code.upper() in retrieved_hcpcs_codes
        ]

        output["cpt_list"] = list(dict.fromkeys(selected_cpt))
        output["hcpcs_list"] = list(dict.fromkeys(selected_hcpcs))
        if route == "model" and hasattr(self.retriever, "lookup_cpt"):
            combined = mrf_codes.combined_contrast_codes(
                output["cpt_list"], user_query, self._index_texts, self.priced_codes())
            if combined != output["cpt_list"]:
                log(f"Without-then-with contrast asked: {output['cpt_list']} -> {combined}")
                output["cpt_list"] = combined
            # an imaging-guidance add-on is priced with its procedure, never as it;
            # validated codes are candidates, so their descriptors are at hand
            described = {str(item.get("code", "")).strip().upper(): str(item.get("text") or "")
                         for frame in (cpt_candidates, hcpcs_candidates)
                         for item in frame.to_dict(orient="records")}
            picked = output["cpt_list"] + output["hcpcs_list"]
            kept = set(mrf_codes.drop_guidance(
                picked, lambda codes: {code: described.get(code, "") for code in codes}))
            if kept != set(picked):
                log(f"Guidance add-on dropped: {sorted(set(output['cpt_list']) - kept)}")
                output["cpt_list"] = [code for code in output["cpt_list"] if code in kept]

        rejected_cpt = [
            code for code in requested_cpt if code.upper() not in retrieved_cpt_codes
        ]

        rejected_hcpcs = [
            code for code in requested_hcpcs if code.upper() not in retrieved_hcpcs_codes
        ]

        log(f"Validated in {time.perf_counter() - t0:.2f}s")
        log(f"Selected CPT codes: {output['cpt_list']}")
        log(f"Selected HCPCS codes: {output['hcpcs_list']}")

        if rejected_cpt:
            log(f"Rejected CPT codes not found in retrieval results: {rejected_cpt}")

        if rejected_hcpcs:
            log(
                "Rejected HCPCS codes not found in retrieval results: "
                f"{rejected_hcpcs}"
            )

        # ---------------------------------------------------------
        # 6. Filter UPMC MRF
        # ---------------------------------------------------------
        log("\n" + "=" * 80)
        log("STEP 6/7 — Filtering UPMC MRF data by selected codes, payer, and hospital")

        t0 = time.perf_counter()

        # ---------------------------------------------------------
        # Correct the model's entity names, before they become filters.
        # ---------------------------------------------------------
        # 1. A bare category word ("hospital", "my insurance") is not a name. As a
        #    substring match it can quietly select an arbitrary slice of the file,
        #    so drop it rather than let it constrain the query.
        # 2. That filter is a substring match, so a near miss is a total miss:
        #    "Highmark Plan" does not match "Highmark BCBS of PA", and the query
        #    comes back with no rows. Snap what is recognisable onto the real value.
        # 3. A plan named after the health system ("UPMC Health Plan CHIP") filed as
        #    the hospital goes back to the insurers before either is resolved.
        raw_hospitals, raw_insurers = move_payers_out_of_hospitals(
            categorized["hospital"], categorized["insurer"],
            self.hospital_names(), self.payer_names(),
        )

        hospitals = resolve_to_vocabulary(
            drop_placeholders(raw_hospitals, "hospital"),
            self.hospital_names(),
        )
        insurers = resolve_to_vocabulary(
            drop_placeholders(raw_insurers, "insurer"),
            self.payer_names(),
        )
        # 4. A question that opens on the bare facility name ("Cole quoted me...")
        #    often comes back with no hospital at all; read it from the text. The
        #    same for a payer name the model mangled.
        insurers = fill_insurers_from_question(insurers, user_query, self.payer_names())
        hospitals = fill_hospitals_from_question(
            hospitals, user_query, self.hospital_names(), self.payer_names(), insurers,
        )

        if hospitals != raw_hospitals:
            log(f"Hospitals resolved to price-file entries: {raw_hospitals} -> {hospitals}")

        if insurers != raw_insurers:
            log(f"Insurers resolved to price-file entries: {raw_insurers} -> {insurers}")

        # ---------------------------------------------------------
        # Guard: with nothing to narrow by, the filter prices the entire file.
        # ---------------------------------------------------------
        # sql_answer() starts from "every row" and only narrows. With no codes, no
        # payer and no hospital it narrows nothing and returns the whole MRF, which
        # the answer step would then present as the cost of whatever was asked. This
        # is reachable in practice: when extraction finds no procedure, step 2 runs
        # on an empty query and the decision has nothing to select.
        #
        # A payer or hospital filter alone is enough to answer usefully, so this
        # fires only when there is genuinely nothing left to price against, or when
        # the codes were dropped because none describes the procedure: the hospital
        # filter alone would then price that hospital's whole file.
        no_match = bool(output.get("no_matching_code"))
        if no_match or (
            not output["cpt_list"]
            and not output["hcpcs_list"]
            and not hospitals
            and not insurers
        ):
            total_time = time.perf_counter() - pipeline_start

            log("\n" + "=" * 80)
            if no_match:
                log("NO PRICE ANSWER — no billing code describes this procedure.")
                log("The run stops here rather than quoting the nearest real procedure.")
            else:
                log("NO PRICE ANSWER — nothing in this question could be priced.")
                log("No billing code, payer or hospital was identified, so filtering the")
                log("MRF would match the entire published file. The run stops here")
                log("rather than presenting unrelated prices as an answer.")
            log("=" * 80)

            if no_match:
                named_procedure = ", ".join(str(m) for m in categorized.get("medical") or []) \
                    or "that procedure"
                answer = (
                    f"I could not find a billing code that describes \"{named_procedure}\", "
                    "so I have no published price for it.\n\n"
                    "It may go by another name. If you have a CPT or HCPCS code from "
                    "your provider, ask with the code and I can look up its price."
                )
            else:
                answer = (
                    "I could not identify a medical service or procedure in that "
                    "question, so there is nothing to price.\n\n"
                    "Try naming the test or service directly — for example \"How much "
                    "does a diagnostic mammogram cost?\" — and the hospital and "
                    "insurance plan if you know them."
                )

            log("\nFINAL ANSWER:")
            log(answer)

            return {
                "categorized": categorized,
                "cpt_candidates": cpt_candidates,
                "hcpcs_candidates": hcpcs_candidates,
                "output": output,
                "code_plausible": {
                    "matches": self.mrf_data.iloc[0:0].copy(),
                    "price_summary": self.mrf_data.iloc[0:0].copy(),
                    "match_count": 0,
                    "filters_used": {
                        "cpt_codes": [],
                        "hcpcs_codes": [],
                        "insurers": insurers,
                        "hospitals": hospitals,
                    },
                },
                "answer": answer,
                "route": route,
                "total_seconds": total_time,
                "stopped": "no_matching_code" if no_match else "nothing_to_filter",
            }

        # ---------------------------------------------------------
        # Guard: a code but no hospital. Every hospital's rate for it would come
        # back, and the answer would quote one of them as the user's price.
        # ---------------------------------------------------------
        if (output["cpt_list"] or output["hcpcs_list"]) and not hospitals:
            log("\nNO PRICE ANSWER — no hospital named; asking for one.")
            return {
                "categorized": categorized,
                "cpt_candidates": cpt_candidates,
                "hcpcs_candidates": hcpcs_candidates,
                "output": output,
                "code_plausible": {
                    "matches": self.mrf_data.iloc[0:0].copy(),
                    "price_summary": self.mrf_data.iloc[0:0].copy(),
                    "match_count": 0,
                    "filters_used": {
                        "cpt_codes": output["cpt_list"],
                        "hcpcs_codes": output["hcpcs_list"],
                        "insurers": insurers,
                        "hospitals": hospitals,
                    },
                },
                "answer": ASK_FOR_HOSPITAL,
                "route": route,
                "total_seconds": time.perf_counter() - pipeline_start,
                "stopped": "no_hospital",
            }

        code_plausible = sql_answer(
            cpt_list=output["cpt_list"],
            hcpcs_list=output["hcpcs_list"],
            insurance_list=insurers,
            hospital_list=hospitals,
            mrf_data=self.mrf_data,
        )

        log(f"MRF filtering completed in {time.perf_counter() - t0:.2f}s")

        if isinstance(code_plausible, dict):
            match_count = code_plausible.get("match_count", "unknown")
            log(f"MRF rows matched: {match_count}")

            if "filters_used" in code_plausible:
                log(f"MRF filters used: {code_plausible['filters_used']}")

            price_summary = code_plausible.get("price_summary")

            if isinstance(price_summary, pd.DataFrame):
                log("\nTop matching MRF price rows:")

                price_columns = [
                    column
                    for column in [
                        "hospital_name",
                        "payer_name",
                        "plan_name",
                        "description",
                        "CPT",
                        "HCPCS",
                        "standard_charge|gross",
                        "standard_charge|discounted_cash",
                        "standard_charge|negotiated_dollar",
                        "median_amount",
                    ]
                    if column in price_summary.columns
                ]

                if price_summary.empty:
                    log("No MRF price rows matched.")
                else:
                    self.display_fn(price_summary[price_columns].head(10))

        # ---------------------------------------------------------
        # 7. Final user answer
        # ---------------------------------------------------------
        log("\n" + "=" * 80)
        log("STEP 7/7 — Generating final user-facing answer")

        t0 = time.perf_counter()

        answer = self.engine.answer(
            user_query=user_query,
            output=output,
            code_plausible=code_plausible,
        )
        # MedGemma prefixes the answer with a <unused94>thought ... <unused95>
        # block. It is scratchpad, not an answer — keep it for the Thinking
        # tab, never in the text a patient reads.
        reasoning, answer = split_reasoning(answer)

        log(f"Answer generation completed in {time.perf_counter() - t0:.2f}s{self._speed()}")
        if reasoning:
            log(f"({len(reasoning)} characters of model reasoning set aside)")
        log("\nFINAL ANSWER:")
        log(str(answer))

        total_time = time.perf_counter() - pipeline_start

        log("\n" + "=" * 80)
        log(f"PIPELINE COMPLETE — Total time: {total_time:.2f}s")
        log("=" * 80)

        return {
            "categorized": categorized,
            "cpt_candidates": cpt_candidates,
            "hcpcs_candidates": hcpcs_candidates,
            "output": output,
            "code_plausible": code_plausible,
            "answer": answer,
            "reasoning": reasoning,
            # "stated_code" when the question's own codes were priced, "model"
            # when retrieval and the decision model chose them.
            "route": route,
            "total_seconds": total_time,
        }


def orchestration(user_query: str, verbose: bool = True, **kwargs: Any) -> Dict[str, Any]:
    """Backwards-compatible free function matching the notebook's ``orchestration``.

    Requires the caller to pass ``retriever``, ``engine`` and ``mrf_data`` as
    keyword arguments; prefer constructing ``HealthcarePricingPipeline`` directly.
    """
    retriever = kwargs.pop("retriever")
    engine = kwargs.pop("engine")
    mrf_data = kwargs.pop("mrf_data")
    top_k = kwargs.pop("top_k", None)

    pipeline = HealthcarePricingPipeline(
        retriever=retriever,
        engine=engine,
        mrf_data=mrf_data,
        top_k=top_k,
        **kwargs,
    )

    return pipeline.run(user_query, verbose=verbose)
