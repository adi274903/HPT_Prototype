# v5 pilot: 3 codes × v4's 8 subtypes

Built 2026-12-17 by `build_eval_v5.py --codes 45378,70551,29881 --per-subtype 12 --seed 13`
from snapshot `72139e12a9e5`, the final `rates/` after the MRF session's column-shift fix:

| | |
|---|---|
| parquet files | 180 |
| rows | 183,215,685 (107.3M facility rows priced) |
| hospitals | 174, in 48 states |
| merged hospitals | 5 names that several files share (procedure §2) |

The procedure is in `docs/EVAL_V5_PROCEDURE.md`.

## What came out

96 cases: 12 per subtype, and 4 per code within each subtype. A0 is generated last (ids
85–96), so the other 84 ids do not depend on it.

* **Spread:** 62 hospitals in 41 states and 42 systems. The largest state share is 6 cases (AR).
  UPMC supplies 2 cases, and no A0 case is at a UPMC hospital.
* **Expected behaviour:** 63 answer, 9 clarify (B1 hospital, payer and service withheld),
  24 abstain (D1, D2).
* **Mentions:** stated and described are 6/6 in A1, A2, B3, B4 and D1, and 5/4 in B1
  (three B1 cases withhold the service).
* **Skips** (redrawn, never patched): A2 and B4 had one draw each whose pool exceeded 50 rows
  (`ambiguous_pool`), and one D2 service failed the corpus check ("a left-handed
  colonoscopy").

| check | result |
|---|---|
| deterministic field checks (`v5_score.py --no-llm`) | 0 of 96 flagged |
| keys priced by the **unmodified runner** (`eval_runner.Pricer.rows`, substring names) | 63 of 63 answer cases return every key row and the key `rate` |
| `load_key_rates` on `pt_eval_v5_meta.jsonl` | 63 rates read |
| staged copy (`--stage`) found by `find_dataset_dir` / `find_targets` | yes |
| A0 drawn last; dropping A0 leaves every other case byte-identical (test) | yes |
| rebuild byte-identical (test) | yes |
| tests (`eval_code_gen/tests/test_eval_v5.py`) | 19 passed |

## Naturalness and faithfulness

These numbers need the validator run on Colab (Hermes 4 14B @ `d6ce765c`, vLLM 0.34.0),
which has not been run yet. Until then `v5_quality_report.md` holds the deterministic
columns only, and the spot-check table below is a manual read of all 96 questions.

## Manual spot check

| eval_id | question (abridged) | finding |
|---|---|---|
| 29881_000085_A0 | "What's the negotiated rate for CPT 29881 at MARYMOUNT HOSPITAL INC with DEVOTED HEALTH MEDICARE ADVANTAGE?" | A0 as specified: the code is the only service reference, at a non-UPMC system with a payer the UPMC set never had |
| 29881_000094_A0 | "…University of Arkansas for Medical Sciences charge for CPT 29881 under Vantos Vantos?" | **payer and plan used verbatim from the file**, so doubled names ("Vantos Vantos") and ids reach the question. Faithful, but reads machine-made. |
| 70551_000015_A2 | "…I would like to establish about CPT 70551…" | **v3 template grammar**: CEFR-C "I would like to establish" + "about". It appears in every A2 case with language C. This is v4's text, kept as is. |
| 45378_000014_A2 | "…at GOOD SAMARITAN MEDICAL CENTER, LLC DBA…" | **legal / all-caps hospital names used verbatim** outside B4. The same happens with MARYMOUNT HOSPITAL INC, "Inc.." doubled punctuation, and "OU Health - University of Oklahoma Medical Center\|Oklahoma Children's…" (a pipe inside the file's name). |
| 29881_000034_B1 | "What does The Queens Medical Center  charge…" | the file's hospital name ends in a space, so a double space reaches the question |
| 29881_000052_B4 | "…at Intermountain Health Platte Valley Hospital with…" | **derived nickname, good**: the DBA name. Others: The Miriam, Sebasticook, Vanderbilt Coffee, Morningside, Davies, MUSC. |
| 29881_000067_D1 | "What does Massachusetts General Hospital charge for CPT 29881…" | **checked, and correct for the snapshot**: MGH's file has no 29881 row. Its 168 meniscus rows are supplies (HCPCS C1713/C1776). Yale New Haven (29881_000064_D1) has none either. |
| 70551_000063_D1 | "Does Banner Behavioral Health Hospital have a negotiated rate for CPT 70551…" | D1 often lands on specialty hospitals (behavioral, rehab, children's) that would never offer the service, so abstaining there is easy. v4 does the same. |
| 45378_000035_B1 | "How much is CPT 45378 … at University of Arkansas for Medical Sciences with Wellpath? I can't remember which of their plans I'm on." | plan-withheld answer case: the key covers every Wellpath plan at the hospital (7 rows) and holds the seed rate |

## Decisions for you before a full build

1. **Run the validator** to get naturalness scores and LLM read-back flags. A Colab A100
   for about 15–25 min is roughly 3–5 CU at 13.1 CU/h. The bundle step is
   `colab_v5_validate.py --bundle eval_dataset/v5_pilot`.
2. **Hospital display names.** Keep verbatim file names everywhere (v4 policy), or use the
   cleaned name (DBA part, title case) in non-B4 subtypes too. The second reads better but
   makes hospital-name resolution part of every case.
3. **D1 hospital choice.** Keep v4's "any hospital without the code", or prefer hospitals
   that price other codes in the same category, so the abstention is not trivial.
4. **Full-build size.** v4 is 60 per subtype over the curated codes, and A0 is also 60.
   `build_eval_v5.py --db .cache/mrf_eval_v5.duckdb --out-dir eval_dataset/v5` gives
   480 cases.
