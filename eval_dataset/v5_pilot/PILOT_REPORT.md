# v5 pilot: 3 codes × v4's 8 subtypes

Built 2026-12-17 by `build_eval_v5.py --codes 45378,70551,29881 --per-subtype 12 --seed 13`
from snapshot `e35d7f165ac7`, the rates directory as of about 10:05 that day:

| | |
|---|---|
| parquet files | 154 |
| rows | 120,175,650 (77.7M facility rows priced) |
| hospitals | 149, in 44 states and 48 systems |
| merged hospitals | 4 names that several files share (procedure §2) |

The procedure is in `docs/EVAL_V5_PROCEDURE.md`.

## What came out

96 cases: 12 per subtype, and 4 per code within each subtype.

* **Spread:** 54 hospitals in 36 states and 35 systems. The largest state share is 6 cases (NH).
* **Expected behaviour:** 63 answer, 9 clarify (B1 hospital, payer and service withheld),
  24 abstain (D1, D2).
* **Skips:** one D2 service failed the corpus check ("a left-handed colonoscopy"). No draw
  was skipped for an unscorable key.

| check | result |
|---|---|
| deterministic field checks (`v5_score.py --no-llm`) | 0 of 96 flagged |
| keys priced by the **unmodified runner** (`eval_runner.Pricer.rows`, substring names) | 63 of 63 answer cases return every key row and the key `rate` |
| `load_key_rates` on `pt_eval_v5_meta.jsonl` | 63 rates read |
| staged copy (`--stage`) found by `find_dataset_dir` / `find_targets` | yes |
| rebuild byte-identical (test) | yes |
| tests (`eval_code_gen/tests/test_eval_v5.py`) | 18 passed |

## Naturalness and faithfulness

These numbers need the validator run on Colab (Hermes 4 14B @ `d6ce765c`, vLLM 0.34.0),
which has not been run yet. Until then `v5_quality_report.md` holds the deterministic
columns only, and the spot-check table below is a manual read of all 96 questions.

## Manual spot check

| eval_id | question (abridged) | finding |
|---|---|---|
| 70551_000027_A2 | "…I would like to establish about CPT 70551 (an MRI of my brain without contrast) at State of Connecticut…" | **v3 template grammar**: CEFR-C "I would like to establish" + "about". It appears in every A2 case with language C. This is v4's text, kept as is. |
| 70551_000012_A0 | "…under AETNA [1003] AETNA MI PREFERRED APM [100309]?" | **payer and plan used verbatim from the file**. Several systems publish internal ids or doubled names ("MVP MVP - Medicare Advantage", "GEHA GEHA"). Faithful, but reads machine-made. |
| 29881_000004_A0 | "How much does BRIGHTON COMMUNITY HOSPITAL ASSOCIATION DBA INTERMOUNTAIN HEALTH PLATTE VALLEY HOSPITAL charge…" | **legal / all-caps hospital names used verbatim** outside B4. The same happens with DUKE … Doing Business As:, MARYMOUNT HOSPITAL INC and "Inc.." doubled punctuation. |
| 70551_000042_B1 | "What does The Queens Medical Center  charge…" | the file's hospital name ends in a space, so a double space reaches the question |
| 45378_000062_B4 | "I'm booked at Duke Health Lake Norman Hospital for a colonoscopy…" | **derived nickname, good**: the DBA name. Others: South Meadows, The Woodlands, Wetzel, Beaver Dam, Good Samaritan. |
| 45378_000074_D1 | "Does St. Louis Children's at Cox Health have a negotiated rate for a colonoscopy…" | D1 often lands on specialty hospitals (children's, psychiatric, rehab) that would never offer the service, so abstaining there is easy. v4 does the same. |
| 45378_000032_A2 | Banner Baywood (AZ) with "UPMC Health Plan Medicare Advantage" | real row; payer names travel across states |
| 70551_000039_B1 | "How much is CPT 70551 … at Porter Hospital Inc with MVP? I can't remember which of their plans I'm on." | plan-withheld answer case: the key covers every MVP plan at the hospital (2 rows) and holds the seed rate |

## Decisions for you before a full build

1. **Run the validator** to get naturalness scores and LLM read-back flags. A Colab A100
   for about 15–25 min is roughly 3–5 CU at 13.1 CU/h.
2. **Hospital display names.** Keep verbatim file names everywhere (v4 policy), or use the
   cleaned name (DBA part, title case) in non-B4 subtypes too. The second reads better but
   makes hospital-name resolution part of every case.
3. **D1 hospital choice.** Keep v4's "any hospital without the code", or prefer hospitals
   that price other codes in the same category, so the abstention is not trivial.
4. **Full-build size.** v4 is 60 per subtype over the curated codes. On this snapshot the
   154 curated codes are widely priced (for example 45378 at 113 hospitals and 70551 at 116).
5. **Rebuild after the audit settles.** The Fairview column shift and the files still
   arriving change the snapshot hash.
