# Price-transparency eval set — v3

v3 exists because the pipeline is scored **one CPT code at a time, step by step**, and the
v2 set could not support that: only 27 of 534 CPT questions named a code, the answer key was
built from a pivot code the question never revealed, and steps 2–5 had no expected value at
all. So a pipeline could pick a clinically reasonable code and still score zero, with no way
to say which step went wrong.

v2 files are untouched. v3 lives beside them with a `v3` suffix.

| file | what it is |
| --- | --- |
| `pt_eval_v3.jsonl` | 720 questions (660 + 60 A0), same seven keys as v2 (a v2 consumer can read it) |
| `pt_eval_v3_meta.jsonl` | per-case generation facts: subtype, code, mention, plan, persona, alias |
| `pt_eval_v3_targets.jsonl` | the answer key: an expected value for every one of the seven steps |
| `eval_combined_v3.csv` | flat export for the retrieval script (10 columns, exact order) |
| `v3_counts.txt` | the counts printout (regenerate with `report_v3_counts.py`) |
| `pt_eval_v3_skips.json` | every case the generator skipped, by reason |

Build: `python3 eval_code_gen/build_eval_v3.py --db .cache/mrf_eval.duckdb` then
`python3 eval_code_gen/build_targets_v3.py --db .cache/mrf_eval.duckdb`.
Both are seed-driven (`--seed 13`) and byte-identical on rebuild (test 8).

---

## Changelog from v2

| spec change | v2 | v3 |
| --- | --- | --- |
| **1 CPT only** | 600 cases incl. 86 INSULIN/HCPCS (`J1815/J1823/J1826`) | 660 cases, zero HCPCS codes, no INSULIN category |
| **1b D2** | `eval_id` started with a real code (`70551_000541_D2`), category COLONOSCOPY | `NONE_000541_D2`, category `NONE` |
| **1c use_codes** | field on targets | removed; nothing in v3 needs it |
| **2 one code per question** | 27 of 534 CPT questions stated a code; key = random pivot from up to 28 | every scored question is `stated` (code string) or `described` (code-specific wording), split 50/50 per subtype |
| **2b acceptable_cpt** | none — category membership implied equivalence | curated per code in `codes_v3.py`, 1–3 codes, only where the wording names an outcome rather than a technique |
| **2d row keys** | built from the pivot only | built from `acceptable_cpt` (pivot first) |
| **2e category list** | `CATEGORIES` used for generation | kept, plus `category_cpt_codes` in meta (diagnostic only) |
| **3 step keys** | steps 2–5 had no expected value | `step01…step07` for every case, incl. `step06_row_ids_pipeline` vs `step06_row_ids_plan_scoped` |
| **3 CPT column** | resolved a code across CPT *and* HCPCS columns | keys come from the CPT column only; `n_rows_cpt_in_hcpcs_column` records what that costs |
| **4 personas** | ten ad-hoc personas, P02 and P04 rendered the same "I'm a little nervous" opener, 58 templates across 60 cases | ten PatientSim four-axis combinations; every axis changes the text (test 7) |
| **4e A3 framing** | `framing` stored, never rendered | rendered into the question |
| **5a B1 withheld slot** | keyless cases still scored as `answer` | `service`/`hospital`/`payer` withheld → `clarify` + `missing_slot`; only the plan-withheld variant answers (15) |
| **5b B1 setting withheld** | 15 cases identical to A1 (setting is never a filter) | variant dropped |
| **5c C1** | `ground_truth_hospital_name` held one hospital while the question named two | list of both; `step07` carries cheaper hospital, both rates, difference (60/60 arithmetic) |
| **5d D1** | absence checked for the pivot only; 36 of 60 hospitals actually priced a sibling code | absence verified for **every** code in `acceptable_cpt`, file-wide; 66 draws skipped and counted |
| **5f B4** | — | new subtype: patients use short hospital names, keys resolved to the canonical name |
| **6 export** | — | `eval_combined_v3.csv` |

Two v2 premises did not survive contact with the data, and v3 follows the data:

* "at least 15 of 60 D1 hospitals price another code in the same category" — actually **36 of
  60**; that is why D1 now verifies the whole acceptable set (71 draws were rejected before
  the pool was widened).
* "only 19 distinct question shapes across 60 A2 cases" — actually **58 distinct templates**.
  The real defect was register: four personas spoke in one voice. That is what Change 4 fixes.

---

## Schema

### `pt_eval_v3.jsonl` — seven keys, same names as v2

```json
{"eval_id": "45380_000004_A1",
 "eval_query": "What does Upmc East charge for a colonoscopy where they take a tiny sample of the lining under Aetna Commercial?",
 "ground_truth_codes": ["45380"],
 "ground_truth_code_MRF": ["45380"],
 "ground_truth_row_ids": ["1234", "1235"],
 "ground_truth_hospital_name": "Upmc East",
 "ground_truth_insurance_provider": "Aetna"}
```

* `ground_truth_codes` / `ground_truth_code_MRF` are both **`acceptable_cpt`** (v2 also kept
  them equal).
* `ground_truth_row_ids` is the **plan-scoped** key — what v2 called the answer key. It is
  computed by SQL (`build_keys`), not by the generator's own pandas slice, because the file
  repeats some lines and a pandas slice silently collapsed the twins.
* `ground_truth_hospital_name` is a **string**, except C1 where it is a **list of two**.
* `ground_truth_insurance_provider` is `null` when the payer is withheld or the case abstains.

### `pt_eval_v3_meta.jsonl`

`eval_id, subtype, set_id, category, pivot_code, ground_truth_cpt, generator_version, acceptable_cpt,
n_rows_cpt_in_hcpcs_column, plan, code_mention, methodology, rate, n_rows_total` plus the
subtype-specific fields: `persona_personality / persona_language / persona_recall /
persona_confusion`, `alias_used`, `variant`, `profile`, `framing_rendered`,
`plan_withheld_by_recall`, `withheld_field`, `abstention`, `invented_service`,
`expected_behavior`.

### `pt_eval_v3_targets.jsonl` — one expected value per step

| key | meaning |
| --- | --- |
| `ground_truth_cpt` | the single pivot code (`null` for D2 and B1-service) |
| `acceptable_cpt` | pivot first, then curated equivalents |
| `code_mention` | `stated` \| `described` \| `none` |
| `expected_behavior` | `answer` \| `clarify` \| `abstain` |
| `step01_entities` | `medical / hospital / insurer / medication`, each with `text`, `span`, `canonical`; hospital entries carry the canonical file name even when the question used an alias |
| `step02_relevant_cpt` | `acceptable_cpt` — use for hit@10, rank, MRR |
| `step04_expected_cpt_list` | `acceptable_cpt`; `[]` when the case abstains or clarifies |
| `step05_expected_valid_cpt` | same as step04 — the validator should keep exactly these |
| `step06_row_ids_pipeline` | rows from the **CPT column only**, `code IN acceptable_cpt`, `hospital ILIKE`, `payer ILIKE`, **no plan, no setting** |
| `step06_row_ids_plan_scoped` | the same plus `plan =`; a subset of the pipeline key by construction |
| `row_key_scorable` / `row_key_note` | `false` when no key is written (see below) |
| `step07_expected_values` | `gross`, `negotiated`, `cash` (a single number when the rows agree, else `null`), `min`/`max` over the step-06 rows, plus `gross_min/max`, `negotiated_min/max/median`, `cash_min/max`, `n_rows`; C1 adds `cheaper_hospital`, `cheaper_rate`, `pricier_hospital`, `pricier_rate`, `difference` |
| `n_rows_cpt_in_hcpcs_column` | rows where this code sits only in the HCPCS column — the price of a CPT-only lookup |
| `missing_slot` | clarify cases only: which slot the question withheld |
| `hospital`, `payer`, `plan` | the exact inputs `sql_answer` needs, so test 3 can re-run the query |

`sql_answer()` in `build_targets_v3.py` is the only implementation of the row query; the
builder, the target writer and the test all call it, so "the key is what the pipeline
returns" is checked rather than asserted.

### `eval_combined_v3.csv`

`eval_id, query, ground_truth_cpt_code, acceptable_cpt, sub_type, eval_set, failure_mode,
fields_used, code_mention, expected_behavior` — `acceptable_cpt` is `;`-joined, and
`ground_truth_cpt_code` is empty exactly when there is no pivot (D2, B1 service withheld).
`failure_mode` is the capability the case probes (`hospital_alias`, `payer_alias`,
`descriptor_register`, `cheapest_of_two_hospitals`, `code_absent_at_hospital`,
`service_does_not_exist`, …), not the pipeline's observed failure.

---

## How a question identifies its code

* **stated** — the code string is in the question: `CPT 45380 for a colonoscopy where they
  take a tiny sample of the lining`.
* **described** — curated wording only that code satisfies: `45378 → a colonoscopy where they
  just look around, no biopsy`; `74182 → an MRI of my abdomen with contrast`. Category-wide
  wording ("a colonoscopy", "a colon scope") is never used alone in a scored case.

Every one of the 154 CPT codes in the eleven remaining categories has curated wording in
`eval_code_gen/codes_v3.py`. Where a code's qualifier is the thing being tested
(with/without contrast, one or both menisci, limited or major synovectomy) the acceptable set
is a **singleton**: a pipeline that returns the neighbour gets it wrong, which is the point.

Multi-code groups exist only where the wording names an outcome, not a technique:

| group | why |
| --- | --- |
| `71020, 71046` | same two-view chest study, older and current descriptor |
| `29850, 29874` | 29874 superseded 29850 for the same knee procedure |
| `71030, 71048` | identical descriptor in this file (`4 or more views`) |

Members of a group share one phrase, and `check_curation()` fails if a phrase or a catalog
descriptor is reused outside a group. Half of every scored subtype is stated and half is
described (`test_mention_balance`).

## Row keys: pipeline vs plan-scoped

`step06_row_ids_pipeline` is what the pipeline's own SQL returns, so a mismatch is a pipeline
bug, not an ambiguity. `step06_row_ids_plan_scoped` is the stricter set v2 used as its key.

Two things follow, and they are deliberate:

1. The pipeline matches hospital and payer with `LIKE '%…%'`, so `Aetna` also matches
   `Aetna Better Health` and hospital names that contain each other. Building the key with
   exact equality would produce a *different* key and blame the pipeline for it.
2. When a filter the key depends on is missing, **no key is written** — the case is counted,
   not patched (KEEP #5). That covers every clarify case (a missing slot has nothing to price)
   and any answer case whose withheld filter leaves a pool above the 50-row cap
   (`row_key_note: "ambiguous_pool:NN"`). 495 of 660 cases are keyed; the rest are listed in
   `v3_counts.txt`, and `test_every_answer_case_has_a_key` fails if any `answer` case has none.

## Personas (Change 4)

PatientSim (Kyung et al., NeurIPS 2025 D&B, arXiv:2505.17818) defines four axes; v3 uses
them as separate meta fields and picks ten combinations:

| id | personality | language | recall | confusion |
| --- | --- | --- | --- | --- |
| P01 | plain | B | high | normal |
| P02 | overanxious | B | low | high |
| P03 | verbose | C | high | normal |
| P04 | pleasing | A | high | normal |
| P05 | impatient | A | low | normal |
| P06 | distrustful | C | high | normal |
| P07 | plain | A | low | high |
| P08 | overanxious | C | high | normal |
| P09 | distrustful | A | low | normal |
| P10 | impatient | C | high | high |

The combination gives every axis at least two values, each axis changes the rendered text on
its own (`test_every_persona_axis_changes_the_text`), and no two personas render the same
template. When the low-recall persona drops the plan phrase, the payer name can still *contain* a plan
name ("Univera Medicare Advantage") and `gt_from_query` will bind it; `gen_a2` nulls the plan in
that case, so `step06_row_ids_plan_scoped` never narrows on a filter the question did not speak.
A3's `framing` values live in `aliases.py` as third-person fragments ("wants plain
language"); `codes_v3.FRAMING_SENTENCE` renders them as first-person sentences, because
splicing the fragments in produced "I'm asking because wants plain language". Low recall either drops the plan (the key is then plan-free, derived from the
rendered text) or appends a hedge — it never invents a fact the key needs.

These are **single-turn questions**. PatientSim simulates multi-turn conversations; v3 does
not model the follow-up turns a real patient would take.

## Subtypes

| subtype | probes | note |
| --- | --- | --- |
| A0 | **new (v3.1)** — direct CPT: the code is the only service reference ("CPT 45378 at Upmc Mercy with Aetna Commercial") | `code_mention: "code_only"`; generated last so the 660 earlier cases are byte-identical |
| A1 | single hospital, single plan, code stated or described | baseline |
| A2 | persona register | four-axis personas |
| A3 | patient profile framing | `framing` is now rendered |
| B1 | one withheld slot (hospital, payer, plan, service) | service/hospital/payer withheld → `clarify` with `missing_slot`; plan withheld answers; setting variant dropped |
| B2 | payer alias ("Highmark" for "Highmark BCBS of PA") | alias verified like v2 |
| B3 | lay wording vs clinical descriptor | same code, two registers |
| B4 | **new** — hospital alias ("Presby" for `Upmc Presbyterian Shadyside`) | 16 nicknames, each verified to match exactly one hospital in the file |
| C1 | cheaper of two hospitals | both sides priced under the same plan; 60/60 differ by the arithmetic |
| C2 | cheaper of two plans at one hospital | |
| D1 | code absent at a hospital | absence checked for the whole acceptable set, file-wide |
| D2 | service that does not exist | `NONE_*` id, `NONE` category, no code |

## Counts

```
v3 cases: 720  (v2 was 600, incl. 86 HCPCS/INSULIN cases)
codes covered: 119 of 154 curated CPT codes

subtype cases stated described none answer clarify abstain keyed
----------------------------------------------------------------
A0         60      0         0    0     60       0       0    60
A1         60     30        30    0     60       0       0    60
A2         60     30        30    0     60       0       0    60
A3         60     30        30    0     60       0       0    60
B1         60     23        22   15     15      45       0    15
B2         60     30        30    0     60       0       0    60
B3         60     30        30    0     60       0       0    60
B4         60     30        30    0     60       0       0    60
C1         60     30        30    0     60       0       0    60
C2         60     30        30    0     60       0       0    60
D1         60     30        30    0      0       0      60     0
D2         60      0         0   60      0       0      60     0
----------------------------------------------------------------
total     720    293       292  135    555      45     120
```

Skips, by reason: 66 D1 draws where the hospital prices a sibling code, 55 C2 draws with only
one plan, 17 C1 draws with no second priced hospital, 5 D2 duplicate draws. None were patched.
Row keys: 495 scorable, 165 not (all of them abstain or clarify cases — a case with no key is
never labelled `answer`, which `test_every_answer_case_has_a_key` enforces).

## Known limitations

* **119 of 154 curated codes** appear in v3. The rest sit behind plan cells that hold multiple
  plans, or never surfaced in 60 draws per subtype; raising `PER_SUBTYPE` sweeps more of the
  pool because the code cursor is shared across subtypes.
* **B1 answer cases are often unkeyed** — a withheld hospital or payer legitimately leaves a
  pool bigger than the row cap. Their step01/step02 keys are still usable.
* **D1 verifies absence in both columns.** A code that only appears in the HCPCS column counts
  as present, which is stricter than the CPT-only lookup; a stricter absence check can only
  make the abstention easier, never wrong.
* **HCPCS exposure is recorded, not fixed.** 305 cases use a code that also has HCPCS-column
  rows (up to 465 for `71045`), which is why `n_rows_cpt_in_hcpcs_column` exists.
* **Single-turn.** No multi-turn persona dialogue.
