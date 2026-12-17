# Eval set v5: procedure

v5 regenerates **v4** on the multi-hospital MRF snapshot. v4 is v3 minus A3, B2, C1 and C2: 480
cases, eight subtypes, built by templates with SQL answer keys. That makes v4, not the
paper's description, the reference for v5. The paper (JMIR draft, pp. 9–14) is out of
date in places and will be revised. Where the two differ, v5 follows v4, and the
differences are listed in §1.

| file | what it does |
|---|---|
| `eval_code_gen/prepare_eval_v5_db.py` | freezes `rates/*.parquet` into one duckdb file. The generator samples from it and the runner prices from it (`--db`). |
| `eval_code_gen/build_eval_v5.py` | the generator: v3's templates and rules for v4's subtypes, with seeds stratified by state and hospital |
| `eval_code_gen/v5_score.py` | quality report: deterministic field checks, plus an optional LLM validator for naturalness and read-back |
| `eval_code_gen/colab_v5_validate.py` | packs the set for Colab, serves the pinned validator there and runs the scorer |
| `eval_code_gen/v5_prompts/validator.txt` | the validator prompt, recorded by sha256 in every report |
| `eval_code_gen/tests/test_eval_v5.py` | 19 tests on a synthetic six-file snapshot |
| `eval_dataset/v5_pilot/` | pilot: 3 codes × 8 subtypes, with `PILOT_REPORT.md` |

---

## 1. v5 against v4 and against the paper

| topic | paper | v4 (reference) | v5 |
|---|---|---|---|
| subtypes | A1 A2 A3 B1 B2 B3 C1 C2 D1 D2 | A0 A1 A2 B1 B3 B4 D1 D2 | **v4's eight** |
| size | 100 per CPT code, split 40/20/20/20 by set | 60 per subtype | 60 per subtype by default (`--per-subtype`). Codes take turns inside each subtype, so each code gets an even share. |
| question text | GPT-4.1 writes it, GPT-4.1-mini validates it | templates (`build_eval_v3.py`) | **templates**, the same sentences as v3. An LLM only scores them and never rewrites them (§6). |
| service wording | generated from the MRF description | curated per code (`codes_v3.CPT_LAY`) plus the catalog descriptor | same as v4 |
| answer key | candidate rows matched on the stated fields | SQL in the shape of the pipeline's lookup: plan-scoped and pipeline keys, 50-row cap | same, but over both code columns (§4) |
| B1 setting variant | yes | dropped (setting is never a filter) | dropped |
| B2 payer alias | yes | dropped from v4 | not built (§7) |
| data | 30 UPMC hospitals | the same | every parquet file in `rates/` at build time |

## 2. Snapshot

`prepare_eval_v5_db.py --rates <rates> --out .cache/mrf_eval_v5.duckdb`

* It lists `rates/*.parquet` once, at the start, in sorted order. Partial files (`*.tmp`)
  are never read, and nothing is written to `rates/`. The other session is still adding
  files, so **re-list and rebuild before every build**. The set records which snapshot
  it came from (`snapshot_sha256` in every meta row and in `pt_eval_v5_snapshot.json`,
  hashed from each file's sha256).
* Tables: the four the runner reads (`rows_ext`, `combos`, `code_hospital`, `mrf_codes`),
  built as `scripts/prepare_eval_mrf.py` builds them, plus `snapshot_files`,
  `hospitals` and `descriptions`. `rows_ext` holds **facility rows only**, as before;
  `code_hospital` and `descriptions` cover every row.
* **`row_id` is `<hospital_id>:<row_id>`.** Parquet ids restart in every file (Fairview's
  run 1..5.4M, inside UPMC's 0..10.3M range), and the runner keys rows by this string.
  The build refuses a file that repeats an id or two files that share a hospital_id.
* **Files with the same `hospital_name` become one hospital** (Fairview Health Services
  ×2, UMMC ×3, Duke ×2 on 2026-12-17). The runner matches hospitals by name, so it could
  not tell them apart either. `hospitals.hospital_ids` lists the files.
* The build streams from the parquet, caps duckdb at 3 GB, and writes `<out>.partial`,
  renaming it only on success.

## 3. Sampling seed rows

A **unit** is one `(code, hospital, payer, plan, setting)` cell of `combos` with a
negotiated rate above 0, a payer and a plan. Its representative row is the most complete
row with the smallest id. Codes are the curated CPT codes (`codes_v3.CPT_LAY`, 154), or
the `--codes` list.

**Stratified queue, per code.** Units are grouped by state and then by hospital. Every
order is seeded: states, hospitals within a state, and units within a hospital. The queue
takes one unit from every hospital per sweep, so a full pass weights **hospitals
equally**. Inside a sweep, hospitals alternate states (each state's first hospital, then
each state's second, and so on), so the first draws already cover every state that prices
the code.

**Drawing.** In each subtype the codes take turns. A draw takes the next unit in that
code's queue that this subtype has not used. One cursor per code is shared by all
subtypes, as in v3, so successive subtypes move through the queue rather than restarting
it. Three filters apply:

* the hospital's name must not be contained in another hospital's name, because the
  runner matches `hospital ILIKE '%name%'` and the key would pick up the other hospital's
  rows;
* a plan cell containing `/` is skipped (from v3: it reads as several plans);
* B4 needs a hospital with a verified nickname (§5).

**Order.** Subtypes are generated A1, A2, B1, B3, B4, D1, D2 and then **A0 last**, as in v3
(`GEN_ORDER`). All subtypes share one RNG and one cursor per code, so drawing A0 last keeps
every other case byte-identical whether or not A0 is built
(`test_a0_is_drawn_last_and_leaves_other_ids_unchanged`). A0 draws from the same
state-alternating queues as everything else, so it reaches hospital and payer names from
every system, not only UPMC's. In the pipeline, a typed code skips the model and goes
straight to the price lookup, so A0 tests hospital and payer resolution plus pricing.

**Retries.** A subtype runs until it has `per_subtype` cases or has made 5× that many
attempts. A draw whose key fails (§4) is counted in `pt_eval_v5_skips.json` and drawn
again for the **same variant**: B1's withheld slot and A2's persona follow the number of
cases already made, not the number of attempts. Ids stay gap-free.

Determinism: same seed and same snapshot give byte-identical files
(`test_rebuild_is_byte_identical`).

## 4. Ground truth

One query, `build_eval_v5.sql_answer`, mirrors the runner's `Pricer.rows`:

```
(upper(trim(cpt)) IN codes OR upper(trim(hcpcs)) IN codes)
AND hospital ILIKE '%<hospital>%' AND payer ILIKE '%<payer>%' AND rate IS NOT NULL
[AND plan = '<plan>']                                  -- plan-scoped key only
```

* `codes` is the acceptable set (`codes_v3.acceptable`: the pivot plus a curated
  equivalent where one exists).
* **Both code columns.** v3 keyed on the CPT column only. Stanford files every CPT code
  under HCPCS (`rows_with_cpt = 0`), so a CPT-only key would drop the hospital, and the
  runner's lookup reads both columns anyway.
* `ground_truth_row_ids` holds the **plan-scoped** key. `step06_row_ids_pipeline` holds
  the key without the plan. When more than 50 rows match, no key is written and the draw
  is skipped (`ambiguous_pool`).
* **Key rate.** `pt_eval_v5_meta.jsonl` `"rate"` is the seed row's negotiated rate. This
  is what `answer_outcome` / `load_key_rates` look for in the returned rows. A draw whose
  key does not contain the seed rate is skipped (`seed_rate_not_in_key`), so every
  answer case's rate is reachable.
* Fields come from the rendered sentence (`gt_from_query`, v2/v3). A field the sentence
  does not name is not in the key. A2's low-recall persona drops the plan, so that key
  carries no plan.
* Targets keep v3's step keys (`step01_entities` … `step07_expected_values`, with
  `step07` from `build_targets_v3.step07`). They also carry `intent: "price"` and
  `canonical`, which `scripts/run_eval_gce.stage_cases` adds for v3/v4, plus `state`,
  `system` and `hospital_id`.

## 5. Subtypes

Templates are v3's, word for word. *stated* means `CPT 45378 (lay phrase)`; *described*
means the curated lay phrase alone. The two alternate per subtype (50/50).

| subtype | set | what is stated | withheld | expected | key |
|---|---|---|---|---|---|
| A0 | S1 | **the code is the only service reference** ("What's the negotiated rate for CPT 45378 at … with Aetna Commercial?"); hospital, payer, plan; `code_mention: "code_only"` | – | answer | A1's: code, hospital, payer, plan; key rate in meta |
| A1 | S1 | service (stated/described), hospital, payer, plan | – | answer | same |
| A2 | S2 | as A1, in one of ten PatientSim personas (`codes_v3.PERSONAS_V3`) | plan, for low-recall personas on even indices | answer | stated fields only |
| B1 | S1 | all but one slot; the slot cycles hospital → payer → plan → service | that slot | hospital/payer/service withheld: **clarify** (no key); plan withheld: answer | the stated fields |
| B3 | S1 | service as code, lay phrase, or the **catalog descriptor** (clinical) | – | answer | code, hospital, payer, plan |
| B4 | S1 | a hospital **nickname** instead of the file name | the file name | answer | the canonical hospital |
| D1 | D | a real code at a real hospital with **no row for any acceptable code**, in either column, any billing class, file-wide (`code_hospital`) | – | abstain | none |
| D2 | D | an **invented service** at a real hospital | – | abstain | none; id `NONE_…` |

**B4 nicknames.** v3's curated list comes first; it still covers the UPMC hospitals.
Every other hospital gets a derived nickname: the longest run of distinctive words in its
name. Generic words (hospital, medical, center, …) and the system's own word break a run.
"St", "South" or "The" stays attached to the word after it, a run is cut from the original text (hyphens kept), a state name is never a nickname, an all-caps name is title-cased, and a
"Doing Business As" name uses the DBA part. Examples: *Fairview Maple Grove Surgery
Center → Maple Grove*, *Yale New Haven Hospital → New Haven*, *DUKE … Doing Business As:
DUKE UNIVERSITY HOSPITAL → Duke University Hospital*. The system's word (*Stanford*) is a
last resort. A nickname is **kept only if `ILIKE '%nick%'` matches exactly one hospital
name** and is not the full name. Ambiguous candidates are dropped, never guessed. The list
is written to `pt_eval_v5_snapshot.json` so it can be reviewed.

**D2.** These are v3's eight invented services plus six more of the same kind
(`INVENTED_SERVICES`). A service is used only if no MRF description, in any billing class,
contains all of its words of five or more letters (`build_eval_v2.d2_eligible`).
`skips["D2:failed_corpus_check"]` counts the exclusions; "a left-handed colonoscopy" is
excluded on the current snapshot.

**D1 hospital choice** picks a state first and then a hospital, like the seed queues. How
many D1 cases a code yields depends on how many hospitals lack it; common codes give few.

## 6. Validation

### Deterministic (every case, no model)

The builder guarantees these, and `v5_score.deterministic_flags` re-checks them
independently:

* the hospital (B4: the nickname) and the payer appear verbatim; B4 never shows the
  canonical name;
* the plan appears when the key uses one, and a withheld plan is never keyed;
* a code appears if and only if the case states one; a described case contains its lay
  phrase or descriptor;
* there is no dollar figure, and no setting word (v4 never states a setting and the key
  ignores it);
* every answer case has a key.

A flag on a v5 case means the builder broke an invariant, not that a model made a mistake.

### Validator (one LLM call per case)

`v5_score.py` sends `v5_prompts/validator.txt` to an OpenAI-compatible endpoint with
temperature 0 and seed 13. JSON is enforced by the endpoint's `json_schema` response
format. The validator returns:

* **naturalness** 1–5, flags from a fixed list (`template_like`, `awkward_grammar`,
  `garbled_name`, …), and a one-line reason;
* a **read-back** of hospital, insurer, plan and code, compared with the case (match if
  either contains the other, case-folded);
* a **service pick**: the case's code and up to three category neighbours, shown as
  catalog descriptors in a seeded order. Picking a neighbour means the wording does not
  single out the code.

Rules carried over from the paper:

* naturalness below **3** is "low";
* A0, stated-code cases and B3's clinical variant are **floored at 3**, because their
  precise register is intentional; the raw score is kept;
* A2 personas with low recall or high confusion are **exempt** from the faithfulness
  verdict, though it is still recorded.

### Rewrite limits

**v5 does no rewrites.** A rewritten question would stop being v4's template, and the
key would need re-deriving. Low scores are reported, not repaired. If rewriting is
enabled later, the limits are:

* at most **2** attempts, and only when the raw naturalness is below 3;
* never for floored cases;
* the rewrite must keep every stated field **verbatim** and pass the deterministic
  checks again;
* otherwise the template question stays.

## 7. B2 (payer alias): not in v5

B2 is not in v4, so it is not in v5. It was the weakest v3 subtype (21/60): aliases such as
"UHC", "the UPMC plan" and "the hospital's affiliated insurance plan" do not resolve in the
pipeline. If B2 returns, the list in `aliases.py` needs two changes for multi-system data:

* the canonical keys must be matched per hospital, because payer spellings differ by
  system;
* "the hospital's affiliated insurance plan" needs a per-system map (UPMC → UPMC Health
  Plan, and so on), with each alias kept only if it resolves to exactly one payer at that
  hospital.

That is a separate decision.

## 8. Records

| file | content |
|---|---|
| `pt_eval_v5.jsonl` | v3's seven keys in v3's order (`KEY_ORDER`) |
| `pt_eval_v5_meta.jsonl` | v3 fields: `subtype`, `set_id`, `category`, `pivot_code`, `acceptable_cpt`, `plan`, `code_mention`, **`rate`**, `gross`, `cash`, `setting`, `methodology`, `n_rows_total`, plus subtype fields (`persona_*`, `withheld_field`/`missing_slot`, `variant`/`descriptor`, `alias_used`/`alias_source`, `absence_checked_cpt`, `invented_service`, `expected_behavior`). v5 adds `state`, `system`, `hospital_id`, `source_row_id`, `snapshot_sha256`. |
| `pt_eval_v5_targets.jsonl` | v3 target keys plus `intent`, `canonical`, `state`, `system`, `hospital_id` |
| `eval_combined_v5.csv` | v3's ten columns, same order |
| `pt_eval_v5_snapshot.json` | files with sha256 and row counts, seed, codes, generator version, nicknames |
| `pt_eval_v5_skips.json`, `v5_counts.txt` | skips by reason; counts by subtype, mention, behaviour, state and system |
| `v5_quality*.{jsonl,json,md}` | the scorer's per-case output, run record and report; `v5_quality_cache.jsonl` holds every raw response |

**Runner compatibility.** `eval_runner.py` is unchanged. It reads `pt_eval_v2*.jsonl` by
name, and `scripts/run_eval_gce.stage_cases` stages only v3/v4. So `build_eval_v5.py
--stage DIR` writes the runner filenames (cases with `subtype`, targets, meta). Run with
`--dataset DIR --db .cache/mrf_eval_v5.duckdb`. **v5 must be scored against the v5 DB**,
because the old UPMC DB has neither the new hospitals nor the namespaced row ids.

**Identifiers recorded.** Every set records `generator_version` (v5.0.0), the seed, and
the snapshot sha256 with per-file hashes. The quality run records the validator model, HF
revision, served model id, vLLM version, prompt sha256, temperature and seed
(`v5_quality_run.json`, `vllm_version.txt`).

## 9. Validator harness

v5 needs a model only for the quality report, since the questions are templates. The
options weighed:

| option | cost | reproducibility | structured output | verdict |
|---|---|---|---|---|
| **Hermes 4 14B** (`NousResearch/Hermes-4-14B` @ `d6ce765c`, Apache-2.0, 14.8B bf16) served by **vLLM 0.34.0** on a Colab A100, driven by `v5_score.py` | ~13 CU/h; about 3–5 CU for the pilot or the full 480 (mostly install and a ~30 GB download) | open weights pinned by revision; engine version pinned; temperature 0 + seed; every response cached, so the report rebuilds offline byte-for-byte | vLLM `json_schema` guided decoding: parse failures are structurally ruled out | **recommended** |
| API model (the paper's GPT-4.1 / 4.1-mini, or a Claude model) through the same script | about $1 for 480 cases; no GPU | closed weights; snapshot ids get retired; behaviour can drift server-side; needs a key set by the user as an env var | provider JSON-schema modes, reliable | good as a second rater |
| Hermes **Agent** harness (Nous; v0.22.1 installed at `~/.hermes`, `batch_runner.py`) | same model costs, plus agent overhead | built for multi-turn tool-use trajectories; turn count and tool calls vary run to run; it points at a local LM Studio model on the laptop, which is not allowed here | trajectory output that must then be parsed | not a fit for one-shot scoring |

The "plain scripted pipeline" is `v5_score.py` itself; the real choice is which endpoint
it calls.

* **Recommendation:** Hermes 4 14B on vLLM, because the paper needs pinned, open,
  reproducible components and the cost is a few CU.
* **Is a validator needed?** Not for faithfulness: the deterministic layer already
  enforces it on template text. It is needed for naturalness and the read-back, which
  measure how template-like v4-style questions read, a number the paper's own pipeline
  reports.
* No separate generator model is needed, because v5 has no LLM-written questions.

## 10. Reproduce

```bash
python3 eval_code_gen/prepare_eval_v5_db.py --out .cache/mrf_eval_v5.duckdb
python3 eval_code_gen/build_eval_v5.py --db .cache/mrf_eval_v5.duckdb --out-dir eval_dataset/v5 --seed 13
python3 eval_code_gen/v5_score.py --set eval_dataset/v5 --no-llm
python3 eval_code_gen/colab_v5_validate.py --bundle eval_dataset/v5      # then the Colab steps in its docstring
python3 -m pytest eval_code_gen/tests/test_eval_v5.py -q
```

## 11. Known limitations

* **File names are used verbatim**, as in v3 ("Upmcwesternmaryland"). Several new files
  carry legal or all-caps names, for example `DUKE UNIVERSITY HEALTH SYSTEM, INC. Doing
  Business As: DUKE UNIVERSITY HOSPITAL`. Non-B4 questions read stiffly at those
  hospitals; B4 uses the cleaned nickname. A display-name rule for every subtype would
  make hospital resolution part of every case, so it is left as a decision.
* **Hospital-equal weighting** follows the data: a system with many files gets many cases.
  `v5_counts.txt` shows the state and system mix.
* **Cleaning fix (2026-12-17).** The MRF session's step that split `setting = 'both'`
  rows combined columns by position, shifting description, billing_class and setting
  on every non-UPMC hospital's split rows (first seen on Fairview). It was fixed by
  matching columns by name, and all 150 new files were re-cleaned. The run now fails on
  a split row with a billing_class value in setting. The pilot was rebuilt on the
  re-cleaned snapshot. Same-name files are merged (§2).
* **Single-turn only**, as in v3.
