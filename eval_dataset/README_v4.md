# Price-transparency eval set — v4

v4 is **v3 minus four subtypes**: `A3`, `B2`, `C1`, `C2`. 480 cases instead of 720, nothing
else changed. Every v4 record is the original v3 line, byte for byte — this set was filtered,
not regenerated — so a v4 run stays directly comparable with a v3 run on the cases they share,
and every `ground_truth_row_id` keeps the meaning it had in v3.

| file | what it is |
| --- | --- |
| `pt_eval_v4.jsonl` | 480 questions, the same seven keys as v2/v3 |
| `pt_eval_v4_meta.jsonl` | per-case generation facts (subtype, code, mention, plan, persona, alias), copied from v3 |
| `pt_eval_v4_targets.jsonl` | the answer key, one expected value per step, copied from v3 |
| `eval_combined_v4.csv` | flat export, same ten columns and column order as v3 |
| `v4_counts.txt` | counts printout |

Build: `python3 eval_code_gen/build_eval_v4.py` — no arguments, no DuckDB, idempotent.
Tests: `python3 -m pytest eval_code_gen/tests/test_eval_v4.py -q`.

---

## What was dropped, and what that costs

| dropped | n | what it tested | untested in v4 |
| --- | --- | --- | --- |
| `A3` | 60 | persona + plain-language framing ("I'm a …", deductible talk) | whether a persona-flavoured question still resolves to the right code |
| `B2` | 60 | colloquial wording ("UPMC's own plan") | robustness to consumer phrasing |
| `C1` | 60 | two hospitals, which is cheaper | cross-hospital comparison |
| `C2` | 60 | two plans at one hospital, compare | cross-plan comparison |

Everything the remaining eight subtypes test is unchanged: direct code-only questions (`A0`),
terse baseline (`A1`), hedging/verbose (`A2`), missing-hospital clarification (`B1`), bill
wording (`B3`), quoted-price verification (`B4`), and the two abstention families (`D1` real
code with no matching row, `D2` nonsense procedure).

## What v4 contains

| subtype | n | expected behaviour |
| --- | --- | --- |
| A0 | 60 | answer |
| A1 | 60 | answer |
| A2 | 60 | answer |
| B1 | 60 | 15 answer / 45 clarify |
| B3 | 60 | answer |
| B4 | 60 | answer |
| D1 | 60 | abstain |
| D2 | 60 | abstain |

Totals: **315 answer / 45 clarify / 120 abstain**. 315 cases carry ground-truth row ids
(656 ids); the 165 clarify + abstain cases carry none, as in v3.

## Invariants (enforced by the tests)

1. 480 cases, eight subtypes, 60 each; none of the dropped four.
2. Case key order identical to v3 (`eval_id`, `eval_query`, `ground_truth_codes`,
   `ground_truth_code_MRF`, `ground_truth_row_ids`, `ground_truth_hospital_name`,
   `ground_truth_insurance_provider`) — a v3 consumer reads v4 unchanged.
3. `eval_id` values are untouched, so `27134_000001_A1` is the same case in v3 and v4.
4. Every line in `pt_eval_v4*.jsonl` is byte-identical to its v3 counterpart.
5. Nothing beyond the four subtypes was dropped: the other 240 removed lines are exactly
   `A3`, `B2`, `C1`, `C2`.
6. Row ids appear exactly on the answered cases, never on clarify/abstain.
7. `eval_combined_v4.csv` has v3's header, 480 rows, and the same ids as the jsonl.

## Provenance

Source: `pt_eval_v3.jsonl` / `pt_eval_v3_meta.jsonl` / `pt_eval_v3_targets.jsonl` /
`eval_combined_v3.csv` at commit `2fe51ae` ("eval: add A0, 60 direct-CPT questions"), i.e. the
720-case v3. Re-running `build_eval_v4.py` against a different v3 will produce a different v4
— the tests fail if the drop set or the counts drift.

Scoring: `eval_code_gen/score_run.py` identifies the set by id coverage across
`v4` → `v3` → `v2` rather than by row count, because a 480-case run is no longer "more than
620 ids".
