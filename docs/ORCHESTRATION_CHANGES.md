# Orchestration changes on `eval-fixes-v4`

What changed in the question → price pipeline between `main` (74d09a7, 2026-12-04)
and `eval-fixes-v4`, and what each change bought on the eval. Every rule below runs
in both `pipeline.py` (the app) and `eval_runner.py` (the eval), unless noted.

## Results

Answer accuracy is the v4 report's outcome rule. An answer case counts as correct
when the key code is picked, the returned rows hold the asked plan's negotiated rate,
and every $ in the answer lies within the returned rates. A clarify or abstain case
counts as correct when the answer quotes no price. MedGemma 2 E4B, MedTE + Qdrant,
A100, greedy decoding.

| Run | Code | Set | Answer accuracy | A0 |
|---|---|---|---|---|
| Baseline | `main` | v4 (480) | 412/480 = 85.8% | |
| it2 | b634d60 | v4 | 462/480 = 96.2% | 60/60 |
| prompts | ba4c352 | v4 | 468/480 = 97.5% | 60/60 |
| it3 | 0cb8d98 | v3 (720) | 664/720 = 92.2% | 60/60 |
| it3, the v4 cases | 0cb8d98 | v4 subset | **476/480 = 99.2%** | 60/60 |

it3 by subtype: A0 60, A1 60, A2 57, A3 54, B1 60, **B2 21**, B3 60, B4 60,
C1 57, C2 56, D1 59, D2 60 (each out of 60). Each run file was rescored three
ways: the stored label, `answer_outcome`, and an inline copy of the rule. All
three agree on every case.

## The flow now

New steps are marked ★.

```mermaid
flowchart TD
    Q[Question] --> I[Intent]
    I --> X[Extract: procedure, hospital, payer]
    X --> R["Resolve names to the price file<br/>★ payer with plan attached, shared 'UPMC' ignored<br/>★ payer filed as hospital moved back<br/>★ hospital / payer read from the question when none resolves"]
    R --> T{Code in the question?}
    T -- "typed code in the index" --> S[stated_code: price it directly]
    T -- "★ quotes a priced code's 4+ word descriptor" --> D[stated_description: price it directly]
    T -- no --> RET[MedTE search, priced codes only]
    RET --> P[Model proposes codes blind]
    P --> M["Merge search + proposal<br/>★ + priced family siblings (same 3-word stem, ±20)"]
    M --> DEC["Decide<br/>★ JSON retry when the reply has no JSON (eval runner)"]
    DEC --> G["Guards (no price for a non-procedure)<br/>★ proposal named none and the pick leaves words unexplained<br/>★ a procedure word no billing text uses<br/>★ a hyphenated word whose halves no billing text pairs (standing-wave)"]
    G --> V["Adjust<br/>★ without-then-with contrast pair → the combined code<br/>★ guidance add-on dropped beside its procedure"]
    S --> H
    D --> H
    V --> H{"★ Hospital known?"}
    H -- no --> ASK[Ask which hospital, no price]
    H -- yes --> SQL[SQL: codes × hospital × payer]
    SQL --> A[Answer from the returned rows only]
```

## What changed, by stage

**Name resolution** (`vocabulary.py`). A payer with its plan attached resolves to
the longest payer it opens with: "Aetna of PA Medicare" → Aetna of PA. Fuzzy
matching skips the word every hospital shares, so "UPMC Emergent" no longer snaps
to Upmc Somerset. A payer the model filed as the hospital moves back to payers.
When nothing resolves, the hospital and payer are read from the question text
itself. This fixed most of the original hospital misses and the one A0 miss
("First Health Commercial").

**Routing.** Typed codes already skipped the model on `main`. New: a question that
quotes a priced code's index descriptor word for word ("revision or replacement,
knee joint") routes the same way. On the 720 questions this matched 30 times, all
30 the key code. Unpriced codes are excluded because retired lookalikes (97001,
97002) carry the same words.

**Candidates** (`mrf_codes.py`). The search ranks whole descriptors, so it often
returns a neighbour of the right variant: 71048 (4 views) for "one front view",
never 71045. The candidate list now adds priced codes from the same descriptor
family, so the decision can see the variant it needs.

**Decision.** In the eval runner (the app's engine has no retry yet), a reply with no JSON gets one retry that starts the reply at `{`
(propose recovered 170 times and decide 96 times on it3, with 0 parse failures
left). Prompt changes:
- variants differ in views, contrast, side, and screening vs diagnostic;
- "upper scope" is an EGD;
- keep how a procedure is done and with what;
- never substitute a related code or add a second one to cover a missing part.

**Guards against pricing a procedure that does not exist** (`code_support.py`).
D2 asks about invented procedures. Before these guards, MedGemma snapped them to
the nearest real code and quoted its price. There are three checks, and any one
of them drops the code:
1. The model's blind proposal named no code, and the pick's descriptions leave a
   word of the procedure unexplained.
2. A procedure word appears in no index descriptor or billing description
   ("left-handed").
3. A hyphenated word's two halves never appear together in one billing description
   ("standing-wave"). Laterality words ("thigh-side") are skipped.

On the first 2026-12-17 run, 32 of the 60 D2 questions got a price quoted. On it3 all 60 get no price.

**Adjustments.** If the question asks for without-then-with contrast and the model
returns the two single-phase codes, they are swapped for the combined code
(70551 + 70552 → 70553). An imaging-guidance code picked beside a procedure is
dropped, so the guidance fee is never quoted as the procedure's price.

**No hospital, no price.** A code with no resolvable hospital now gets "which
hospital?" back, instead of a spread of every hospital's rates. This fixed 15 of
the B1 clarify misses.

**Eval runner.** It now prints ANSWER ACCURACY using the same rule as the v4
report. It found 0 disagreements against the report's Dec 4 labels. Entity scoring
compares the label text, where it used to compare the CPT code; NER had read 0.0
on every earlier run. Reruns resume from the saved cases (`fresh=False`).

## What is still wrong (it3)

- **B2, payer aliases: 21/60.** 35 cases pick the right code but return none of the
  asked plan's rows. The aliases "UPMC plan", "United community plan" and
  "the hospital's affiliated insurance plan" don't resolve to the file's payer
  names. This is a name-resolution fix in our code, not a model limit.
- **A3: 54/60.** Six code misses on long questions in which the asker describes
  themselves.
- **C1/C2: 57 and 56.** Seven code misses.
- **Model misses that rules can't fix without fitting the eval:** 29875 "limited
  lining removal" and 77067 (picked the retired 77057). A rule preferring the
  consensus code fixed 77067 but broke 6 correct answers in replay, so it was
  dropped.

## Running it

On Colab: `notebooks/HPT_eval_colab.ipynb` with `BRANCH = "eval-fixes-v4"`, or
the RUN ME cell that drives repo cells 1 and 3–7, with `EVAL_SET` set to `"v3"`
or `"v4"` and a new `ITER` for each run. The cell refuses to overwrite an `ITER`
that already has results. Results go to Drive `hpt_eval/` and
`gs://data-517604-kw-exports/hpt_eval/`.
