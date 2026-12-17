# v5 quality report

Validator: `none (deterministic checks only)`; prompt sha256 `def956216e9c`; temperature 0, seed 13.

| subtype | n | det. flags | naturalness mean (raw) | < 3 raw | floored | faithful | service pick ok | top validator flags |
|---|---|---|---|---|---|---|---|---|
| A0 | 150 | 0 | – | 0 | 0 | – | – | – |
| A1 | 150 | 0 | – | 0 | 0 | – | – | – |
| A2 | 150 | 0 | – | 0 | 0 | – | – | – |
| B1 | 150 | 1 | – | 0 | 0 | – | – | – |
| B3 | 150 | 0 | – | 0 | 0 | – | – | – |
| B4 | 150 | 0 | – | 0 | 0 | – | – | – |
| D1 | 150 | 0 | – | 0 | 0 | – | – | – |
| D2 | 150 | 0 | – | 0 | 0 | – | – | – |

## Spot check

Three cases per subtype. `key` = row ids in the answer key, `rate` = the seed row's negotiated rate the runner looks for.

| eval_id | state | question | expect | key | rate | nat. | flags / unfaithful fields |
|---|---|---|---|---|---|---|---|
| 29862_000001_A1 | CO | CPT 29862 (hip scope surgery with debridement) at GOOD SAMARITAN MEDICAL CENTER, LLC DBA with KAISER PERM HMO KAISER HMO EXCHANGE PLAN: what price did they agree on? | answer | 1 | 5838.0 | – | – |
| 45386_000002_A1 | TN | A colonoscopy where they stretch a narrow spot with a balloon at Vanderbilt University Medical Center with Aetna TN Preferred PPO: what price did they agree on? | answer | 1 | 3131.0 | – | – |
| 29874_000003_A1 | FL | I need CPT 29874 (knee scope surgery to take out a loose piece) at University of Florida Health in Jacksonville. My insurance is HUMANA Medicare Adv PPO — what's the negotiated rate? | answer | 2 | 3451.05 | – | – |
| 45381_000151_A2 | ME | I need to know about CPT 45381 (a colonoscopy where they inject something into the colon wall) at Sebasticook Valley Health. My coverage is Anthem Enhanced Pathways. What will that cost me? | answer | 1 | 4234.18 | – | – |
| 97161_000152_A2 | NM | I am honestly a bit panicked about this. I need to know about a low complexity physical therapy evaluation at University of New Mexico Hospital (I might have the name a bit off). My coverage is Blue Cross Blue Shield of NM Medicare Advantage. What will that cost me? Sorry, I mix up the medical words. | answer | 10 | 94.11 | – | – |
| 74178_000153_A2 | TN | So I have a long story but the short version is this: I would like to establish about CPT 74178 (a CT of my abdomen and pelvis without contrast then with contrast) at Vanderbilt Coffee Hospital, LLC. My coverage is BCBS Network P Other Commercial Plan. What is the negotiated rate for that? | answer | 1 | 720.4 | – | – |
| 44405_000301_B1 | – | I'm on Albuquerque Public Schools Commercial and need CPT 44405 (a colonoscopy where they widen a narrowed spot) — what's the agreed price? | clarify | 0 | – | – | – |
| 29856_000302_B1 | – | Surgical scope of my tibiofibular joint at MUSC Medical Center on my Employee plan — what's the negotiated rate? | clarify | 0 | – | – | – |
| 44393_000303_B1 | NV | How much is CPT 44393 (a colonoscopy through my stoma to take a growth off) at Renown South Meadows Medical Center with Anthem Blue Cross and Blue Shield? I can't remember which of their plans I'm on. | answer | 2 | 411.33 | – | – |
| 77065_000451_B3 | CO | What will CPT 77065 (a diagnostic mammogram of one breast) cost me at GOOD SAMARITAN MEDICAL CENTER, LLC DBA with CIGNA CIGNA PPO? | answer | 2 | 481.95 | – | – |
| 74181_000452_B3 | MT | Stillwater Billings Clinic is billing magnetic resonance imaging, abdomen; without contrast material(s) to Bcbs Mt Ppo. What's the agreed price? | answer | 1 | 314.68 | – | – |
| 77052_000453_B3 | NY | What will CPT 77052 (computer-aided detection added to a screening mammogram) cost me at The Mount Sinai Hospital with Empire PPO? | answer | 2 | 8.49 | – | – |
| 29885_000601_B4 | UT | Intermountain Health Alta View Hospital quoted me a price for CPT 29885 (knee scope surgery drilling into the bone for osteochondritis) under SelectHealth Commercial — is that the negotiated rate? | answer | 2 | 2088.57 | – | – |
| 97110_000602_B4 | WI | How much is therapeutic exercise, fifteen minutes of it at Beaver Dam with Coventry Workers Comp? | answer | 4 | 138.24 | – | – |
| 29876_000603_B4 | IN | Noble quoted me a price for CPT 29876 (knee scope surgery with a major lining removal) under Bcbs Anthem Exchange — is that the negotiated rate? | answer | 1 | 5192.71 | – | – |
| 29884_000751_D1 | NY | Does Upmc Chautauqua have a negotiated rate for CPT 29884 (knee scope surgery to cut adhesions loose)? I can't find it anywhere. | abstain | 0 | – | – | – |
| 27488_000752_D1 | CA | What does Sutter Medical Center, Sacramento charge for removal of my knee implant? I don't see my plan listed. | abstain | 0 | – | – | – |
| 71034_000753_D1 | KS | What does Stormont Vail Health Flint HIlls, LLC charge for CPT 71034 (a chest x-ray with four or more views plus fluoroscopy)? I don't see my plan listed. | abstain | 0 | – | – | – |
| NONE_000901_D2 | AK | Is there a negotiated rate at Alaska Specialty Hospital LLC for a heel sonic polishing? | abstain | 0 | – | – | – |
| 80048_000902_D2 | OH | What's the negotiated rate for CPT 80048 (a basic metabolic panel with total calcium) at MARYMOUNT HOSPITAL INC with my GEICO car insurance? | abstain | 0 | – | – | – |
| NONE_000903_D2 | AL | Is there a negotiated rate at St. Vincent’s Chilton for a pelvic sound recalibration? | abstain | 0 | – | – | – |
| 70555_001051_A0 | WA | How much does Overlake Medical Center & Clinics charge for CPT 70555 under Molina Exchange? | answer | 1 | 498.73 | – | – |
| 29862_001052_A0 | CA | How much does UCSF Langely Porter Psychiatic Hospital charge for CPT 29862 under Blue Shield Medicare Managed Care Plan? | answer | 1 | 13268.28 | – | – |
| 43250_001053_A0 | IA | How much does State University of Iowa charge for CPT 43250 under Aetna Medicare Advantage? | answer | 1 | 1844.72 | – | – |
