# v5 quality report

Validator: `none (deterministic checks only)`; prompt sha256 `def956216e9c`; temperature 0, seed 13.

| subtype | n | det. flags | naturalness mean (raw) | < 3 raw | floored | faithful | service pick ok | top validator flags |
|---|---|---|---|---|---|---|---|---|
| A0 | 150 | 0 | – | 0 | 0 | – | – | – |
| A1 | 150 | 0 | – | 0 | 0 | – | – | – |
| A2 | 150 | 0 | – | 0 | 0 | – | – | – |
| B1 | 150 | 0 | – | 0 | 0 | – | – | – |
| B3 | 150 | 0 | – | 0 | 0 | – | – | – |
| B4 | 150 | 0 | – | 0 | 0 | – | – | – |
| D1 | 150 | 0 | – | 0 | 0 | – | – | – |
| D2 | 150 | 0 | – | 0 | 0 | – | – | – |

## Spot check

Three cases per subtype. `key` = row ids in the answer key, `rate` = the seed row's negotiated rate the runner looks for.

| eval_id | state | question | expect | key | rate | nat. | flags / unfaithful fields |
|---|---|---|---|---|---|---|---|
| 74178_000001_A1 | MD | CPT 74178 (a CT of my abdomen and pelvis without contrast then with contrast) at Upmcwesternmaryland with All Payer - Maryland All Plans: what price did they agree on? | answer | 2 | 353.0 | – | – |
| 27486_000002_A1 | AL | I need a revision or replacement of my knee joint at St. Vincent’s East. My insurance is Cigna Commercial — what's the negotiated rate? | answer | 1 | 10926.0 | – | – |
| 44392_000003_A1 | AK | CPT 44392 (a colonoscopy through my stoma to take a polyp off) at Providence Health And Services - Washington with Aetna Retirees Other Commercial Plan: what price did they agree on? | answer | 2 | 5084.91 | – | – |
| 29862_000151_A2 | FL | I need to know about CPT 29862 (hip scope surgery with debridement) at UF Health. My coverage is Aetna Managed Medicaid. What will that cost me? | answer | 1 | 5745.58 | – | – |
| 97116_000152_A2 | ND | I am honestly a bit panicked about this. I need to know about gait training, fifteen minutes at Altru Hospital Devils Lake (I might have the name a bit off). My coverage is Aetna All Commercial Plans. What will that cost me? Sorry, I mix up the medical words. | answer | 2 | 51.95 | – | – |
| 27134_000153_A2 | PA | So I have a long story but the short version is this: I would like to establish about CPT 27134 (a hip revision of the thigh-side part only) at Upmc Wellsboro. My coverage is UPMC Work Partners Workers Comp. What is the negotiated rate for that? | answer | 1 | 6363.81 | – | – |
| 77054_000301_B1 | – | How much is CPT 77054 (a ductogram of several breast ducts) with SelectHealth Medicaid? | clarify | 0 | – | – | – |
| 45389_000302_B1 | – | A colonoscopy where they leave a stent inside at ChristianaCare on my Medicare Managed Care Plan plan — what's the negotiated rate? | clarify | 0 | – | – | – |
| 70553_000303_B1 | VT | What does Central Vermont Medical Center Inc charge for CPT 70553 (an MRI of my brain without contrast and then with contrast) under Capital District Physicians' Health Plan? My plan tier is somewhere in the portal. | answer | 1 | 4548.02 | – | – |
| 27130_000451_B3 | KY | I'm getting CPT 27130 (a total hip replacement) at University of Kentucky Hospital. My plan is UnitedHealthCare Medicare Managed Care Plan — what's the rate? | answer | 1 | 12789.08 | – | – |
| 45378_000452_B3 | WA | Overlake Medical Center & Clinics is billing colonoscopy, flexible; diagnostic to Blue Cross Premera Heritage Prime Other Commercial Plan. What's the agreed price? | answer | 1 | 2482.41 | – | – |
| 44391_000453_B3 | ME | What will CPT 44391 (a colonoscopy through my stoma to stop bleeding) cost me at Acadia Hospital with Wellcare MCR Advantage? | answer | 1 | 1163.99 | – | – |
| 80069_000601_B4 | ME | How much is CPT 80069 (a renal function panel for my kidneys) at Sebasticook with Aetna Commercial? | answer | 5 | 76.5 | – | – |
| 43237_000602_B4 | SC | How much is an ultrasound scope just of my esophagus at MUSC with Bcbs Employee? | answer | 1 | 658.67 | – | – |
| 43238_000603_B4 | TN | Vanderbilt Coffee quoted me a price for CPT 43238 (an upper scope with ultrasound and a fine needle sample) under UnitedHealthCare HCA, Inc. Other Commercial Plan — is that the negotiated rate? | answer | 1 | 2104.0 | – | – |
| 44388_000751_D1 | RI | What does Emma Pendleton Bradley Hospital charge for CPT 44388 (a colonoscopy through my stoma where they just look)? I don't see my plan listed. | abstain | 0 | – | – | – |
| 43249_000752_D1 | WV | What does Jefferson Medical Center  charge for an upper scope where they stretch my esophagus less than 30 mm? I don't see my plan listed. | abstain | 0 | – | – | – |
| 29862_000753_D1 | MT | What does Stillwater Billings Clinic charge for CPT 29862 (hip scope surgery with debridement)? I don't see my plan listed. | abstain | 0 | – | – | – |
| NONE_000901_D2 | PA | Is there a negotiated rate at Upmc Presbyterian Shadyside for a lung detox scope? | abstain | 0 | – | – | – |
| 27445_000902_D2 | GA | What's the negotiated rate for CPT 27445 (a knee revision with a new revision implant) at DECATUR HEALTH RESOURCE, INC. with my GEICO car insurance? | abstain | 0 | – | – | – |
| NONE_000903_D2 | WI | What does Beaver Dam Hospital, Inc. charge for a heart chakra ultrasound? | abstain | 0 | – | – | – |
| 97162_001051_A0 | WA | What's the negotiated rate for CPT 97162 at Overlake Medical Center & Clinics with Molina Exchange? | answer | 1 | 181.62 | – | – |
| 29883_001052_A0 | NY | How much does Mount Sinai Behavioral Health Center charge for CPT 29883 under United Healthcare Commercial? | answer | 1 | 14374.0 | – | – |
| 27446_001053_A0 | ME | How much does Acadia Hospital charge for CPT 27446 under Anthem MCR Advantage? | answer | 1 | 12453.02 | – | – |
