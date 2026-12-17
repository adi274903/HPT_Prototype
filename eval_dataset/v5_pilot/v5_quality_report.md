# v5 quality report

Validator: `none (deterministic checks only)`; prompt sha256 `def956216e9c`; temperature 0, seed 13.

| subtype | n | det. flags | naturalness mean (raw) | < 3 raw | floored | faithful | service pick ok | top validator flags |
|---|---|---|---|---|---|---|---|---|
| A0 | 12 | 0 | – | 0 | 0 | – | – | – |
| A1 | 12 | 0 | – | 0 | 0 | – | – | – |
| A2 | 12 | 0 | – | 0 | 0 | – | – | – |
| B1 | 12 | 0 | – | 0 | 0 | – | – | – |
| B3 | 12 | 0 | – | 0 | 0 | – | – | – |
| B4 | 12 | 0 | – | 0 | 0 | – | – | – |
| D1 | 12 | 0 | – | 0 | 0 | – | – | – |
| D2 | 12 | 0 | – | 0 | 0 | – | – | – |

## Spot check

Three cases per subtype. `key` = row ids in the answer key, `rate` = the seed row's negotiated rate the runner looks for.

| eval_id | state | question | expect | key | rate | nat. | flags / unfaithful fields |
|---|---|---|---|---|---|---|---|
| 29881_000001_A0 | OH | CPT 29881 at MARYMOUNT HOSPITAL INC, AETNA MEDICARE ADVANTAGE: what price did they agree on? | answer | 1 | 3095.56 | – | – |
| 45378_000002_A0 | MN | CPT 45378 at Fairview Health Services, Interlink Transplant: what price did they agree on? | answer | 5 | 2460.0 | – | – |
| 70551_000003_A0 | AK | How much does Providence Health And Services - Washington charge for CPT 70551 under Aetna Active Other Commercial Plan? | answer | 1 | 2628.13 | – | – |
| 29881_000013_A1 | WY | What does Banner Wyoming Medical Center charge for CPT 29881 (knee scope surgery taking out one meniscus) under WyoBlue Advantage Medicare Advantage (PPO)? | answer | 1 | 3443.16 | – | – |
| 45378_000014_A1 | WA | What does Overlake Medical Center & Clinics charge for a colonoscopy where they just look around, no biopsy under Cigna Oap Other Commercial Plan? | answer | 1 | 4614.0 | – | – |
| 70551_000015_A1 | OH | CPT 70551 (an MRI of my brain without contrast) at CLEVELAND CLINIC CHILDREN'S HOSPITAL FOR REHABILITATION with UNITED Managed Medicaid: what price did they agree on? | answer | 1 | 399.93 | – | – |
| 29881_000025_A2 | WV | I need to know about CPT 29881 (knee scope surgery taking out one meniscus) at West Virginia University Hospitals, Inc.. My coverage is Buckeye OH Medicare Advantage All Plans. What will that cost me? | answer | 7 | 3306.92 | – | – |
| 45378_000026_A2 | IN | I am honestly a bit panicked about this. I need to know about a colonoscopy where they just look around, no biopsy at Parkview Noble Hospital (I might have the name a bit off). My coverage is Managed Health Services Exchange. What will that cost me? Sorry, I mix up the medical words. | answer | 1 | 1328.27 | – | – |
| 70551_000027_A2 | CT | So I have a long story but the short version is this: I would like to establish about CPT 70551 (an MRI of my brain without contrast) at State of Connecticut. My coverage is UNITED HEALTH CARE All Products. What is the negotiated rate for that? | answer | 1 | 386.75 | – | – |
| 29881_000037_B1 | – | I'm on UnitedHealthCare Medicare Managed Care Plan and need CPT 29881 (knee scope surgery taking out one meniscus) — what's the agreed price? | clarify | 0 | – | – | – |
| 45378_000038_B1 | – | A colonoscopy where they just look around, no biopsy at University of Kentucky Hospital on my Anthem HMO Exchange plan — what's the negotiated rate? | clarify | 0 | – | – | – |
| 70551_000039_B1 | VT | How much is CPT 70551 (an MRI of my brain without contrast) at Porter Hospital Inc with MVP? I can't remember which of their plans I'm on. | answer | 2 | 1737.59 | – | – |
| 29881_000049_B3 | SC | What will CPT 29881 (knee scope surgery taking out one meniscus) cost me at MUSC Medical Center with Bcbs State Other Commercial Plan? | answer | 1 | 3543.48 | – | – |
| 45378_000050_B3 | NH | Mary Hitchcock Memorial Hospital is billing colonoscopy, flexible; diagnostic to MVP MVP - Medicare Advantage. What's the agreed price? | answer | 1 | 1040.67 | – | – |
| 70551_000051_B3 | RI | What will CPT 70551 (an MRI of my brain without contrast) cost me at Rhode Island Hospital with Bcbs Ppo? | answer | 1 | 422.29 | – | – |
| 29881_000061_B4 | PA | I'm booked at Wellsboro for CPT 29881 (knee scope surgery taking out one meniscus). My plan is UPMC Work Partners Workers Comp. | answer | 1 | 1862.21 | – | – |
| 45378_000062_B4 | NC | I'm booked at Duke Health Lake Norman Hospital for a colonoscopy where they just look around, no biopsy. My plan is BCBS Managed Medicaid. | answer | 1 | 465.34 | – | – |
| 70551_000063_B4 | NY | How much is CPT 70551 (an MRI of my brain without contrast) at Chautauqua with MagnaCare No Fault? | answer | 2 | 852.75 | – | – |
| 29881_000073_D1 | RI | What does Emma Pendleton Bradley Hospital charge for CPT 29881 (knee scope surgery taking out one meniscus)? I don't see my plan listed. | abstain | 0 | – | – | – |
| 45378_000074_D1 | MO | Does St. Louis Children's at Cox Health have a negotiated rate for a colonoscopy where they just look around, no biopsy? I can't find it anywhere. | abstain | 0 | – | – | – |
| 70551_000075_D1 | AK | What does City of Seward charge for CPT 70551 (an MRI of my brain without contrast)? I don't see my plan listed. | abstain | 0 | – | – | – |
| NONE_000085_D2 | VT | What does University of Vermont Medical Center Inc charge for a subdermal rib recalibration? | abstain | 0 | – | – | – |
| NONE_000086_D2 | MN | What does Fairview Maple Grove Surgery Center charge for a reverse-gravity spine scan? | abstain | 0 | – | – | – |
| NONE_000087_D2 | MT | What does Billings Clinic Broadwater charge for a left-handed colonoscopy? | abstain | 0 | – | – | – |
