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
| 29881_000001_A1 | NV | What does Renown Regional Medical Center charge for CPT 29881 (knee scope surgery taking out one meniscus) under Molina Healthcare of Nevada PPO_HMO_EPO? | answer | 1 | 8386.98 | – | – |
| 45378_000002_A1 | WV | What does West Virginia University Hospitals, Inc. charge for a colonoscopy where they just look around, no biopsy under UPMC For Kids CHIP? | answer | 2 | 198.55 | – | – |
| 70551_000003_A1 | ND | I need CPT 70551 (an MRI of my brain without contrast) at Altru Hospital Devils Lake. My insurance is Bcbs Blueplus Of Mn All Commercial Plans — what's the negotiated rate? | answer | 1 | 438.0 | – | – |
| 29881_000013_A2 | IN | I need to know about CPT 29881 (knee scope surgery taking out one meniscus) at Parkview Noble Hospital. My coverage is Bcbs Anthem Exchange. What will that cost me? | answer | 1 | 5192.71 | – | – |
| 45378_000014_A2 | CO | I am honestly a bit panicked about this. I need to know about a colonoscopy where they just look around, no biopsy at GOOD SAMARITAN MEDICAL CENTER, LLC DBA (I might have the name a bit off). My coverage is CIGNA CIGNA INDEMNITY. What will that cost me? Sorry, I mix up the medical words. | answer | 1 | 4283.0 | – | – |
| 70551_000015_A2 | PA | So I have a long story but the short version is this: I would like to establish about CPT 70551 (an MRI of my brain without contrast) at Upmc Muncy. My coverage is United Healthcare Commercial. What is the negotiated rate for that? | answer | 2 | 2733.95 | – | – |
| 29881_000025_B1 | – | I'm on Anthem Health Plans of NH Anthem PPO and need CPT 29881 (knee scope surgery taking out one meniscus) — what's the agreed price? | clarify | 0 | – | – | – |
| 45378_000026_B1 | – | What does Kershaw Medical Center charge for a colonoscopy where they just look around, no biopsy on my Blueessentials Exchange plan? I can't find my card. | clarify | 0 | – | – | – |
| 70551_000027_B1 | FL | What does University of Florida Health in Jacksonville charge for CPT 70551 (an MRI of my brain without contrast) under Novanet? My plan tier is somewhere in the portal. | answer | 1 | 4023.64 | – | – |
| 29881_000037_B3 | DE | What will CPT 29881 (knee scope surgery taking out one meniscus) cost me at ChristianaCare with Bcbs Highmark All Commercial Plans? | answer | 1 | 5217.1 | – | – |
| 45378_000038_B3 | WI | For colonoscopy, flexible; diagnostic at Beaver Dam Hospital, Inc. under Anthem BCBS of WI PPO, what is the negotiated amount? | answer | 1 | 5682.0 | – | – |
| 70551_000039_B3 | IA | What will CPT 70551 (an MRI of my brain without contrast) cost me at State University of Iowa with Oscar Health Commercial? | answer | 4 | 3051.72 | – | – |
| 29881_000049_B4 | RI | I'm booked at The Miriam for CPT 29881 (knee scope surgery taking out one meniscus). My plan is Bcbs Ppo. | answer | 1 | 6982.72 | – | – |
| 45378_000050_B4 | ME | I'm booked at Sebasticook for a colonoscopy where they just look around, no biopsy. My plan is Aetna Commercial. | answer | 1 | 4000.0 | – | – |
| 70551_000051_B4 | WA | I'm booked at Overlake for CPT 70551 (an MRI of my brain without contrast). My plan is Cigna Localplus Other Commercial Plan. | answer | 1 | 684.51 | – | – |
| 29881_000061_D1 | WY | What does Washakie Medical Center charge for CPT 29881 (knee scope surgery taking out one meniscus)? I don't see my plan listed. | abstain | 0 | – | – | – |
| 45378_000062_D1 | KS | Does Stormont Vail Health Flint HIlls, LLC have a negotiated rate for a colonoscopy where they just look around, no biopsy? I can't find it anywhere. | abstain | 0 | – | – | – |
| 70551_000063_D1 | AZ | Does Banner Behavioral Health Hospital have a negotiated rate for CPT 70551 (an MRI of my brain without contrast)? I can't find it anywhere. | abstain | 0 | – | – | – |
| NONE_000073_D2 | CA | Is there a negotiated rate at Sutter Tracy Community Hospital for a full-body ozone rinse? | abstain | 0 | – | – | – |
| NONE_000074_D2 | NJ | Is there a negotiated rate at HMH CARRIER BEHAVIORAL HEALTH INC for a bilateral cranio-massage? | abstain | 0 | – | – | – |
| NONE_000075_D2 | AR | Is there a negotiated rate at UAMS Health Benton-Bryant for a magnetic sinus realignment? | abstain | 0 | – | – | – |
| 29881_000085_A0 | OH | What's the negotiated rate for CPT 29881 at MARYMOUNT HOSPITAL INC with DEVOTED HEALTH MEDICARE ADVANTAGE? | answer | 1 | 3095.56 | – | – |
| 45378_000086_A0 | DE | CPT 45378 at ChristianaCare, Bcbs Highmark Wholecare Medicare Managed Care Plan: what price did they agree on? | answer | 1 | 1105.43 | – | – |
| 70551_000087_A0 | WV | How much does West Virginia University Hospitals, Inc. charge for CPT 70551 under Wellpoint West Virginia Mgd MCaid? | answer | 2 | 52.25 | – | – |
