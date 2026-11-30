"""v3 curation layer: code-specific wording, acceptable-code groups, PatientSim personas.

Everything here is hand-curated on purpose. The v2 generator chose wording at the
*category* level ("a colonoscopy"), which is why only 27 of 534 CPT questions named
their own code and why a reasonable pick could still score zero. v3 asks about one
code at a time, so every scored question has to point at exactly that code:

  stated     the code itself appears in the question  ("CPT 45378")
  described  a phrase that only that code satisfies   ("a colonoscopy where they take a biopsy")

ACCEPTABLE groups exist only where the wording names an *outcome* rather than a
technique ("they snare off a polyp" vs "they remove a polyp another way"). Where the
phrase pins a qualifier (with/without contrast, unilateral/bilateral, limited/major)
the group is a singleton and the pipeline has to return that exact code.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

# ── code-specific lay wording ───────────────────────────────────────────────
# key = CPT code; value = what a patient would say. The clinical phrase is the
# catalog descriptor (real file text), so only the patient voice is curated here.
CPT_LAY: Dict[str, str] = {
    # COLONOSCOPY — native colon
    "45378": "a colonoscopy where they just look around, no biopsy",
    "45379": "a colonoscopy to take out something I swallowed",
    "45380": "a colonoscopy where they take a tiny sample of the lining",
    "45381": "a colonoscopy where they inject something into the colon wall",
    "45382": "a colonoscopy to stop bleeding inside my colon",
    "45384": "a colonoscopy where they snare a growth off the colon wall",
    "45385": "a colonoscopy where they take a growth off without the snare",
    "45386": "a colonoscopy where they stretch a narrow spot with a balloon",
    "45388": "a colonoscopy where they burn away a growth",
    "45389": "a colonoscopy where they leave a stent inside",
    "45390": "a colonoscopy where they cut a growth out of the wall",
    "45391": "a colonoscopy with an ultrasound probe on the scope",
    "45392": "a colonoscopy with ultrasound and a needle sample",
    "45393": "a colonoscopy to let the pressure out and leave a tube",
    "45398": "a colonoscopy where they band my hemorrhoids",
    # COLONOSCOPY — through a stoma
    "44388": "a colonoscopy through my stoma where they just look",
    "44389": "a colonoscopy through my stoma with a tiny sample taken",
    "44390": "a colonoscopy through my stoma to take out something I swallowed",
    "44391": "a colonoscopy through my stoma to stop bleeding",
    "44392": "a colonoscopy through my stoma to take a polyp off",
    "44393": "a colonoscopy through my stoma to take a growth off",
    "44394": "a colonoscopy through my stoma where they snare a growth",
    "44397": "a colonoscopy through my stoma where they tattoo the spot",
    "44401": "a colonoscopy where they burn a growth off",
    "44402": "a colonoscopy where they place a stent",
    "44403": "a colonoscopy where they cut a growth away",
    "44404": "a colonoscopy with an injection",
    "44405": "a colonoscopy where they widen a narrowed spot",
    "44406": "a colonoscopy with an ultrasound inside",
    "44407": "a colonoscopy where they use a needle to sample tissue",
    "44408": "a colonoscopy to release pressure from the colon",
    # EGD
    "43235": "an upper scope where they brush cells off the lining",
    "43236": "an upper scope where they inject the stomach wall",
    "43237": "an ultrasound scope just of my esophagus",
    "43238": "an upper scope with ultrasound and a fine needle sample",
    "43239": "an upper scope where they take a biopsy of the stomach lining",
    "43240": "an upper scope where they drain a cyst through the stomach wall",
    "43241": "an upper scope where they put a feeding tube in",
    "43242": "an upper scope with an ultrasound probe and needle aspiration",
    "43243": "an upper scope where they inject to stop variceal bleeding",
    "43244": "an upper scope where they band the varices",
    "43245": "an upper scope where they stretch a stricture open",
    "43246": "an upper scope where they place a gastrostomy tube",
    "43247": "an upper scope to pull out something I swallowed",
    "43248": "an upper scope where they pass a guide wire",
    "43249": "an upper scope where they stretch my esophagus less than 30 mm",
    "43250": "an upper scope where they cauterize a tumor or polyp",
    "43251": "an upper scope where they snare off a growth",
    "43252": "an upper scope with optical endomicroscopy",
    "43253": "an upper scope with ultrasound and an injection to mark the spot",
    "43254": "an upper scope where they shave off the surface lining",
    "43255": "an upper scope to stop bleeding any way they can",
    "43257": "an upper scope where they heat-treat my reflux",
    "43258": "an upper scope where they put in a stent",
    "43259": "an upper scope with ultrasound of the duodenum",
    # CHEST_XRAY
    "71020": "a chest x-ray with two views, front and side",
    "71021": "a chest x-ray with front, side and lordotic views",
    "71022": "a chest x-ray with front, side and oblique views",
    "71023": "a chest x-ray with two views plus fluoroscopy",
    "71030": "a chest x-ray with four or more views",
    "71034": "a chest x-ray with four or more views plus fluoroscopy",
    "71035": "a chest x-ray with special angled views",
    "71045": "a chest x-ray, just one front view",
    "71046": "a chest x-ray with two views, front and side",
    "71047": "a chest x-ray with three views",
    "71048": "a chest x-ray with four or more views",
    # CMP
    "80047": "a basic metabolic panel that includes ionized calcium",
    "80048": "a basic metabolic panel with total calcium",
    "80050": "a general health panel that includes a blood count and a metabolic panel",
    "80053": "a comprehensive metabolic panel, the full chem panel",
    "80069": "a renal function panel for my kidneys",
    # MAMMOGRAM
    "77051": "computer-aided detection added to a diagnostic mammogram",
    "77052": "computer-aided detection added to a screening mammogram",
    "77053": "a ductogram of one breast duct",
    "77054": "a ductogram of several breast ducts",
    "77055": "a mammogram of one breast only",
    "77056": "a mammogram of both breasts, not a screening",
    "77057": "a screening mammogram of both breasts",
    "77061": "a 3D mammogram of one breast",
    "77062": "a 3D mammogram of both breasts",
    "77063": "a 3D screening mammogram of both breasts",
    "77065": "a diagnostic mammogram of one breast",
    "77066": "a diagnostic mammogram of both breasts",
    "77067": "a screening mammogram of both breasts, digital",
    # CT_ABDOMEN  (note: 74181-74183 are MRI abdomen codes that live in this category)
    "74150": "a CT of my abdomen without contrast",
    "74160": "a CT of my abdomen with contrast",
    "74170": "a CT of my abdomen without contrast and then with contrast",
    "74175": "a CT angiogram of my abdomen with contrast, no plain images",
    "74176": "a CT of my abdomen and pelvis without contrast",
    "74177": "a CT of my abdomen and pelvis with contrast",
    "74178": "a CT of my abdomen and pelvis without contrast then with contrast",
    "74181": "an MRI of my abdomen without contrast",
    "74182": "an MRI of my abdomen with contrast",
    "74183": "an MRI of my abdomen without contrast and then with contrast",
    # MRI_BRAIN
    "70551": "an MRI of my brain without contrast",
    "70552": "an MRI of my brain with contrast",
    "70553": "an MRI of my brain without contrast and then with contrast",
    "70554": "a functional MRI of my brain with a task",
    "70555": "a functional MRI of my brain where they map the language areas",
    # KNEE_ARTHROSCOPY
    "29850": "knee scope surgery to take out a loose piece",
    "29851": "knee scope surgery where they put in fixation",
    "29855": "a diagnostic scope of my tibiofibular joint",
    "29856": "surgical scope of my tibiofibular joint",
    "29860": "a diagnostic scope of my hip",
    "29861": "hip scope surgery to take out a loose piece",
    "29862": "hip scope surgery with debridement",
    "29863": "hip scope surgery where they remove the lining",
    "29866": "knee scope surgery with an autograft implant",
    "29867": "knee scope surgery with a donor implant",
    "29868": "meniscus transplant with knee scope surgery",
    "29870": "a diagnostic knee scope, with or without a lining sample",
    "29871": "knee scope surgery to wash out an infection",
    "29873": "knee scope surgery where they release the outer band",
    "29874": "knee scope surgery to take out a loose piece",
    "29875": "knee scope surgery with a limited lining removal",
    "29876": "knee scope surgery with a major lining removal",
    "29877": "knee scope surgery where they shave the cartilage",
    "29879": "knee scope surgery where they abrade the bone surface",
    "29880": "knee scope surgery taking out both menisci",
    "29881": "knee scope surgery taking out one meniscus",
    "29882": "knee scope surgery repairing one meniscus",
    "29883": "knee scope surgery repairing both menisci",
    "29884": "knee scope surgery to cut adhesions loose",
    "29885": "knee scope surgery drilling into the bone for osteochondritis",
    "29886": "knee scope surgery drilling an osteochondral lesion",
    "29887": "knee scope surgery drilling an osteochondral lesion and fixing it",
    "29888": "knee scope surgery repairing the ACL",
    # KNEE_REPLACEMENT
    "27437": "a kneecap revision without an implant",
    "27438": "a kneecap revision with an implant",
    "27440": "a knee revision of just the thigh-side part",
    "27441": "a knee revision of just the shin-side part",
    "27442": "a knee revision of both parts",
    "27443": "a knee revision with a bone graft",
    "27445": "a knee revision with a new revision implant",
    "27446": "a knee revision with bone graft",
    "27447": "a total knee replacement with a graft",
    "27448": "a deep incision in my thigh for a bone infection",
    "27486": "a revision or replacement of my knee joint",
    "27487": "a knee joint revision with a graft",
    "27488": "removal of my knee implant",
    # HIP_REPLACEMENT
    "27125": "a partial hip replacement",
    "27130": "a total hip replacement",
    "27132": "a total hip replacement with a bone graft",
    "27134": "a hip revision of the thigh-side part only",
    "27137": "a hip revision of the socket part only",
    "27138": "a hip revision of both parts",
    # PHYSICAL_THERAPY
    "97110": "therapeutic exercise, fifteen minutes of it",
    "97112": "neuromuscular re-education, fifteen minutes",
    "97116": "gait training, fifteen minutes",
    "97140": "manual therapy, fifteen minutes",
    "97161": "a low complexity physical therapy evaluation",
    "97162": "a moderate complexity physical therapy evaluation",
    "97163": "a high complexity physical therapy evaluation",
    "97164": "a physical therapy re-evaluation",
}

# ── acceptable-code groups ──────────────────────────────────────────────────
# Only outcome-level wording gets more than one acceptable code, and members of a
# group share one wording (asserted below) so the phrase stays code-specific.
ACCEPT_GROUPS: Sequence[Tuple[str, ...]] = (
    # "two views, front and side" — 71020 and 71046 are the same two-view study
    # (the older and current descriptor of one service)
    ("71020", "71046"),
    # "take out a loose piece" — 29874 superseded 29850 for the same knee procedure
    ("29850", "29874"),
    # 71030 (complete, minimum 4 views) and 71048 (4 or more views) carry the same
    # descriptor in this file and are the same study
    ("71030", "71048"),
)


def _build_accept() -> Dict[str, Tuple[str, ...]]:
    out: Dict[str, Tuple[str, ...]] = {}
    for group in ACCEPT_GROUPS:
        for code in group:
            out[code] = tuple(sorted(group))
    return out


ACCEPTABLE: Dict[str, Tuple[str, ...]] = _build_accept()


def acceptable(code: str) -> Tuple[str, ...]:
    """The pivot first, then its curated equivalents — spec: "the pivot plus any codes"."""
    members = ACCEPTABLE.get(code, (code,))
    return (code,) + tuple(sorted({c for c in members if c != code}))


# ── PatientSim personas (Change 4) ──────────────────────────────────────────
# Kyung et al., NeurIPS 2025 D&B, arXiv:2505.17818 — four axes, combined here into
# ten personas that each change the rendered text on every axis.
PERSONALITY = ("plain", "verbose", "pleasing", "impatient", "distrustful", "overanxious")
LANGUAGE = ("A", "B", "C")          # basic / intermediate / advanced (CEFR)
RECALL = ("high", "low")
CONFUSION = ("normal", "high")

PERSONAS_V3: List[Dict[str, str]] = [
    {"id": "P01", "personality": "plain",        "language": "B", "recall": "high", "confusion": "normal"},
    {"id": "P02", "personality": "overanxious",  "language": "B", "recall": "low",  "confusion": "high"},
    {"id": "P03", "personality": "verbose",      "language": "C", "recall": "high", "confusion": "normal"},
    {"id": "P04", "personality": "pleasing",     "language": "A", "recall": "high", "confusion": "normal"},
    {"id": "P05", "personality": "impatient",    "language": "A", "recall": "low",  "confusion": "normal"},
    {"id": "P06", "personality": "distrustful",  "language": "C", "recall": "high", "confusion": "normal"},
    {"id": "P07", "personality": "plain",        "language": "A", "recall": "low",  "confusion": "high"},
    {"id": "P08", "personality": "overanxious",  "language": "C", "recall": "high", "confusion": "normal"},
    {"id": "P09", "personality": "distrustful",  "language": "A", "recall": "low",  "confusion": "normal"},
    {"id": "P10", "personality": "impatient",    "language": "C", "recall": "high", "confusion": "high"},
]

# every axis value has to be able to change the text on its own, so the renderer
# takes exactly one axis value at a time
OPENER: Dict[str, str] = {
    "plain":        "",
    "verbose":      "So I have a long story but the short version is this: ",
    "pleasing":     "Sorry to bother you, and thanks in advance for helping. ",
    "impatient":    "Quick one. ",
    "distrustful":  "I don't really trust these price lists, but here goes. ",
    "overanxious":  "I am honestly a bit panicked about this. ",
}

CONNECTIVE: Dict[str, str] = {
    "A": "I want to know",
    "B": "I need to know",
    "C": "I would like to establish",
}

ASK: Dict[str, str] = {
    "A": "How much is it?",
    "B": "What will that cost me?",
    "C": "What is the negotiated rate for that?",
}

BLUR: Dict[str, str] = {
    "high": "",
    "low": " (I might have the name a bit off)",
}

# B4: how patients actually shorten hospital names. A nickname is only used when it
# matches exactly one hospital in the file (verified in build_eval_v3.hospital_aliases,
# the same way aliases.py verifies payer names) — anything ambiguous is dropped.
HOSPITAL_NICKNAMES: Tuple[str, ...] = (
    "Presby", "Shadyside", "Magee", "Mercy", "Montefiore", "Childrens", "Hamot",
    "Altoona", "Bedford", "Carlisle", "Cole", "Jameson", "Lititz", "McKeesport",
    "Muncy", "Passavant", "St. Margaret", "Wellsboro", "West Penn", "Williamsport",
    "Chautauqua", "Greenville", "Presbyterian",
)

# A3 profile ids → the framing as a first-person sentence. The curated `framing`
# strings in aliases.py are third-person fragments ("wants plain language") and were
# never rendered; splicing them in produced "I'm asking because wants plain language".
FRAMING_SENTENCE = {
    "D01": "I want it in plain language.",
    "D02": "I'm asking how the deductible applies.",
    "D03": "I compare hospitals before I commit.",
    "D04": "I'm on a tight budget, so tell me the cash price too.",
    "D05": "I'm hard of hearing, so I'd rather read the details.",
    "D06": "I'm not sure what paperwork you need from me.",
    "D07": "Just give me one number.",
    "D08": "I'll drive an hour to whichever hospital is cheaper.",
    "D09": "A relative translates for me, so keep it simple.",
    "D10": "I'm worried about surprise bills.",
}

CONFUSE: Dict[str, str] = {
    "normal": "",
    "high": " Sorry, I mix up the medical words.",
}


# ── curation invariants ─────────────────────────────────────────────────────
def check_curation() -> List[str]:
    """Problems with the curated layer, as a list of messages (empty is good)."""
    import categories as CAT

    problems: List[str] = []
    wanted = [
        c for name, cat in CAT.CATEGORIES.items() if name != "INSULIN" for c in cat.codes
    ]
    missing = [c for c in wanted if c not in CPT_LAY]
    if missing:
        problems.append(f"no curated wording for {len(missing)} codes: {missing[:8]}")

    for group in ACCEPT_GROUPS:
        texts = {CPT_LAY.get(c, "") for c in group}
        if len(texts) != 1:
            problems.append(f"group {group} has {len(texts)} different wordings")

    from categories import load_catalog

    catalog = load_catalog()["CPT"]
    by_desc: Dict[str, List[str]] = {}
    for code in CPT_LAY:
        desc = " ".join(catalog.get(code, "").strip().rstrip(".").lower().split())
        if desc:
            by_desc.setdefault(desc, []).append(code)
    for desc, codes in by_desc.items():
        if len(codes) > 1 and not set(codes) <= {c for g in ACCEPT_GROUPS for c in g}:
            problems.append(f"catalog descriptor shared outside a group: {codes}")

    # a shared wording must not collide across unrelated codes
    by_text: Dict[str, List[str]] = {}
    for code, text in CPT_LAY.items():
        by_text.setdefault(text, []).append(code)
    grouped = {c for g in ACCEPT_GROUPS for c in g}
    for text, codes in by_text.items():
        if len(codes) > 1 and not set(codes) <= grouped:
            problems.append(f"wording reused outside a group: {codes} -> {text[:40]}")
    return problems


def phrase_map() -> Dict[str, Tuple[str, ...]]:
    """``{code-specific phrase: acceptable codes}`` — lay and clinical both count.

    A 'described' question may use either register: the curated patient wording, or
    the catalog's own descriptor (which is what B3's clinical variant renders).
    """
    from categories import load_catalog

    catalog = load_catalog()["CPT"]
    out: Dict[str, Tuple[str, ...]] = {_norm(CPT_LAY[c]): acceptable(c) for c in CPT_LAY}
    for code, text in catalog.items():
        if code in CPT_LAY:
            out.setdefault(_norm(text), acceptable(code))
    return out


def _norm(text: str) -> str:
    """Same normalisation clinical_text() applies, so phrase matching is exact."""
    return " ".join(text.strip().rstrip(".").lower().split())
