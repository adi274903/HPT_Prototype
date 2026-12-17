"""Does the chosen code describe the procedure that was asked about?

Some questions name a procedure that does not exist: a real procedure with an
invented technique, device or variant word attached. No billing code describes it,
and the right answer is no price. MedGemma 2 snaps it to the nearest real code
instead, most of all on the JSON retry, which starts the reply at "{" and so skips
the reasoning in which the model had often said no candidate fits. On the
2026-12-17 v4 run that quoted a price on 32 of the 60 invented-procedure cases.

The check here uses the model's own earlier answer. In consensus mode the model
first names the code(s) for the procedure without seeing any candidates
(``build_proposal_prompt``); when it parses and names none, the model has said no
code exists. If the code the decision then picks does not cover every content word
of the procedure (by its index descriptor or how the hospitals bill it), the pick
is the nearest-code snap, and it is dropped.

On the 2026-12-17 run the proposal named no code on 27 of 60 invented-procedure
cases and on none of the 127 answerable cases that reached the decision; the
check drops 15 of the 32 quoted invented-procedure prices and no correct answer.

A word check alone (a word no billing descriptor uses) is not enough: everyday
wording for real procedures ("cut adhesions loose", "widen a narrowed spot") fails
it too, and it would have dropped 2 correct answers on that run.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Mapping, Sequence, Union

#: Words that carry no meaning about which procedure: articles, pronouns, the
#: question's own framing, generic nouns ("procedure", "service"), and the lay
#: counts "one" and "both", which descriptors spell "unilateral" and "bilateral".
STOPWORDS = frozenset("""
    a an the of my for to with without and or in on at by from into off out up down one both
    where they them their it its i me we our is are be being been do does done get
    getting need needs just only some something several any put leave take taking
    make makes what how much cost costs price charge charges rate
    procedure procedures service services
""".split())

#: Number words, so "four or more views" is supported by "4 or more views".
NUMBERS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
           "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
           "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "sixty": "60"}

#: Two words share a stem when their first STEM characters match ("repairing" and
#: "repair", "meniscus" and "meniscectomy", "laminoplasty" and "laminectomy").
STEM = 5


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_words(procedure: Union[str, Iterable[str]]) -> List[str]:
    """The procedure's meaningful words, in order, without repeats."""
    text = procedure if isinstance(procedure, str) else " ".join(str(p) for p in procedure)
    words = [NUMBERS.get(word, word) for word in _words(text) if word not in STOPWORDS]
    return list(dict.fromkeys(word for word in words if len(word) > 2 or word.isdigit()))


def _supported(word: str, vocabulary: set) -> bool:
    if word in vocabulary:
        return True
    if len(word) < STEM:
        return False
    return any(len(other) >= STEM and other[:STEM] == word[:STEM] for other in vocabulary)


def unsupported_words(procedure: Union[str, Iterable[str]], texts: Iterable[str]) -> List[str]:
    """Content words of ``procedure`` that none of ``texts`` uses (stem match)."""
    vocabulary = {word for text in texts for word in _words(text or "")}
    return [word for word in content_words(procedure) if not _supported(word, vocabulary)]


def proposed_no_code(named: Any) -> bool:
    """True when the proposal parsed and listed no code at all.

    A proposal that failed to parse (``{}``) is not a "no": the model never answered.
    """
    if not isinstance(named, Mapping) or not named:
        return False
    if "cpt_list" not in named and "hcpcs_list" not in named:
        return False
    return not (named.get("cpt_list") or named.get("hcpcs_list"))


def no_matching_code(named: Any, procedure: Union[str, Sequence[str]],
                     chosen_texts: Iterable[str]) -> List[str]:
    """Why the chosen codes should be dropped, or ``[]`` to keep them.

    Fires only when the proposal said no code exists (``proposed_no_code``) and the
    chosen codes' descriptions leave a content word of the procedure unexplained, or
    the procedure has no content words at all ("procedure"). Returns the unsupported
    words (``["<none>"]`` for the empty case), so a run record says why.
    """
    if not proposed_no_code(named):
        return []
    words = content_words(procedure)
    if not words:
        return ["<none>"]
    return unsupported_words(words, chosen_texts)


def vocabulary(texts: Iterable[str]) -> set:
    """Every word of ``texts``: built once from the whole code index and the price
    file's billing descriptions, it is the language billing codes are written in."""
    return {word for text in texts for word in _words(text or "")}


def unknown_words(procedure: Union[str, Iterable[str]], known: set) -> List[str]:
    """Content words of ``procedure`` that no billing description anywhere uses.

    The other half of the invented-procedure check. A made-up variant word
    ("left-handed colonoscopy", "abdominal rebase", "retrograde knee wax") appears
    in none of the ~29,000 index descriptors or the hospitals' own billing text,
    while the everyday wording of real procedures does (stem match). On the
    2026-12-17 v4 run this flagged 27 of the 60 invented procedures, 23 of them
    ones the proposal check misses, and none of the 126 answerable cases the
    model chose a code for. Numbers are skipped: "15 minutes" is not a procedure.
    """
    return [word for word in content_words(procedure)
            if not word.isdigit() and not _supported(word, known)]


#: Words that place a compound rather than name a technique: "thigh-side part".
PLACEMENT = frozenset({"side", "sided"})


def invented_compounds(procedure: Union[str, Iterable[str]], documents: Sequence[set]) -> List[str]:
    """Hyphenated technique words whose two halves no billing description uses together.

    The word check (``unknown_words``) passes "standing-wave colonoscopy": "standing"
    and "wave" each appear somewhere ("shock wave"). A real compound's halves meet in
    some description ("x-ray", "re-evaluation", "heat-treat" for thermal treatment);
    on the 720 v3 questions only invented ones ("standing-wave", "cranio-massage",
    "left-handed") have none. ``documents`` are the word sets of every index
    descriptor and billing description; a half that is a stopword, a placement
    word or under 3 letters leaves the compound unchecked.
    """
    text = procedure if isinstance(procedure, str) else " ".join(str(p) for p in procedure)
    found: List[str] = []
    for first, second in re.findall(r"\b([a-z][a-z0-9]*)-([a-z][a-z0-9]*)\b", text.lower()):
        if any(len(word) < 3 or word in STOPWORDS or word in PLACEMENT for word in (first, second)):
            continue
        if not any(_supported(first, words) and _supported(second, words) for words in documents):
            found.append(f"{first}-{second}")
    return list(dict.fromkeys(found))
