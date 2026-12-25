"""Decide whether two similar memories may contradict each other.

Embedding similarity only says that two statements are about the same thing. This module
compares what they say, using four transparent rules. It cannot find contradictions that need
world knowledge ("I am vegetarian" / "I eat chicken"): those need a trained entailment model.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, List, Optional, Tuple

import numpy as np

CANDIDATE_SIMILARITY = 0.5  # below this, two memories are treated as unrelated
SAME_MEANING = 0.6  # a swapped word or phrase at least this similar counts as a synonym
MIN_SHARED_WORDS = 0.6  # share of the shorter statement both must have in common

_TOKEN = re.compile(r"[a-z0-9]+")
_NEGATIONS = {"not", "never", "no", "without"}
_ORDERED = {"over", "than", "before", "after", "to", "from"}
# Compared exactly, like numbers. "may" is left out because it is usually a verb.
_DATE_WORDS = set("monday tuesday wednesday thursday friday saturday sunday january february march april "
                  "june july august september october november december".split())
_NUMBERS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def _tokens(text: str) -> Tuple[List[str], bool]:
    """Returns normalised words and whether the statement is negated."""
    text = text.lower().replace("\u2019", "'")
    for short, full in (("can't", "can not"), ("won't", "will not"), ("n't", " not"), ("cannot", "can not"),
                        ("i'm", "i am"), ("'re", " are"), ("'ve", " have"), ("no longer", "not")):
        text = text.replace(short, full)
    words = [_NUMBERS.get(w, w) for w in _TOKEN.findall(text)]
    kept = [w for w in words if w not in _NEGATIONS and w not in {"do", "does"}]
    return kept, sum(w in _NEGATIONS for w in words) % 2 == 1


def find_conflict(first: str, second: str, similarity: float, embedder: Any) -> Optional[str]:
    """Returns "negation", "number" (or date), "order" or "value" if the statements may clash, else None."""
    if similarity < CANDIDATE_SIMILARITY:
        return None
    a, negated_a = _tokens(first)
    b, negated_b = _tokens(second)
    if not a or not b:
        return None
    shared = len(set(a) & set(b)) / min(len(set(a)), len(set(b)))
    if shared < MIN_SHARED_WORDS:
        return None
    if negated_a != negated_b:
        return "negation"
    for is_exact in (str.isdigit, _DATE_WORDS.__contains__):
        exact_a, exact_b = {w for w in a if is_exact(w)}, {w for w in b if is_exact(w)}
        if exact_a and exact_b and exact_a != exact_b:
            return "number"
    if a != b and sorted(a) == sorted(b):
        return "order" if set(a) & _ORDERED else None
    changes = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(changes) == 1 and changes[0][0] == "replace":
        _, a1, a2, b1, b2 = changes[0]
        old, new = embedder.encode([" ".join(a[a1:a2]), " ".join(b[b1:b2])])
        if float(np.dot(old, new)) < SAME_MEANING:
            return "value"
    return None
