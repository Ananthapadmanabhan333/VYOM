"""Similar sentences are about the same thing. That does not mean they contradict each other."""
import numpy as np
import pytest

from neurograph.memory_conflicts import find_conflict


class Words:
    """Stand-in embedder: only 'afraid' and 'scared' mean the same."""
    name = "words"

    def encode(self, texts):
        ids = {"afraid": 0, "scared": 0}
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, ids.get(t, 1 + sum(map(ord, t)) % 63)] = 1.0
        return out


@pytest.mark.parametrize("a,b,reason", [
    ("My flight leaves on 3 March", "My flight leaves on 5 March", "number"),
    ("My exam is on Monday", "My exam is on Friday", "number"),
    ("I am allergic to peanuts", "I am not allergic to peanuts", "negation"),
    ("I can swim", "I can't swim", "negation"),
    ("I prefer tea over coffee", "I prefer coffee over tea", "order"),
    ("I live in Trivandrum", "I live in Kochi", "value"),
])
def test_contradictions_are_found(a, b, reason):
    assert find_conflict(a, b, 0.9, Words()) == reason


@pytest.mark.parametrize("a,b", [
    ("My cat is named Luna", "My cat is named Luna!"),
    ("I am learning Japanese", "I'm currently learning Japanese"),
    ("I am afraid of heights", "I'm scared of heights"),
    ("My favourite film is Interstellar", "Interstellar is my favourite film"),
    ("I have 2 children", "I have two children"),
])
def test_agreeing_statements_are_not_flagged(a, b):
    assert find_conflict(a, b, 0.95, Words()) is None


def test_unrelated_statements_are_not_compared():
    assert find_conflict("I live in Kochi", "I was born in 1994", 0.1, Words()) is None
