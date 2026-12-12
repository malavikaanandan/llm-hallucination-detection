"""Unit tests for the parts that don't need a model. Run with:  python -m pytest -q"""
import math

from src.data import answers_match, is_correct, normalize
from src.detectors import cluster_answers, self_consistency, token_uncertainty
from src.generate import clean_answer


def test_normalize():
    assert normalize("The Beatles!") == "beatles"


def test_is_correct():
    assert is_correct("Paris", ["paris"])
    assert is_correct("Paris, France", ["paris"])
    assert is_correct("Marx and Engels", ["karl marx and friedrich engels"])
    assert not is_correct("Barcelona", ["jerez de la frontera"])
    assert not is_correct("an", ["canada"])        # no partial-word matches
    assert not is_correct("", ["paris"])


def test_answers_match_is_symmetric():
    assert answers_match("Nicaragua", "Republic of Nicaragua")
    assert answers_match("Republic of Nicaragua", "Nicaragua")


def test_clean_answer():
    assert clean_answer("Answer: Paris.\nIt is the capital.") == "Paris"
    assert clean_answer("   ") == ""


def test_self_consistency():
    s = self_consistency("Paris", ["Paris", "paris, france", "Lyon", "Paris"])
    assert s["inconsistency"] == 0.25
    assert s["n_clusters"] == 2
    assert cluster_answers(["a b", "A B", "c"]) == [2, 1]
    assert self_consistency("x", ["x", "x"])["answer_entropy"] == 0


def test_token_uncertainty():
    u = token_uncertainty([-0.1, -2.0], [0.5, 3.0])
    assert math.isclose(u["mean_neg_logprob"], 1.05)
    assert u["max_entropy"] == 3.0
    assert math.isnan(token_uncertainty([], [])["max_entropy"])
