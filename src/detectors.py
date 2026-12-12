"""The three hallucination detectors.

Every detector turns model outputs into a score where HIGHER = MORE LIKELY A HALLUCINATION.
These functions do not call the model, so they are cheap and easy to test.
"""
import math

from src.data import answers_match


# ---------- Detector A: token uncertainty (1 model call) ----------
def token_uncertainty(token_logprobs, token_entropies):
    """How unsure was the model while writing its answer?"""
    if not token_logprobs:
        nan = float("nan")
        return {"mean_neg_logprob": nan, "max_neg_logprob": nan, "mean_entropy": nan, "max_entropy": nan}
    neg = [-lp for lp in token_logprobs]
    return {
        "mean_neg_logprob": sum(neg) / len(neg),       # average surprise per token
        "max_neg_logprob": max(neg),                   # the single least likely token
        "mean_entropy": sum(token_entropies) / len(token_entropies),
        "max_entropy": max(token_entropies),
    }


# ---------- Detector B: self-consistency (1 + k model calls) ----------
def cluster_answers(answers):
    """Group answers that mean the same thing. Returns a list of cluster sizes."""
    clusters = []  # each cluster: [representative, count]
    for a in answers:
        for c in clusters:
            if answers_match(a, c[0]):
                c[1] += 1
                break
        else:
            clusters.append([a, 1])
    return [c[1] for c in clusters]


def self_consistency(greedy, samples):
    """Do random re-answers agree with the main answer?"""
    if not samples:
        return {"inconsistency": float("nan"), "answer_entropy": float("nan"), "n_clusters": float("nan")}
    agree = sum(answers_match(greedy, s) for s in samples) / len(samples)
    sizes = cluster_answers([greedy] + list(samples))
    total = sum(sizes)
    entropy = -sum((s / total) * math.log(s / total) for s in sizes)
    return {
        "inconsistency": 1.0 - agree,     # share of samples that disagree with the main answer
        "answer_entropy": entropy,        # spread of meanings across all answers
        "n_clusters": len(sizes),
    }


# ---------- Detector C: self-check / P(True) (2 model calls) ----------
def self_check(p_true_value):
    return {"one_minus_ptrue": 1.0 - p_true_value}


# Registry used by the evaluation: column -> (readable name, detector family, model calls needed)
# k = number of samples for self-consistency (default 5) -> 1 greedy + 5 samples = 6 calls
DETECTORS = {
    "mean_neg_logprob": ("A: mean token surprise", "A: token uncertainty", 1),
    "max_entropy": ("A: max token entropy", "A: token uncertainty", 1),
    "inconsistency": ("B: disagreement rate", "B: self-consistency", 6),
    "answer_entropy": ("B: answer entropy", "B: self-consistency", 6),
    "one_minus_ptrue": ("C: 1 - P(True)", "C: self-check", 2),
}
