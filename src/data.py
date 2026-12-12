"""Loading questions and checking whether an answer is correct."""
import re
import string

from datasets import load_dataset


def load_triviaqa(n=500, seed=42):
    """Return a list of dicts: {id, question, aliases} from the TriviaQA validation set.

    We use the 'rc.nocontext' config: just questions and answers, no documents.
    """
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    items = []
    for ex in ds:
        aliases = [a for a in ex["answer"]["normalized_aliases"] if a]
        items.append({"id": ex["question_id"], "question": ex["question"], "aliases": aliases})
    return items


def normalize(text):
    """Lowercase, remove punctuation and articles, collapse whitespace (SQuAD-style)."""
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answers_match(a, b):
    """True if two answers refer to the same thing (one contains the other after normalizing)."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    return na == nb or _contains(na, nb) or _contains(nb, na)


def _contains(long, short):
    # whole-word containment, so "paris" matches "paris france" but "an" does not match "canada"
    return re.search(r"\b" + re.escape(short) + r"\b", long) is not None


def token_f1(a, b):
    """Word-overlap F1 between two answers (as in SQuAD evaluation)."""
    ta, tb = normalize(a).split(), normalize(b).split()
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if common == 0:
        return 0.0
    precision, recall = common / len(ta), common / len(tb)
    return 2 * precision * recall / (precision + recall)


def is_correct(prediction, aliases, f1_threshold=0.7):
    """A prediction is correct if it matches an accepted alias, or overlaps strongly with one
    (e.g. "Marx and Engels" vs. "Karl Marx and Friedrich Engels")."""
    return any(answers_match(prediction, alias) or token_f1(prediction, alias) >= f1_threshold
               for alias in aliases)
