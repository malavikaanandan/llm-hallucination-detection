"""Run all three detectors on TriviaQA questions and save one CSV row per question.

Example (from the repo root):
    python -m src.run_experiment --model Qwen/Qwen2.5-1.5B-Instruct --n 500

The CSV is saved every few questions. If Colab disconnects, run the same command again
and it continues where it stopped.
"""
import argparse
import os
import time

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data import is_correct, load_triviaqa
from src.detectors import self_check, self_consistency, token_uncertainty
from src.generate import greedy_answer, load_model, p_true, sample_answers


def default_out_path(model_name, dataset="triviaqa"):
    short = model_name.split("/")[-1].lower()
    return os.path.join("results", "raw", f"{short}__{dataset}.csv")


def run(model_name, n=500, k=5, temperature=1.0, seed=42, out=None, save_every=10):
    out = out or default_out_path(model_name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.manual_seed(seed)

    items = load_triviaqa(n=n, seed=seed)
    rows, done = [], set()
    if os.path.exists(out):
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(old["id"])
        print(f"Resuming: {len(done)} questions already in {out}")

    todo = [it for it in items if it["id"] not in done]
    if not todo:
        print("Nothing to do.")
        return out

    print(f"Loading {model_name} ...")
    model, tok = load_model(model_name)
    print(f"Running on {model.device}: {len(todo)} questions, k={k} samples each")

    for i, it in enumerate(tqdm(todo)):
        t0 = time.time()
        g = greedy_answer(model, tok, it["question"])
        samples = sample_answers(model, tok, it["question"], k=k, temperature=temperature)
        pt = p_true(model, tok, it["question"], g["answer"])

        rows.append({
            "model": model_name,
            "id": it["id"],
            "question": it["question"],
            "gold_aliases": " | ".join(it["aliases"]),
            "answer": g["answer"],
            "correct": is_correct(g["answer"], it["aliases"]),
            "n_answer_tokens": len(g["token_logprobs"]),
            **token_uncertainty(g["token_logprobs"], g["token_entropies"]),
            **self_consistency(g["answer"], samples),
            "p_true": pt,
            **self_check(pt),
            "samples": " || ".join(samples),
            "seconds": round(time.time() - t0, 2),
        })
        if (i + 1) % save_every == 0:
            pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out} | accuracy = {df['correct'].mean():.3f}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--n", type=int, default=500, help="number of questions")
    p.add_argument("--k", type=int, default=5, help="samples for self-consistency")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="CSV path (default: results/raw/<model>__triviaqa.csv)")
    a = p.parse_args()
    run(a.model, n=a.n, k=a.k, temperature=a.temperature, seed=a.seed, out=a.out)


if __name__ == "__main__":
    main()
