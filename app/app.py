"""Gradio demo: ask a question, get an answer plus a hallucination-risk label.

Run locally (from the repo root):   python app/app.py
Deploy on Hugging Face Spaces: see the "Demo" section in the README.
"""
import os
import sys

import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # when src/ is copied next to app.py

from src.detectors import self_check, self_consistency, token_uncertainty  # noqa: E402
from src.generate import greedy_answer, load_model, p_true, sample_answers  # noqa: E402

# A small model so the demo runs on the free CPU tier of Hugging Face Spaces.
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")

# Risk thresholds for the combined score (0-1). Update them after your experiment:
# pick values from results/raw/*.csv that separate correct and wrong answers well.
LOW_RISK, HIGH_RISK = 0.35, 0.65

model, tok = load_model(MODEL_NAME)


def analyse(question, use_sampling):
    if not question.strip():
        return "", "", {}
    g = greedy_answer(model, tok, question)
    a = token_uncertainty(g["token_logprobs"], g["token_entropies"])
    c = self_check(p_true(model, tok, question, g["answer"]))

    scores = {"C: 1 - P(True)": round(c["one_minus_ptrue"], 3),
              "A: mean token surprise": round(a["mean_neg_logprob"], 3)}
    parts = [c["one_minus_ptrue"]]
    if use_sampling:
        samples = sample_answers(model, tok, question, k=5)
        b = self_consistency(g["answer"], samples)
        scores["B: disagreement rate"] = round(b["inconsistency"], 3)
        scores["B: sampled answers"] = samples
        parts.append(b["inconsistency"])

    risk = sum(parts) / len(parts)
    if risk < LOW_RISK:
        label = f"🟢 Low risk ({risk:.2f}): the model seems confident"
    elif risk < HIGH_RISK:
        label = f"🟡 Medium risk ({risk:.2f}): double-check this answer"
    else:
        label = f"🔴 High risk ({risk:.2f}): likely hallucination"
    return g["answer"], label, scores


demo = gr.Interface(
    fn=analyse,
    inputs=[gr.Textbox(label="Question", placeholder="Who wrote the novel 'Middlemarch'?"),
            gr.Checkbox(label="Also run self-consistency (slower, usually more reliable)", value=True)],
    outputs=[gr.Textbox(label="Model answer"), gr.Textbox(label="Hallucination risk"),
             gr.JSON(label="Detector scores (higher = riskier)")],
    title="Can an LLM tell when it's wrong?",
    description=f"Model: {MODEL_NAME}. The answer is checked by up to three hallucination detectors. "
                "Best for short factual questions.",
    examples=[["What is the capital of Australia?", True],
              ["Who won the 1987 Nobel Prize in Literature?", True],
              ["What is the name of the river that flows through Heidelberg?", True]],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
