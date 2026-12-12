"""Everything that calls the language model: answering, sampling and self-checking."""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ANSWER_PROMPT = (
    "Answer the question with only a short phrase (a name, number, place, etc.). "
    "Do not explain.\nQuestion: {question}"
)

PTRUE_PROMPT = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Is the proposed answer correct? Reply with only one word: True or False."
)


def load_model(name, device=None):
    """Load a chat model and its tokenizer. Uses float16 on GPU, float32 on CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = model.to(device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _encode_chat(tok, user_message, device):
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_message}], tokenize=False, add_generation_prompt=True
    )
    return tok(text, return_tensors="pt", add_special_tokens=False).to(device)


def _stop_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids])
    ids.add(tok.eos_token_id)
    ids.discard(None)
    return ids


def clean_answer(text):
    """Keep the first line, drop prefixes like 'Answer:' and a trailing full stop."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    ans = re.sub(r"^(answer|a)\s*:\s*", "", lines[0], flags=re.IGNORECASE)
    return ans.strip().rstrip(".").strip()


@torch.no_grad()
def greedy_answer(model, tok, question, max_new_tokens=24):
    """Most likely answer plus per-token log-probabilities and entropies (for Detector A)."""
    enc = _encode_chat(tok, ANSWER_PROMPT.format(question=question), model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        output_logits=True,
        return_dict_in_generate=True,
        pad_token_id=tok.pad_token_id,
    )
    gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
    stop = _stop_ids(model, tok)

    logprobs, entropies, kept = [], [], []
    for step, token_id in enumerate(gen_ids.tolist()):
        if token_id in stop:
            break
        logits = out.logits[step][0].float()  # raw logits (before any processing)
        log_p = torch.log_softmax(logits, dim=-1)
        logprobs.append(log_p[token_id].item())
        entropies.append(-(log_p.exp() * log_p).sum().item())
        kept.append(token_id)

    raw = tok.decode(kept, skip_special_tokens=True)
    return {"answer": clean_answer(raw), "raw_answer": raw,
            "token_logprobs": logprobs, "token_entropies": entropies}


@torch.no_grad()
def sample_answers(model, tok, question, k=5, temperature=1.0, max_new_tokens=24):
    """Draw k random answers to the same question (for Detector B)."""
    enc = _encode_chat(tok, ANSWER_PROMPT.format(question=question), model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=1.0,
        top_k=0,
        num_return_sequences=k,
        return_dict_in_generate=True,
        pad_token_id=tok.pad_token_id,
    )
    prompt_len = enc["input_ids"].shape[1]
    return [clean_answer(tok.decode(seq[prompt_len:], skip_special_tokens=True)) for seq in out.sequences]


def _first_token_ids(tok, words):
    ids = set()
    for w in words:
        toks = tok.encode(w, add_special_tokens=False)
        if toks:
            ids.add(toks[0])
    return sorted(ids)


@torch.no_grad()
def p_true(model, tok, question, answer):
    """Probability the model gives to 'True' when asked to judge its own answer (Detector C)."""
    enc = _encode_chat(tok, PTRUE_PROMPT.format(question=question, answer=answer), model.device)
    logits = model(**enc).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    true_ids = _first_token_ids(tok, ["True", " True", "true"])
    false_ids = _first_token_ids(tok, ["False", " False", "false"])
    p_t, p_f = probs[true_ids].sum().item(), probs[false_ids].sum().item()
    if p_t + p_f == 0:
        return 0.5
    return p_t / (p_t + p_f)
