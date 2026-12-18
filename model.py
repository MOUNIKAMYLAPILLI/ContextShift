import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "distilgpt2"

TONE_PROMPTS = {
    "General": "",
    "Formal Email": "Write in a polite, professional email tone:\n",
    "Academic Essay": "Write in a formal academic research tone:\n",
    "Casual Chat": "Write in a friendly, casual conversational tone:\n",
    "Technical Doc": "Write in a clear, concise technical documentation tone:\n",
}

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

def predict_next_words(text: str, tone: str = "General", top_k: int = 5):
    tokenizer, model = load_model()
    prompt = TONE_PROMPTS.get(tone, "") + text.strip()
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, top_k + 5)

    results = []
    for prob, idx in zip(top_probs, top_indices):
        word = tokenizer.decode([idx.item()]).strip()
        if word:
            results.append((word, round(prob.item() * 100, 2)))
        if len(results) == top_k:
            break
    return results

def autocomplete_sentence(text: str, tone: str = "General", max_new_tokens: int = 20):
    tokenizer, model = load_model()
    prompt = TONE_PROMPTS.get(tone, "") + text.strip()
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    for stop_char in [".", "!", "?"]:
        if stop_char in generated:
            generated = generated.split(stop_char)[0] + stop_char
            break
    return generated.strip()