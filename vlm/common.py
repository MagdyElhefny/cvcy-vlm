"""VLM component: prompt, model loading, batched generation with a confidence per answer."""
import json
import pathlib
import re

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "vlm" / "config.yaml").read_text())


def prompt() -> str:
    taxa = pd.read_csv(ROOT / "taxonomy.csv")
    names = "\n".join(f"- {t.scientific_name} ({t.common_name})" for t in taxa.itertuples())
    return (
        "Identify the bird species in this photo. Choose only from this list:\n"
        f"{names}\n"
        "Answer with JSON only, following this schema: "
        '{"species": "<scientific name from the list, or empty string if you are not sure>", '
        '"confidence": <number between 0 and 1>, "field_marks": ["<visible feature>", "..."]}'
    )


def load(adapter: str | None = None):
    proc = AutoProcessor.from_pretrained(CFG["model"])
    proc.tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(CFG["model"], quantization_config=quant,
                                                        dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return proc, model.eval()


def species_prob(proc, gen_ids: list[int], step_logprobs: list[float]) -> float:
    """Probability of the tokens that spell the value of "species" in the generated JSON."""
    text = proc.decode(gen_ids, skip_special_tokens=True)
    m = re.search(r'"species"\s*:\s*"([^"]*)"', text)
    if not m or not m.group(1):
        return 0.0
    start, end = m.span(1)
    logp, pos = 0.0, 0
    for i in range(len(gen_ids)):
        prev, pos = pos, len(proc.decode(gen_ids[: i + 1], skip_special_tokens=True))
        if pos > start and prev < end:
            logp += step_logprobs[i]
        if prev >= end:
            break
    return float(np.exp(logp))


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def normalise(species: str) -> str:
    """'Larus delawarensis (Ring-billed Gull)' -> 'Larus delawarensis'."""
    return str(species).split(" (")[0].strip()


def decide(parsed: dict, token_prob: float, cfg: dict) -> tuple[str, float]:
    """Species to report ("" = not sure) and the confidence used, following the deployment config.

    cfg["confidence"]: "token_prob" (probability of the generated species tokens) or "stated" (the JSON field).
    """
    stated = parsed.get("confidence")
    conf = token_prob if cfg["confidence"] == "token_prob" else (float(stated) if isinstance(stated, (int, float)) else 0.0)
    species = normalise(parsed.get("species", ""))
    return (species if conf >= cfg["abstain_below"] else ""), conf


@torch.no_grad()
def generate(proc, model, images, text: str, max_new_tokens: int = 96) -> list[dict]:
    convs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
             for im in images]
    inputs = proc.apply_chat_template(convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt", padding=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    n_in = inputs["input_ids"].shape[1]
    logprobs = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], 1)  # batch x steps x vocab
    results = []
    for b in range(len(images)):
        gen = out.sequences[b, n_in:]
        step_lp = logprobs[b].gather(1, gen[: logprobs.shape[1]].unsqueeze(1)).squeeze(1).tolist()
        ids = gen.tolist()
        if proc.tokenizer.eos_token_id in ids:
            ids = ids[: ids.index(proc.tokenizer.eos_token_id)]
        raw = proc.decode(ids, skip_special_tokens=True)
        results.append({"raw": raw, "parsed": parse(raw), "token_prob": species_prob(proc, ids, step_lp)})
    return results
