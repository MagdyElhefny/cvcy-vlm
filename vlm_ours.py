"""Our VLM component: prompt, training target and answer parsing, shared by train.py and predict.py.

The model is trained to write only {"species": "<scientific name>" or ""}.
The confidence is NOT written by the model: predict.py computes it from the probability of the generated
species tokens (token_prob, vlm/common.py). field_marks are left empty, because the model is not trained to
describe what it sees. predict.py fills both fields so every answer follows schema.json.
"""
import json
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
TAX = pd.read_csv(ROOT / "taxonomy.csv")
SPECIES = list(TAX.scientific_name)


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


LOOKUP = {_norm(s): s for s in SPECIES}
for _, r in TAX.iterrows():
    for c in ("common_name", "synonyms"):
        if pd.notna(r[c]):
            for alias in re.split(r"[;|,/]", str(r[c])):
                if alias.strip():
                    LOOKUP.setdefault(_norm(alias), r.scientific_name)


def prompt() -> str:
    names = "\n".join(f"- {t.scientific_name} ({t.common_name})" for t in TAX.itertuples())
    return (
        "Identify the bird species in this photo. Choose only from this list:\n"
        f"{names}\n"
        "If no bird can be identified in the photo, answer with an empty string.\n"
        'Answer with JSON only: {"species": "<scientific name from the list, or empty string if you are not sure>"}'
    )


def target(species: str) -> str:
    """Training answer. species = "" teaches the model to abstain."""
    return json.dumps({"species": species})


def canonical(name: str) -> str:
    """Model output -> scientific name in taxonomy.csv, or "" if it is not one of the 25 species."""
    if not name:
        return ""
    name = str(name).strip()
    if _norm(name) in LOOKUP:
        return LOOKUP[_norm(name)]
    head = name.split(" (")[0]
    return LOOKUP.get(_norm(head), "")


def answer(species: str, confidence: float) -> dict:
    """Answer in the format of schema.json."""
    return {"species": species, "confidence": round(float(min(max(confidence, 0.0), 1.0)), 4), "field_marks": []}
