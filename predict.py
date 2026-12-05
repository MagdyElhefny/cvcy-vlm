"""Run our VLM on a folder of images.

  python predict.py --images DIR --out vlm.jsonl
  python predict.py --images data/images --ids splits/dev.txt --out dev_vlm.jsonl --adapter weights/adapter

One JSON line per image:
  {"image_id", "species", "confidence", "token_prob", "species_top", "answer", "raw"}
  species      = species_top if token_prob >= --abstain_below, else "" (not sure)
  species_top  = the model's answer mapped to a scientific name in taxonomy.csv ("" if none)
  confidence   = token_prob: probability of the generated species tokens (not a number the model writes)
  answer       = the same answer in the format of schema.json
Resumes if --out already exists. Prints p50 / p95 latency per image and peak GPU memory.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vlm"))
from common import CFG, generate  # noqa: E402  (kit: batched generation and token_prob)
from vlm_ours import answer, canonical, prompt  # noqa: E402


def load(adapter=None):
    """Same as vlm/common.load, but float16 on GPUs without hardware bfloat16 (e.g. T4):
    emulated bf16 ran at 7.8 s per image there, float16 meets the 2 s requirement."""
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    proc = AutoProcessor.from_pretrained(CFG["model"])
    proc.tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForImageTextToText.from_pretrained(CFG["model"], quantization_config=quant,
                                                        dtype=dtype, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    print(f"model {CFG['model']} | adapter {adapter} | compute dtype {dtype}", flush=True)
    return proc, model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", help="text file with one image_id per line (default: every .jpg in --images)")
    ap.add_argument("--adapter", default=str(ROOT / "weights" / "adapter"))
    ap.add_argument("--abstain_below", type=float, default=0.0,
                    help="VLM-level abstention; the system threshold is applied in fuse.py")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    a = ap.parse_args()

    images = pathlib.Path(a.images)
    ids = (pathlib.Path(a.ids).read_text().split() if a.ids else sorted(p.stem for p in images.glob("*.jpg")))
    out = pathlib.Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["image_id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [i for i in ids if i not in done]
    adapter = a.adapter if a.adapter and pathlib.Path(a.adapter).exists() else None
    if a.adapter and not adapter:
        print(f"WARNING: adapter {a.adapter} not found, running the base model")
    proc, model = load(adapter)
    text = prompt()
    torch.cuda.reset_peak_memory_stats()

    per_image = []
    with out.open("a") as f:
        for k in range(0, len(todo), a.batch):
            chunk = todo[k:k + a.batch]
            imgs = [Image.open(images / f"{i}.jpg").convert("RGB") for i in chunk]
            torch.cuda.synchronize()
            t = time.time()
            res = generate(proc, model, imgs, text, max_new_tokens=a.max_new_tokens)
            torch.cuda.synchronize()
            per_image.append((time.time() - t) / len(chunk))
            for image_id, r in zip(chunk, res):
                top = canonical(r["parsed"].get("species", ""))
                tp = r["token_prob"] if top else 0.0
                sp = top if tp >= a.abstain_below and top else ""
                f.write(json.dumps({"image_id": image_id, "species": sp, "confidence": round(tp, 4),
                                    "token_prob": round(tp, 4), "species_top": top,
                                    "answer": answer(sp, tp), "raw": r["raw"]}) + "\n")
            f.flush()
            print(f"{min(k + a.batch, len(todo))}/{len(todo)}", flush=True)

    if per_image:
        print(f"latency per image (batch {a.batch}): p50 {np.percentile(per_image, 50):.3f} s, "
              f"p95 {np.percentile(per_image, 95):.3f} s | peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
