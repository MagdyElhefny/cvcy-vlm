"""Fine-tune Qwen3-VL-2B (4-bit QLoRA) for the bird-ID system.

Differences from the teammate's teammate/train.py:
  - trains on splits/train.txt (duplicates of val, no-bird and multi-species photos removed: see split.py, clean_train.py)
  - target is {"species": ...} only: no constant "confidence": 0.95, no fixed per-species field marks
  - abstention examples with target {"species": ""}:
      * train images labelled "no bird" or "bird too small" by eye (dup_check_output/not_bird_labels.csv)
      * degraded copies of train images (heavy blur or tiny resolution), --neg_frac of the training set
  - saves checkpoints at fractions of training (default half and end) so the checkpoint is chosen on dev
  - logs train loss, dev loss (teacher-forced, fixed dev subset) and peak GPU memory

  python train.py --out weights/adapter                    # full run
  python train.py --out weights/smoke --max_steps 20       # quick check that everything works
"""
import argparse
import csv
import json
import pathlib
import random
import sys
import time

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image, ImageFilter

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vlm"))
from predict import load  # noqa: E402  (4-bit NF4 as the kit; float16 on GPUs without bf16, e.g. T4, as in the notebook)
from vlm_ours import prompt, target  # noqa: E402


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """An image on which no species can be identified."""
    if rng.random() < 0.5:
        return img.filter(ImageFilter.GaussianBlur(radius=max(img.size) / 25))
    small = img.resize((max(8, img.width // 40), max(8, img.height // 40)))
    return small.resize(img.size)


def batch_for(proc, image, answer, text):
    user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
    full = proc.apply_chat_template([[user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]],
                                    tokenize=True, return_dict=True, return_tensors="pt")
    n_prompt = proc.apply_chat_template([[user]], add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    full["labels"] = labels
    return full.to("cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT), help="folder with data/images and data/metadata.csv")
    ap.add_argument("--splits", default=str(ROOT / "splits"))
    ap.add_argument("--not_bird", default=str(ROOT / "dup_check_output" / "not_bird_labels.csv"))
    ap.add_argument("--out", default=str(ROOT / "weights" / "adapter"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--neg_frac", type=float, default=0.05, help="degraded 'not sure' copies, as a share of train")
    ap.add_argument("--save_at", default="0.5,1.0", help="fractions of training at which to save a checkpoint")
    ap.add_argument("--dev_loss_n", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    data = pathlib.Path(a.data)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(data / "data" / "metadata.csv", dtype={"image_id": str}).set_index("image_id")
    train_ids = pathlib.Path(a.splits, "train.txt").read_text().split()
    dev_ids = pathlib.Path(a.splits, "dev.txt").read_text().split()

    # ---------- training examples: (image_id, species target, degrade?) ----------
    examples = [(i, meta.loc[i, "species"], False) for i in train_ids]
    n_label_neg = 0
    nb = pathlib.Path(a.not_bird)
    if nb.exists():
        d = pd.read_csv(nb, dtype={"image_id": str})
        for i in d[(d.split == "train") & d.label.isin(["none", "hard"])].image_id:
            examples.append((i, "", False))
            n_label_neg += 1
    n_deg = int(a.neg_frac * len(train_ids))
    for i in rng.sample(train_ids, n_deg):
        examples.append((i, "", True))
    print(f"examples: {len(train_ids)} species | {n_label_neg} labelled no-bird | {n_deg} degraded | "
          f"total {len(examples)}", flush=True)

    dev_sub = rng.sample(dev_ids, min(a.dev_loss_n, len(dev_ids)))
    text = prompt()

    # ---------- model ----------
    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=targets))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    n_samples = int(a.epochs * len(examples))
    steps = max(1, n_samples // a.accum)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    save_steps = {max(1, int(float(f) * steps)) for f in a.save_at.split(",")}
    torch.cuda.reset_peak_memory_stats()

    def image_for(i, deg):
        img = Image.open(data / "data" / "images" / f"{i}.jpg").convert("RGB")
        return degrade(img, rng) if deg else img

    @torch.no_grad()
    def dev_loss():
        model.eval()
        ls = [model(**batch_for(proc, image_for(i, False), target(meta.loc[i, "species"]), text)).loss.item()
              for i in dev_sub]
        model.train()
        return sum(ls) / len(ls)

    log_f = (out / "train_log.csv").open("w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "train_loss", "dev_loss", "peak_gpu_gb", "minutes"])
    t0, running, step, k = time.time(), [], 0, 0
    model.train()
    order = []
    while step < steps:
        if not order:
            order = list(range(len(examples)))
            rng.shuffle(order)
        i, sp, deg = examples[order.pop()]
        loss = model(**batch_for(proc, image_for(i, deg), target(sp), text)).loss / a.accum
        loss.backward()
        running.append(loss.item() * a.accum)
        k += 1
        if k % a.accum:
            continue
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 25 == 0 or step in save_steps:
            dl = dev_loss() if step in save_steps or step % 250 == 0 else ""
            peak = torch.cuda.max_memory_allocated() / 1e9
            log.writerow([step, round(sum(running) / len(running), 4), round(dl, 4) if dl != "" else "",
                          round(peak, 2), round((time.time() - t0) / 60, 1)])
            log_f.flush()
            print(f"step {step}/{steps} loss {sum(running) / len(running):.4f}"
                  f"{f' dev_loss {dl:.4f}' if dl != '' else ''} peak {peak:.2f} GB "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            running = []
        if step in save_steps:
            ck = out if step == steps else out.parent / f"{out.name}_step{step}"
            model.save_pretrained(ck)
            print(f"saved {ck}", flush=True)

    info = {"steps": steps, "examples": len(examples), "species_examples": len(train_ids),
            "labelled_no_bird": n_label_neg, "degraded": n_deg, "lr": a.lr, "accum": a.accum, "rank": a.rank,
            "epochs": a.epochs, "seed": a.seed, "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
