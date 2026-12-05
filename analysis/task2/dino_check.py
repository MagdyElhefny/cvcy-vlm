# dino_check.py
# Finds val images with a visually similar train image using DINOv2 (CLS embeddings, cosine similarity).
# Same idea and columns as the pHash script, so the two CSVs can be compared.
#
# Outputs (in dup_check_output/):
#   dino_pairs.csv               val-train pairs with sim >= STORE_MIN_SIM (top-K train neighbours per val image)
#   within_val_dino_pairs.csv    val-val pairs with sim >= STORE_MIN_SIM (different observation)
#   emb_dinov2-*.npz             cached embeddings (second run is instant)
#
# Usage (inside the kit folder, after the pHash script):
#   python dino_check.py

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModel

# ============ settings ============
KIT = Path(".")   # run from the repo root (data/ and components/ copied from the kit)
META_CSV = KIT / "data" / "metadata.csv"
IMG_DIR = KIT / "data" / "images"
OUT_DIR = KIT / "dup_check_output"
PHASH_CSV = OUT_DIR / "val_train_near_duplicates.csv"

MODEL_NAME = "facebook/dinov2-small"   # "facebook/dinov2-base" is better but slower
BATCH = 32
WORKERS = 2
TOP_K = 3              # nearest train images kept per val image
STORE_MIN_SIM = 0.80   # pairs below this are not saved
BANDS = [0.80, 0.85, 0.90, 0.95, 0.98, 1.01]   # similarity bands for the gallery / precision table

OUT_DIR.mkdir(exist_ok=True)
CACHE = OUT_DIR / f"emb_{MODEL_NAME.split('/')[-1]}.npz"

tfm = transforms.Compose([
    transforms.Resize((224, 224)),   # no crop, so the whole image is seen
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Imgs(Dataset):
    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(IMG_DIR / f"{self.ids[i]}.jpg") as im:
            return tfm(im.convert("RGB"))


@torch.no_grad()
def embed(ids, device):
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    dl = DataLoader(Imgs(ids), batch_size=BATCH, num_workers=WORKERS)
    out = []
    for x in tqdm(dl, desc="embedding"):
        x = x.to(device)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            h = model(pixel_values=x).last_hidden_state[:, 0]   # CLS token
        out.append(torch.nn.functional.normalize(h.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def band_of(s):
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        if lo <= s < hi:
            return f"{lo:.2f}-{min(hi, 1.0):.2f}"
    return "<0.80"


def main():
    meta = pd.read_csv(META_CSV, dtype={"image_id": str, "observer_id": str, "observation_id": str})
    meta = meta.reset_index(drop=True)
    meta["date_p"] = pd.to_datetime(meta["date"], format="mixed", errors="coerce").dt.date
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # ---------- 1. embeddings (cached) ----------
    E = None
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if list(z["ids"]) == list(meta.image_id):
            E = z["E"]
            print("loaded cached embeddings:", E.shape)
    if E is None:
        E = embed(meta.image_id, device)
        np.savez(CACHE, E=E, ids=np.array(meta.image_id))
        print("saved embeddings:", E.shape)

    tr = np.where(meta.split == "train")[0]
    va = np.where(meta.split == "val")[0]

    def pair_row(vi, ti, sim, a="val", b="train"):
        v, t = meta.loc[vi], meta.loc[ti]
        return {
            f"{a}_image": v.image_id, f"{b}_image": t.image_id, "sim": round(sim, 4), "band": band_of(sim),
            f"{a}_species": v.species, f"{b}_species": t.species,
            f"{a}_observer": v.observer_id, f"{b}_observer": t.observer_id,
            f"{a}_obs": v.observation_id, f"{b}_obs": t.observation_id,
            "same_observer": v.observer_id == t.observer_id,
            "same_species": v.species == t.species,
            "same_date": bool(pd.notna(v.date_p) and v.date_p == t.date_p),
        }

    # ---------- 2. val x train ----------
    S = E[va] @ E[tr].T
    top = np.argsort(-S, axis=1)[:, :TOP_K]
    rows = [pair_row(vi, tr[b], float(S[a, b]))
            for a, vi in enumerate(va) for b in top[a] if S[a, b] >= STORE_MIN_SIM]
    pairs = pd.DataFrame(rows).sort_values("sim", ascending=False).reset_index(drop=True)

    # pHash distance of the same pair, if pHash found it
    pairs["phash_distance"] = ""
    if PHASH_CSV.exists():
        ph = pd.read_csv(PHASH_CSV, dtype={"val_image": str, "train_image": str})
        dmap = {(v, t): d for v, t, d in zip(ph.val_image, ph.train_image, ph.distance)}
        pairs["phash_distance"] = [dmap.get((v, t), "") for v, t in zip(pairs.val_image, pairs.train_image)]
    pairs.to_csv(OUT_DIR / "dino_pairs.csv", index=False)

    # ---------- 3. val x val (different observation) ----------
    Sv = E[va] @ E[va].T
    np.fill_diagonal(Sv, -1)
    rows = []
    obs = meta.loc[va, "observation_id"].to_numpy()
    for a in range(len(va)):
        for b in np.argsort(-Sv[a])[:TOP_K]:
            if b > a and Sv[a, b] >= STORE_MIN_SIM and obs[a] != obs[b]:
                rows.append(pair_row(va[a], va[b], float(Sv[a, b]), "img_a", "img_b"))
    within = pd.DataFrame(rows)
    if len(within):
        within = within.sort_values("sim", ascending=False)
    within.to_csv(OUT_DIR / "within_val_dino_pairs.csv", index=False)

    # ---------- 4. calibration: what similarity do genuinely different photos reach? ----------
    nn_sim = S.max(axis=1)
    nn_same = meta.loc[va, "observer_id"].to_numpy() == meta.loc[tr[S.argmax(axis=1)], "observer_id"].to_numpy()
    print("\n===== nearest train image, per val image =====")
    for flag, name in [(True, "nearest is SAME observer"), (False, "nearest is OTHER observer")]:
        s = nn_sim[nn_same == flag]
        if len(s):
            print(f"{name}: n={len(s)} | quantiles 50/75/90/95/99:",
                  np.round(np.quantile(s, [.5, .75, .9, .95, .99]), 3).tolist())

    # null: random val/train pairs from different observers
    rng = np.random.default_rng(0)
    a = rng.integers(0, len(va), 50000); b = rng.integers(0, len(tr), 50000)
    keep = meta.observer_id.to_numpy()[va[a]] != meta.observer_id.to_numpy()[tr[b]]
    null = (E[va[a[keep]]] * E[tr[b[keep]]]).sum(1)
    print(f"\nNULL (random val/train pairs, different observers, n={keep.sum()}):")
    for t in BANDS[:-1]:
        print(f"  sim >= {t:.2f}: {(null >= t).mean():.4%} of random pairs")

    # ---------- 5. summary (same layout as the pHash script) ----------
    print("\n========== SUMMARY ==========")
    print(f"val images: {len(va)} | train images: {len(tr)}")
    print(f"val-train pairs with sim >= {STORE_MIN_SIM}: {len(pairs)} (top {TOP_K} per val image)")
    print(f"unique val images with such a pair: {pairs.val_image.nunique()} ({pairs.val_image.nunique() / len(va):.1%})")
    print("\npairs per band (same observer / other observer):")
    print(pd.crosstab(pairs.band, pairs.same_observer.map({True: "same observer", False: "other observer"}))
          .sort_index(ascending=False).to_string())
    found_by_phash = (pairs.phash_distance.astype(str) != "").sum()
    print(f"\npairs also found by pHash: {found_by_phash}")
    print(f"pairs with DIFFERENT species label: {(~pairs.same_species).sum()}")
    print(f"val-val pairs (different observation) with sim >= {STORE_MIN_SIM}: {len(within)}")
    print("\nall outputs in:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
