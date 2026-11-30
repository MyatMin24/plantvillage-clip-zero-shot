from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

SEED = 42
IMG_ROOT = Path("data/PlantVillage-Dataset")
Path("results/figures").mkdir(parents=True, exist_ok=True)

df = pd.read_csv("results/tables/clip_predictions.csv")
df = df[(df["role"] == "test") & (df["A_name"] != df["class"])]
print("Wrong test predictions:", len(df))

# up to 2 wrong examples per true class
parts = [g.sample(n=min(2, len(g)), random_state=SEED) for _, g in df.groupby("class")]
picks = pd.concat(parts).reset_index(drop=True)

cols = 5
rows = (len(picks) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
axes = axes.flatten()
for ax in axes:
    ax.axis("off")
for ax, (_, r) in zip(axes, picks.iterrows()):
    ax.imshow(Image.open(IMG_ROOT / r["path"]).convert("RGB"))
    true = r["class"].replace("Tomato___", "")
    pred = r["A_name"].replace("Tomato___", "")
    ax.set_title(f"true: {true}\nCLIP: {pred}", fontsize=8)
fig.tight_layout()
fig.savefig("results/figures/clip_error_examples.png", dpi=150)
print("Saved results/figures/clip_error_examples.png")