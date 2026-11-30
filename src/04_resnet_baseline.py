from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torchvision import models

SEED = 42
IMG_ROOT = Path("data/PlantVillage-Dataset")
BATCH = 32
KS = [1, 2, 3, 5, 10, 20]
N_REPEATS = 10
CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___healthy",
]
Path("results/tables").mkdir(parents=True, exist_ok=True)
Path("results/figures").mkdir(parents=True, exist_ok=True)

sub = pd.read_csv("data/subset.csv")
sub = sub[sub["role"].isin(["pool", "test"])].reset_index(drop=True)
sub["y"] = sub["class"].map({c: i for i, c in enumerate(CLASSES)})
assert sub["y"].notna().all(), "Class names do not match CLASSES"
y = sub["y"].astype(int).values
print("Images:", len(sub), "(pool + test)")


weights = models.ResNet50_Weights.DEFAULT
tfm = weights.transforms()
model = models.resnet50(weights=weights)
model.fc = torch.nn.Identity()  # keep the 2048-number feature vector
model.eval()


@torch.no_grad()
def extract(paths):
    feats = []
    for i in range(0, len(paths), BATCH):
        batch = torch.stack(
            [tfm(Image.open(IMG_ROOT / p).convert("RGB")) for p in paths[i : i + BATCH]]
        )
        feats.append(model(batch).numpy())
        print(f"  images {min(i + BATCH, len(paths))}/{len(paths)}")
    return np.concatenate(feats)


X = extract(sub["path"].tolist())

test_mask = (sub["role"] == "test").values
X_test, y_test = X[test_mask], y[test_mask]
pool_idx = [np.where((sub["role"] == "pool").values & (y == c))[0] for c in range(len(CLASSES))]

rows = []
for k in KS:
    for rep in range(N_REPEATS):
        rng = np.random.default_rng(SEED + rep)
        idx = np.concatenate([rng.choice(p, size=k, replace=False) for p in pool_idx])
        scaler = StandardScaler().fit(X[idx])
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X[idx]), y[idx])
        pred = clf.predict(scaler.transform(X_test))
        rows.append({
            "k_per_class": k, "repeat": rep,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        })

res = pd.DataFrame(rows)
res.to_csv("results/tables/resnet_results.csv", index=False)
summary = res.groupby("k_per_class")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
print("\n", summary.to_string())

# CLIP zero-shot reference: the strategy chosen on validation, scored on test
clip = pd.read_csv("results/tables/clip_results.csv")
best = clip[clip["split"] == "val"].sort_values("macro_f1").iloc[-1]["strategy"]
clip_test = clip[(clip["strategy"] == best) & (clip["split"] == "test")].iloc[0]
print(f"\nCLIP zero-shot ({best}): accuracy {clip_test['accuracy']:.3f}, macro-F1 {clip_test['macro_f1']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, ref in zip(axes, ["accuracy", "macro_f1"], [clip_test["accuracy"], clip_test["macro_f1"]]):
    g = res.groupby("k_per_class")[metric].agg(["mean", "std"])
    ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=4,
                label="ResNet-50 features + logistic regression")
    ax.axhline(ref, color="red", linestyle="--", label=f"CLIP zero-shot ({best})")
    if metric == "accuracy":
        ax.axhline(0.2, color="grey", linestyle=":", label="chance (20%)")
    ax.set_xticks(KS)
    ax.set_xlabel("Labeled images per class")
    ax.set_ylabel(metric.replace("_", "-"))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig("results/figures/accuracy_vs_labels.png", dpi=150)
print("Saved results/figures/accuracy_vs_labels.png")